from copy import deepcopy
import json,time,unittest,tempfile,threading
from pathlib import Path
from unittest.mock import Mock,patch
from hok_ai.position_health import assess_positions
from hok_ai.bot_policy import BotPolicy
from hok_ai.bot_learning import OpponentLearner
from hok_ai.bot_match import validate_config,run_agent
from hok_ai.background_touch import AdbTouch
from test_bot_match import entity,frame

ROOT=Path(__file__).resolve().parents[1]
ON={'enabled':True}


def ten(tick=100):
    f=frame(tick);f['entities']=[entity(i+1,1 if i<5 else 2,x=i*1000,z=2000,hero=166+i) for i in range(10)]
    for i,a in enumerate(f['entities']):a['relation_to_self']='self' if i==0 else 'ally' if i<5 else 'enemy'
    return f


class PositionHealthTests(unittest.TestCase):
    def test_complete_is_not_absolute_accuracy_proof(self):
        f=ten();before=deepcopy(f);r=assess_positions(f,ON)
        self.assertFalse(r['blocked']);self.assertEqual(r['camps']['2']['readable'],5)
        self.assertFalse(r['absolute_accuracy_verified']);self.assertEqual(f,before)
    def test_missing_enemy_cannot_disappear_into_filtered_actor_view(self):
        f=ten();f['entities'][-1].update(position_raw=None,placement_hint='unknown',position_read_status='backend_unverified_or_changed')
        r=assess_positions(f,ON);self.assertTrue(r['blocked']);self.assertEqual(r['camps']['1']['readable'],5)
        self.assertEqual(r['camps']['2']['readable'],4);self.assertEqual(r['camps']['2']['unavailable'][0]['hero_id'],175)
    def test_explicit_backend_failure_rejects_even_numeric_coordinate(self):
        f=ten();f['entities'][5]['position_read_status']='backend_unverified_or_changed'
        self.assertTrue(assess_positions(f,ON)['blocked'])
    def test_confirmed_dead_exception_requires_both_death_and_zero_hp(self):
        f=ten();a=f['entities'][-1];a.update(position_raw=None,hp=0);a['client_control']['is_dead']=True
        r=assess_positions(f,ON);self.assertFalse(r['blocked']);self.assertEqual(r['camps']['2']['confirmed_dead_without_position'],1)
        for hp,dead in ((0,None),(1000,True),(None,True)):
            a['hp']=hp;a['client_control']['is_dead']=dead;self.assertTrue(assess_positions(f,ON)['blocked'])
    def test_missing_hero_or_identity_is_unknown(self):
        f=ten();f['entities'].pop();self.assertTrue(assess_positions(f,ON)['blocked'])
        f=ten();f['entities'][-1]['managed_core_sequence']=None;self.assertTrue(assess_positions(f,ON)['blocked'])
    def test_identical_duplicate_is_not_extra_player_conflict_blocks(self):
        f=ten();f['entities'].append(deepcopy(f['entities'][-1]));self.assertFalse(assess_positions(f,ON)['blocked'])
        f['entities'][-1]['position_raw'][0]+=1;self.assertTrue(assess_positions(f,ON)['blocked'])
    def test_nonfinite_and_boolean_coordinates_are_invalid(self):
        for value in (float('nan'),float('inf'),True):
            f=ten();f['entities'][-1]['position_raw'][0]=value;self.assertTrue(assess_positions(f,ON)['blocked'])
    def test_pause_and_settlement_are_distinct_from_read_fault(self):
        f=ten();f['match_clock']['paused']=True;self.assertEqual(assess_positions(f,ON)['status'],'paused')
        f['match_clock']=None;f['entities']=[];self.assertEqual(assess_positions(f,ON)['status'],'waiting_for_match_clock')
    def test_disabled_legacy_fixture_unchanged(self):
        self.assertFalse(assess_positions(frame())['blocked'])
    def test_policy_stops_before_learner_and_discards_lock_then_rewarms(self):
        cfg=json.loads((ROOT/'configs/bot_match.json').read_text('utf-8'));b=cfg['agents'][0]
        profile=cfg['touch_profiles'][b['touch_profile']];learner=Mock(spec=OpponentLearner)
        policy=BotPolicy(b,profile,learner,position_settings=ON);f=ten();f['entities'][0]['presentation_config_id']=b['hero_id']
        policy.decide(f);policy.locked_target=(9,1,174,2);policy.channel_until=9000
        f=deepcopy(f);f['sequence']=200;f['match_clock']['logic_tick_ms']=200;f['entities'][-1]['position_raw']=None
        result=policy.decide(f);self.assertEqual(result['operation'],'NOOP');self.assertEqual(result['reason'],'global_hero_positions_unavailable')
        learner.predict_frame.assert_not_called();self.assertIsNone(policy.locked_target);self.assertEqual(policy.channel_until,0)
        recovered=ten(300);recovered['entities'][0]['presentation_config_id']=b['hero_id']
        self.assertEqual(policy.decide(recovered)['reason'],'need_two_advancing_match_ticks')
    def test_noop_dispatch_releases_persistent_pointer(self):
        touch=AdbTouch('adb','127.0.0.1:16416',{'resolution':[1600,900]});touch.release=Mock(return_value=[{'type':'up'}])
        r=touch.dispatch({'operation':'NOOP'},execute=True);touch.release.assert_called_once();self.assertFalse(r['executed'])
        self.assertEqual(r['pointer_events'],[{'type':'up'}])
    def test_config_cannot_silently_disable_malformed_setting(self):
        cfg=json.loads((ROOT/'configs/bot_match.json').read_text('utf-8'))
        for bad in (True,{'enabled':'yes'},{'enabled':True,'expected':1}):
            cfg['position_guard']=bad
            with self.assertRaisesRegex(ValueError,'Position guard'):validate_config(cfg)
    def test_agent_keeps_raw_evidence_but_excludes_partial_frame_from_learning(self):
        cfg=json.loads((ROOT/'configs/bot_match.json').read_text('utf-8'))
        cfg.update(position_guard=ON,native_candidate=None,navigation=None,end_screen=None,decision_hz=1000,consistency_audit={'enabled':False})
        binding={'slot_id':'clash','role_id':0,'hero_id':166,'serial':'127.0.0.1:19999','port':20000,'touch_profile':'standard1600'}
        stop=threading.Event();source=[ten(tick) for tick in (100,300,500)]
        source[1]['entities'][-1].update(position_raw=None,placement_hint='unknown',position_read_status='backend_unverified_or_changed')
        client=Mock();client.pull_with_core.side_effect=[(f,[b'raw']*4) for f in source]
        touch=Mock();touch.close.return_value=[];calls=[]
        def dispatch(action,execute):
            calls.append(deepcopy(action))
            if len(calls)==3:stop.set()
            return {'status':'noop','executed':False}
        touch.dispatch.side_effect=dispatch
        with tempfile.TemporaryDirectory() as temporary,patch('hok_ai.bot_match.GameClient') as factory,patch('hok_ai.bot_match.AdbTouch',return_value=touch):
            factory.return_value.__enter__.return_value=client;output=Path(temporary)/'agent';cfg['stop_file']=str(Path(temporary)/'STOP_BOTS')
            report=run_agent(cfg,binding,output,3,True,stop)
            self.assertEqual(report['frames'],3);self.assertEqual(report['learning_updates'],0)
            rows=[json.loads(line) for line in (output/'operations.jsonl').read_text('utf-8').splitlines()]
            self.assertFalse(rows[1]['learning_active']);self.assertTrue(rows[1]['position_health']['blocked'])
            self.assertEqual(calls[1]['operation'],'NOOP');self.assertEqual(calls[1]['reason'],'global_hero_positions_unavailable')
            self.assertEqual(calls[2]['reason'],'need_two_advancing_match_ticks')
            self.assertTrue((output/'position-health-alert.json').is_file())
            self.assertEqual(report['position_health_counts']['blocked_incomplete_positions'],1)

if __name__=='__main__':unittest.main()
