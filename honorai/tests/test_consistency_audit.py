from copy import deepcopy
from pathlib import Path
import json
import tempfile
import threading
import unittest
from unittest.mock import patch, Mock

from hok_ai.bot_consistency_audit import ConsistencyAuditor, verify_bundle
from hok_ai.bot_aim import target_projection, verify_skill_label
from hok_ai.bot_policy import BotPolicy
from hok_ai.bot_learning import OpponentLearner
from test_bot_match import frame, entity


def bundle(tick=30000):
    f=frame(tick);f['self_id']=1
    f['entities']=[entity(i+1,1 if i<5 else 2,x=i*100) for i in range(10)]
    f['groups']=[{'kind':'heroes','rows':10,'status':'read','issues':0}]
    f.update(collector_start_guest_ns=100000000,collector_end_guest_ns=101000000)
    for e in f['entities']:
        e.update(client_skill_array_read=True,position_backend=1,cooldowns=[],
                 client_skills=[{'core_slot':s,'cooldown_ms':0} for s in (0,1,2,3)],client_buffs_complete=False)
    raw_hks=deepcopy(f);channels=[]
    for index,(protocol,key,attach) in enumerate(zip(('HKE3','HKV3','HKM4'),
            ('native_core_observation','native_vision_observation','native_mechanics_observation'),
            ('core_effects','native_camp_visibility','native_mechanics'))):
        c={'protocol':protocol,'session_id':1,'sequence':tick+index+1,
           'collector_start_guest_ns':102000000+index*1000000,
           'collector_end_guest_ns':103000000+index*1000000,'actors':[]}
        for e in f['entities']:
            a={'game_object_id':e['game_object_id'],'core_sequence':1,'config_id':166,'camp':e['camp'],'status':'read'}
            if index==0:a.update(effects=[],native_controller=None)
            if index==2:a['mechanics']={'skill_restrictions':{'status':'read','slots':[]}}
            c['actors'].append(a)
            e[attach]=[] if index==0 else deepcopy(a)
        f[key]=deepcopy(c);channels.append(c)
    return f,raw_hks,channels


class ConsistencyAuditTests(unittest.TestCase):
    def test_passed_evidence_waits_for_input_but_validation_is_synchronous(self):
        with tempfile.TemporaryDirectory() as d:
            audit=ConsistencyAuditor(d,'roam',{'enabled':True});f=frame(30000)
            result={'status':'passed','errors':[],'unknown':[],'sequence':f['sequence']}
            with patch('hok_ai.bot_consistency_audit.verify_bundle',return_value=result) as validate:
                with audit.defer_passed_evidence():
                    r=audit.check(f,(b'a',b'b',b'c',b'd'),active=True)
                    validate.assert_called_once();self.assertEqual(r['status'],'passed')
                    root=Path(r['evidence_directory']);self.assertFalse((root/'snapshot.json').exists())
                    self.assertEqual(audit.status()['latest']['status'],'passed')
                self.assertTrue((root/'snapshot.json').exists())
                self.assertEqual((root/'frame.hks').read_bytes(),b'a')

    def test_deferred_snapshot_survives_input_failure_and_errors_alert_immediately(self):
        with tempfile.TemporaryDirectory() as d:
            notices=[];audit=ConsistencyAuditor(d,'roam',{'enabled':True},notices.append)
            f=frame(30000);result={'status':'passed','errors':[],'unknown':[],'sequence':f['sequence']}
            with patch('hok_ai.bot_consistency_audit.verify_bundle',return_value=result):
                with self.assertRaisesRegex(RuntimeError,'input failed'):
                    with audit.defer_passed_evidence():
                        r=audit.check(f,(b'a',b'b',b'c',b'd'),active=True)
                        raise RuntimeError('input failed')
                self.assertTrue((Path(r['evidence_directory'])/'snapshot.json').exists())
            with audit.defer_passed_evidence():
                r=audit.check(frame(180000),(),active=True)
                self.assertEqual(r['status'],'error');self.assertEqual(len(notices),1)
                self.assertTrue((Path(d)/'consistency-audit-alert.json').exists())

    def verify(self,f,h,c):
        with patch('hok_ai.bot_consistency_audit.game_stream.decode_frame',return_value=h), \
                patch('hok_ai.bot_consistency_audit.core_stream.decode_frame',side_effect=c):
            return verify_bundle(f,(b'hks',b'hke',b'hkv',b'hkm'))

    def test_all_ten_players_and_raw_skills_are_compared(self):
        f,h,c=bundle();self.assertEqual(self.verify(f,h,c)['status'],'passed')
        for field,value in [('position_raw',[999,0,0]),('client_skills',[{'core_slot':2,'cooldown_ms':999}])]:
            changed=deepcopy(f);changed['entities'][-1][field]=value
            result=self.verify(changed,h,c)
            self.assertEqual(result['status'],'error');self.assertTrue(any(field in e for e in result['errors']))

    def test_native_identity_or_skill_join_cannot_silently_pass(self):
        f,h,c=bundle();f['entities'][3]['native_mechanics']['core_sequence']=999
        self.assertEqual(self.verify(f,h,c)['status'],'error')

    def test_missing_player_and_skill_array_are_incomplete(self):
        f,h,c=bundle();h['entities'][2]['client_skill_array_read']=False
        f['entities'][2]['client_skill_array_read']=False
        self.assertEqual(self.verify(f,h,c)['status'],'incomplete')
        h['groups'][0]['status']='read_failed';f['groups'][0]['status']='read_failed'
        self.assertTrue(any('ten distinct' in s for s in self.verify(f,h,c)['unknown']))

    def test_bad_raw_checksum_is_an_error(self):
        raw=bytearray((Path(__file__).parent/'fixtures/hks5-training-frame.bin').read_bytes());raw[-1]^=1
        result=verify_bundle({},(bytes(raw),b'',b'',b''))
        self.assertEqual(result['status'],'error');self.assertIn('checksum',result['errors'][0].lower())

    def test_cross_sample_cooldown_changes_are_not_claimed_exact_or_atomic(self):
        f,h,c=bundle();cd=[{'core_slot':2,'remaining_ms':0,'confirmed':True}]
        for e in (f['entities'][0],h['entities'][0]):
            e['cooldowns']=deepcopy(cd);e['client_skills'][2]['cooldown_ms']=9000
        result=self.verify(f,h,c)
        self.assertEqual(result['status'],'incomplete');self.assertFalse(result['atomic_snapshot'])

    def test_three_spaced_checks_reset_on_same_source_clock_restart(self):
        with tempfile.TemporaryDirectory() as d:
            notices=[];audit=ConsistencyAuditor(d,'roam',{'enabled':True},notices.append)
            with patch('hok_ai.bot_consistency_audit.verify_bundle',return_value={
                    'status':'passed','errors':[],'unknown':[],'sequence':1}):
                for tick in (1000,30000,31000,180000,420000,900000):
                    f=frame(tick);audit.check(f,(b'a',b'b',b'c',b'd'),active=True)
                self.assertEqual(audit.completed,3);self.assertEqual(len(list(Path(d).glob('consistency-audits/*'))),3)
                f=frame(1000);audit.check(f,(),active=True);self.assertEqual(audit.completed,0)
                f=frame(30000);audit.check(f,(b'a',b'b',b'c',b'd'),active=True)
                self.assertEqual(audit.completed,1);self.assertEqual(audit.match_number,2)
            self.assertEqual(notices,[])

    def test_no_lobby_or_paused_checks_and_persistent_error_notice(self):
        with tempfile.TemporaryDirectory() as d:
            notices=[];audit=ConsistencyAuditor(d,'jungle',{'enabled':True},notices.append)
            f=frame(30000);self.assertIsNone(audit.check(f,(),active=False))
            f['match_clock']['paused']=True;self.assertIsNone(audit.check(f,(),active=True))
            f['match_clock']['paused']=False
            r=audit.check(f,(),active=True)
            self.assertEqual(r['status'],'error');self.assertEqual(len(notices),1)
            self.assertTrue((Path(d)/'consistency-audit-alert.json').is_file())

    def test_delayed_checkpoint_does_not_cause_three_checks_in_three_frames(self):
        with tempfile.TemporaryDirectory() as d:
            audit=ConsistencyAuditor(d,'roam',{'enabled':True,'desktop_notifications':False})
            with patch('hok_ai.bot_consistency_audit.verify_bundle',return_value={
                    'status':'passed','errors':[],'unknown':[],'sequence':1}):
                audit.check(frame(1000),(),active=True)
                audit.check(frame(500000),(),active=True)
                self.assertIsNone(audit.check(frame(501000),(),active=True))
                self.assertEqual(audit.completed,1)

    def test_persistent_independent_conflict_requires_a_second_advancing_sample(self):
        with tempfile.TemporaryDirectory() as d:
            notices=[];audit=ConsistencyAuditor(d,'roam',{'enabled':True},notices.append)
            conflict={'identity':[8,9,175,1],'core_slot':2,'original_ms':0,'client_ms':9000}
            with patch('hok_ai.bot_consistency_audit.verify_bundle',side_effect=[
                    {'status':'incomplete','sequence':100,'errors':[],'unknown':['cooldown differs'],'independent_disagreements':[conflict]},
                    {'status':'incomplete','sequence':104,'errors':[],'unknown':['cooldown differs'],'independent_disagreements':[conflict]}]):
                first=audit.check(frame(30000),(b'a',b'b',b'c',b'd'),active=True)
                self.assertEqual(first['status'],'pending_confirmation');self.assertEqual(notices,[])
                self.assertIsNone(audit.check(frame(30000),(),active=True))
                second=audit.check(frame(30500),(b'e',b'f',b'g',b'h'),active=True)
                self.assertEqual(second['status'],'error');self.assertEqual(len(notices),1)
                root=Path(second['evidence_directory'])
                self.assertEqual((root/'frame.hks').read_bytes(),b'a')
                self.assertEqual((root/'confirmation-frame.hks').read_bytes(),b'e')
                self.assertEqual(audit.completed,1)

    def test_ending_before_confirmation_preserves_initial_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            audit=ConsistencyAuditor(d,'roam',{'enabled':True,'desktop_notifications':False})
            with patch('hok_ai.bot_consistency_audit.verify_bundle',return_value={
                    'status':'incomplete','sequence':100,'errors':[],'unknown':[],
                    'independent_disagreements':[{'identity':[1,1,175,1],'core_slot':2}]}):
                r=audit.check(frame(30000),(b'a',b'b',b'c',b'd'),active=True)
                p=Path(r['evidence_directory'])/'snapshot.json';original=p.read_bytes()
                audit.finish();self.assertEqual(p.read_bytes(),original)
                self.assertEqual(audit.latest['status'],'incomplete')

    def test_live_error_frame_never_reaches_policy_or_learning(self):
        from hok_ai.bot_match import ROOT, run_agent
        config=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        config.update(native_candidate=None,navigation=None,end_screen=None,decision_hz=1000,
            require_fresh_match_start=False,consistency_audit={'enabled':True,
            'checkpoints_game_seconds':[0,180,420],'desktop_notifications':False})
        binding={'slot_id':'clash','role_id':0,'hero_id':166,'serial':'127.0.0.1:19999',
                 'port':20000,'touch_profile':'standard1600'}
        stop=threading.Event();touch=Mock();touch.close.return_value=[]
        def dispatch(label,**kwargs):
            self.assertEqual(label['operation'],'NOOP');self.assertEqual(label['reason'],'capture_consistency_audit_error')
            stop.set();return {'executed':False,'status':'noop'}
        touch.dispatch.side_effect=dispatch
        with tempfile.TemporaryDirectory() as d,patch('hok_ai.bot_match.GameClient') as factory, \
                patch('hok_ai.bot_match.AdbTouch',return_value=touch), \
                patch('hok_ai.bot_match.BotPolicy.decide',side_effect=AssertionError('Unsafe frame reached policy')):
            factory.return_value.__enter__.return_value.pull_with_core.return_value=(frame(30000),[b'bad']*4)
            config['stop_file']=str(Path(d)/'STOP_BOTS')
            result=run_agent(config,binding,Path(d)/'agent',5,True,stop)
            self.assertEqual(result['status'],'completed');self.assertEqual(result['input_dispatches'],0)
            self.assertEqual(result['learning_updates'],0);self.assertEqual(result['consistency_audit']['alerts'],1)


class AimGeometryTests(unittest.TestCase):
    def setUp(self):
        self.frame=frame();self.frame['camera_matrix_raw']=[.04,0,0,0,0,0,0,0,0,.04,0,0,0,0,0,1]
        self.own=entity(1,1);self.target=entity(2,2,3000,2000)
        self.profile={'resolution':[1600,900],'projection_calibrated':True,'buttons':{'skill_2':[.81,.697]}}

    def test_actual_target_projection_and_reversed_drag_detection(self):
        projection,problem=target_projection(self.frame,self.own,self.target,self.profile)
        self.assertIsNone(problem);dx,dy=projection['direction']
        label={'operation':'DRAG','start':[.8,.7],'end':[.8+dx*70/1599,.7+dy*70/899]}
        self.assertEqual(verify_skill_label(label,self.frame,self.own,self.target,self.profile)['status'],'passed')
        label['end']=[.8-dx*70/1599,.7-dy*70/899]
        self.assertEqual(verify_skill_label(label,self.frame,self.own,self.target,self.profile)['status'],'error')

    def test_offscreen_and_invalid_matrix_block_skill(self):
        self.target['position_raw']=[1000000,0,0]
        self.assertEqual(target_projection(self.frame,self.own,self.target,self.profile)[1],'target_or_self_outside_viewport')
        self.frame['camera_matrix_raw']=[float('nan')]*16
        self.assertEqual(target_projection(self.frame,self.own,self.target,self.profile)[1],'invalid_camera_or_position')

    def test_policy_uses_actual_target_and_logs_geometry(self):
        policy=BotPolicy({'role_id':4,'aim_checks':{'enabled':True},'skill_gestures':{'2':{'mode':'direction_drag'}}},self.profile,OpponentLearner())
        r=policy.skill_gesture({'action':'NOOP','operation':'NOOP'},self.frame,self.own,self.target,2,100)
        self.assertEqual(r['action'],'SKILL_2');self.assertGreater(r['aim_check']['direction_cosine'],.999)
        self.assertFalse(r['aim_check']['target_hit_verified'])
        self.target['position_raw']=[1000000,0,0]
        r=policy.skill_gesture({'action':'NOOP','operation':'NOOP'},self.frame,self.own,self.target,2,100)
        self.assertEqual(r['action'],'NOOP')


if __name__=='__main__':unittest.main()
