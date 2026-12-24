from copy import deepcopy
import hashlib
import gzip
import json
from pathlib import Path
from io import BytesIO
import tempfile
import time
import unittest
import threading
from unittest.mock import patch

from hok_ai.bot_episode import EndScreenDetector, EpisodeTracker, ManualRestartGate
from hok_ai.bot_navigation import MovementGraph
from hok_ai.bot_learning import OpponentLearner
from hok_ai.bot_policy import BotPolicy
from hok_ai.bot_match import run_agent
from hok_ai.background_touch import DeviceLease

ROOT=Path(__file__).resolve().parents[1]


def sample(tick=0,x=0,z=0):
    own={'id':1,'kind':'heroes','game_object_id':1,'managed_core_sequence':1,'presentation_config_id':107,
         'camp':1,'position_raw':[x,0,z],'placement_hint':'world_coordinate_candidate','hp':1000,'max_hp':1000,
         'relation_to_self':'self','client_control':{'is_dead':False,'is_dying':False,'no_move':False,'frozen':False},'client_skills':[]}
    enemy=deepcopy(own);enemy.update(id=2,game_object_id=2,camp=2,relation_to_self='enemy',position_raw=[15000,0,0])
    return {'protocol':'HKS5','session_id':1,'sequence':tick+1,'source_tick':tick,'self_camp':1,
            'host_receive_perf_ns':time.monotonic_ns(),'match_clock_seconds':tick/1000,
            'match_clock':{'source_identity':44,'logic_tick_ms':tick,'paused':False},'entities':[own,enemy],
            'camera_matrix_raw':[1,0,0,0,0,0,0,0,0,1,0,0,0,0,0,1]}


class MovementGraphTests(unittest.TestCase):
    def make_u(self):
        graph=MovementGraph('test-map',1000)
        for tick,(x,z) in enumerate(((0,0),(0,3000),(3000,3000),(3000,0))):
            f=sample(tick*500,x,z);f['entities']=f['entities'][:1];graph.observe(f)
        return graph

    def test_only_observed_edges_route_around_unobserved_shortcut(self):
        graph=self.make_u()
        route=graph.route([0,0,0],[3000,0,0])
        self.assertEqual(route['waypoint'],[0,0,3000])
        self.assertEqual(route['path_length_raw'],9000)
        self.assertFalse(route['collision_map_verified'])

    def test_blocked_bridge_and_distant_anchor_do_not_invent_routes(self):
        graph=self.make_u();route=graph.route([0,0,0],[3000,0,0]);graph.penalize(route['first_edge'])
        self.assertIsNone(graph.route([0,0,0],[3000,0,0]))
        self.assertIsNone(graph.route([50000,0,50000],[3000,0,0]))

    def test_teleport_identity_change_and_skill_start_not_walking_edges(self):
        for mode in ('teleport','identity','skill','death'):
            graph=MovementGraph('test');a=sample();a['entities']=a['entities'][:1];graph.observe(a)
            b=sample(500,3000,0);b['entities']=b['entities'][:1]
            if mode=='teleport':b['entities'][0]['position_raw'][0]=30000
            elif mode=='identity':b['entities'][0]['managed_core_sequence']=2
            elif mode=='death':b['entities'][0]['client_control']['is_dead']=True
            else:
                a=sample();a['entities']=a['entities'][:1];a['entities'][0]['client_skills']=[{'core_slot':1,'cooldown_ms':0}]
                graph=MovementGraph('test');graph.observe(a)
                b['entities'][0]['client_skills']=[{'core_slot':1,'cooldown_ms':1000}]
            with self.subTest(mode=mode):
                graph.observe(b);self.assertFalse(graph.edges)

    def test_persistence_and_map_separation(self):
        graph=self.make_u()
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'graph.json';graph.save(path)
            restored=MovementGraph.load(path,'test-map')
            self.assertEqual(restored.route([0,0,0],[3000,0,0])['path_length_raw'],9000)
            with self.assertRaises(ValueError):MovementGraph.load(path,'other-map')


class EpisodeTests(unittest.TestCase):
    def test_manual_restart_requires_fresh_advancing_clocks(self):
        gate=ManualRestartGate();gate.hold()
        self.assertFalse(gate.consider(sample(100)))
        self.assertFalse(gate.consider(sample(100)))
        self.assertTrue(gate.consider(sample(600)))
        gate.resume();self.assertFalse(gate.waiting)
        gate.hold();f=sample();f['match_clock']=None
        self.assertFalse(gate.consider(f));self.assertFalse(gate.consider(sample(100)))

    def test_unknown_telemetry_is_not_a_result(self):
        tracker=EpisodeTracker();tracker.observe(sample())
        f=sample(500);f['match_clock']=None;tracker.observe(f)
        result=tracker.finish('timeout')
        self.assertIsNone(result['winner']);self.assertFalse(result['complete_start_to_end'])
        self.assertEqual(tracker.report()['unknown_clock_frames_total'],1)
        self.assertEqual(tracker.report()['unassigned_unknown_clock_frames'],0)

    def test_visual_outcome_keeps_mid_match_coverage_incomplete(self):
        tracker=EpisodeTracker();tracker.observe(sample(8000));tracker.observe(sample(8500))
        result=tracker.finish('visual_match_end','defeat')
        self.assertEqual(result['winner'],2);self.assertFalse(result['complete_start_to_end'])

    def test_reset_separates_episodes(self):
        tracker=EpisodeTracker();tracker.observe(sample(5000));tracker.observe(sample(100))
        self.assertEqual(len(tracker.finished),1)
        self.assertIsNone(tracker.finished[0]['winner'])
        result=tracker.finish('visual_match_end','defeat')
        self.assertTrue(result['complete_start_to_end'])

    def test_two_real_end_variants_and_negative_gameplay_screens(self):
        cfg=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))['end_screen']
        detector=EndScreenDetector(ROOT/cfg['defeat_reference'],cfg['sha256'],variants=[(ROOT/v['path'],v['sha256']) for v in cfg['variants']])
        for path in (cfg['defeat_reference'],cfg['variants'][0]['path']):
            self.assertEqual(detector.classify((ROOT/path).read_bytes())['result'],'defeat')
        self.assertIsNone(detector.classify((ROOT/'data/bot-ui/in-match-negative-1600x900.png').read_bytes())['result'])
        from PIL import Image
        import numpy as np
        for pixels in (np.zeros((900,1600,3),dtype=np.uint8),np.random.default_rng(10).integers(0,256,(900,1600,3),dtype=np.uint8)):
            buffer=BytesIO();Image.fromarray(pixels).save(buffer,format='PNG')
            self.assertIsNone(detector.classify(buffer.getvalue())['result'])
        with self.assertRaises(ValueError):EndScreenDetector(ROOT/cfg['defeat_reference'],'0'*64)


class AimingAndRecoveryTests(unittest.TestCase):
    def setUp(self):
        cfg=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        self.binding=deepcopy(cfg['agents'][1]);self.profile=cfg['touch_profiles']['standard1600']
        self.policy=BotPolicy(self.binding,self.profile,OpponentLearner())

    def ready(self,slot,tick=500):
        f=sample(tick);f['entities'][1]['position_raw'][0]=4000
        f['entities'][0]['client_skills']=[{'core_slot':slot,'level':1,'is_cd_ready':True,'is_enabled':True,'is_unloaded':False}]
        return f

    def test_direction_and_area_casts_use_projected_drag(self):
        for slot in (1,2,3):
            policy=BotPolicy(self.binding,self.profile,OpponentLearner());policy.decide(sample())
            action=policy.decide(self.ready(slot))
            self.assertEqual(action['operation'],'DRAG');self.assertGreater(action['end'][0],action['start'][0])
            self.assertIsNone(action['castable']);self.assertFalse(action['aim_semantics_complete'])

    def test_channel_wait_suppresses_following_attack(self):
        self.binding['skill_gestures']['3']={'mode':'channel_drag','channel_wait_ms':1800}
        self.policy.decide(sample());self.policy.decide(self.ready(3))
        action=self.policy.decide(self.ready(3,1000))
        self.assertEqual(action['operation'],'NOOP');self.assertEqual(action['reason'],'allow_provisional_channel_to_finish')

    def test_clock_reset_clears_old_channel_and_recovery(self):
        self.policy.decide(sample(10000));self.policy.channel_until=12000;self.policy.recovery_until=13000
        self.assertEqual(self.policy.decide(sample(100))['operation'],'NOOP')
        action=self.policy.decide(sample(600))
        self.assertEqual(action['action'],'MOVE')
        self.assertFalse(action.get('obstacle_escape_heuristic',False))

    def test_jitter_without_goal_progress_triggers_escape_and_blacklist(self):
        self.policy.decide(sample())
        observed=[]
        for i in range(1,28):
            action=self.policy.decide(sample(i*500,x=(i%3-1)*150))
            observed.append(action)
        self.assertTrue(any(a.get('stuck_window_detected') for a in observed))
        self.assertTrue(any(a.get('target_temporarily_blacklisted') for a in observed))
        self.assertTrue(any(a.get('reason')=='objectives_temporarily_unreachable' for a in observed))

    def test_target_lock_does_not_chase_small_distance_swaps(self):
        self.policy.decide(sample())
        f=sample(500);other=deepcopy(f['entities'][1]);other.update(id=3,game_object_id=3,position_raw=[15100,0,0]);f['entities'].append(other)
        first=self.policy.decide(f)
        f=deepcopy(f);f['match_clock']['logic_tick_ms']=1000;f['host_receive_perf_ns']=time.monotonic_ns()
        f['entities'][2]['position_raw'][0]=14900
        second=self.policy.decide(f)
        self.assertEqual(first['target_identity'],second['target_identity'])


class RunArchiveTests(unittest.TestCase):
    def test_one_controller_per_device_and_automatic_release(self):
        with tempfile.TemporaryDirectory() as directory:
            with DeviceLease(directory,'127.0.0.1:16416'):
                with self.assertRaises(RuntimeError):
                    with DeviceLease(directory,'127.0.0.1:16416'):pass
                with DeviceLease(directory,'127.0.0.1:16512'):pass
            with DeviceLease(directory,'127.0.0.1:16416'):pass

    def setUp(self):
        self.config=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        self.config.pop('navigation',None);self.config.pop('end_screen',None)
        self.stop_directory=tempfile.TemporaryDirectory()
        self.addCleanup(self.stop_directory.cleanup)
        self.config['stop_file']=str(Path(self.stop_directory.name)/'STOP_TEST')
        self.config['wait_for_manual_restart']=False
        self.config['recover_collector_disconnects']=False
        self.config['decision_hz']=10
        self.binding=deepcopy(self.config['agents'][1]);self.binding.pop('model',None)

    def test_compressed_snapshot_and_model_survive_transport_failure(self):
        f=sample();f['future_unmapped_fields']={'value':None,'raw':[1,2,3]}
        with tempfile.TemporaryDirectory() as temporary,patch('hok_ai.bot_match.GameClient') as client,patch('hok_ai.bot_match.AdbTouch') as touch:
            touch.return_value.dispatch.return_value={'executed':False}
            touch.return_value.close.return_value=[{'event':'UP','pointer_down':False}]
            client.return_value.__enter__.return_value.pull_with_core.side_effect=[(f,[b'x']*4),ConnectionError('test disconnect')]
            output=Path(temporary)/'capture'
            result=run_agent(self.config,self.binding,output,1,False,threading.Event())
            self.assertEqual(result['status'],'failed')
            with gzip.open(output/'observations.jsonl.gz','rt',encoding='utf-8') as stream:
                rows=[json.loads(s) for s in stream]
            self.assertEqual(rows,[f]);self.assertTrue((output/'opponent-model.npz').exists())
            self.assertEqual(len((output/'operations.jsonl').read_text(encoding='utf-8').splitlines()),1)
            touch.return_value.close.assert_called_once()
            self.assertEqual(result['pointer_cleanup_events'],[{'event':'UP','pointer_down':False}])

    def test_repeated_end_evidence_stops_without_touches(self):
        configured=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        self.config['end_screen']=configured['end_screen']
        self.config['end_screen']['probe_interval_s']=.5
        self.config['decision_hz']=2
        unknown=sample(500);unknown['match_clock']=None;unknown['match_clock_seconds']=None;unknown['entities']=[]
        raw=(ROOT/self.config['end_screen']['defeat_reference']).read_bytes()
        with tempfile.TemporaryDirectory() as temporary,patch('hok_ai.bot_match.GameClient') as client,patch('hok_ai.bot_match.AdbTouch') as touch:
            touch.return_value.close.return_value=[]
            client.return_value.__enter__.return_value.pull_with_core.side_effect=[(sample(),[b'x']*4)]+[(unknown,[b'x']*4)]*10
            touch.return_value.dispatch.return_value={'executed':False}
            touch.return_value.route.return_value={'physical_display':'123'}
            touch.return_value.command.return_value=raw
            output=Path(temporary)/'capture'
            result=run_agent(self.config,self.binding,output,8,False,threading.Event())
            self.assertEqual(result['status'],'match_ended')
            self.assertGreaterEqual(result['frames'],5);self.assertLessEqual(result['frames'],11)
            self.assertEqual(len(result['end_screen_evidence']),2)
            self.assertEqual(result['episodes'][0]['winner'],2)

    def test_waiting_runner_resumes_only_after_restart_and_clear_screen(self):
        configured=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        self.config['end_screen']=configured['end_screen'];self.config['wait_for_manual_restart']=True
        self.config['end_screen']['probe_interval_s']=.5
        self.config['decision_hz']=2
        unknown=sample();unknown['match_clock']=None;unknown['match_clock_seconds']=None;unknown['entities']=[]
        frames=[sample(10000)]+[unknown]*10+[sample(100),sample(600),sample(1100),sample(1600),sample(2100)]
        stop=threading.Event();index=0
        def pull(*args,**kwargs):
            nonlocal index
            value=deepcopy(frames[index]);value['host_receive_perf_ns']=time.monotonic_ns();index+=1
            if index==len(frames):stop.set()
            return value,[b'x']*4
        with tempfile.TemporaryDirectory() as temporary,patch('hok_ai.bot_match.GameClient') as client,patch('hok_ai.bot_match.AdbTouch') as touch:
            touch.return_value.close.return_value=[]
            client.return_value.__enter__.return_value.pull_with_core.side_effect=pull
            touch.return_value.dispatch.return_value={'executed':False}
            touch.return_value.route.return_value={'physical_display':'123'}
            touch.return_value.command.side_effect=[(ROOT/self.config['end_screen']['defeat_reference']).read_bytes()]*2+[(ROOT/'data/bot-ui/in-match-negative-1600x900.png').read_bytes()]
            output=Path(temporary)/'capture';result=run_agent(self.config,self.binding,output,12,False,stop)
            self.assertEqual(result['status'],'completed');self.assertEqual(len(result['episodes']),2)
            rows=[json.loads(s) for s in (output/'operations.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual(rows[11]['label']['reason'],'waiting_for_manual_restart')
            self.assertFalse(rows[11]['learning_active'])
            self.assertEqual(rows[13]['label']['action'],'MOVE')


if __name__=='__main__':unittest.main()
