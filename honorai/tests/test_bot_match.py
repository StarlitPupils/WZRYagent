from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import gzip
import time
import unittest
from unittest.mock import patch, Mock

import numpy as np

from hok_ai.background_touch import AdbTouch
from hok_ai.bot_learning import OpponentLearner
from hok_ai.bot_observation import actors, features, context
from hok_ai.bot_policy import BotPolicy
from hok_ai.bot_match import validate_config, action_feedback, dispatch_with_recovery, run_agent

ROOT=Path(__file__).resolve().parents[1]


def entity(object_id,camp,x=0,z=0,hero=166):
    return {'id':object_id,'game_object_id':object_id,'managed_core_sequence':1,'presentation_config_id':hero,
            'config_id':hero,'camp':camp,'kind':'heroes','actor_type_raw':0,'position_raw':[x,0,z],
            'placement_hint':'world_coordinate_candidate','hp':1000,'max_hp':1000,
            'relation_to_self':'self' if camp==1 else 'enemy',
            'client_control':{'is_dead':False,'is_dying':False,'is_auto_ai':camp==2,'no_move':False,'frozen':False},
            'client_skills':[]}


def frame(tick=100):
    return {'protocol':'HKS5','session_id':1,'sequence':tick,'source_tick':tick,
            'host_receive_perf_ns':time.monotonic_ns(),'self_camp':1,'match_clock_seconds':tick/1000,
            'match_clock':{'logic_tick_ms':tick,'source_identity':99,'paused':False},
            'entities':[entity(1,1),entity(2,2,15000,0)],
            'camera_matrix_raw':[1,0,0,0,0,0,0,0,0,1,0,0,0,0,0,1]}


class BotLearningTests(unittest.TestCase):
    def test_features_mask_unknowns_and_deduplicate_decision_view(self):
        f=frame();copy=deepcopy(f['entities'][1]);copy['kind']='other_actor_candidates'
        f['entities'].append(copy)
        self.assertEqual(len(actors(f)),2)
        x=features(f,f['entities'][0])
        self.assertEqual(x.shape,(32,))
        self.assertEqual(x[1],0)
        self.assertEqual(x[17],0)  # Unknown energy has an explicit false validity mask.
        self.assertEqual(len(f['entities']),3)

    def test_same_tick_not_counted_and_enemy_bot_only(self):
        learner=OpponentLearner();f=frame()
        self.assertEqual(learner.observe(f),[])
        self.assertEqual(learner.observe(f),[])
        f=frame(300);f['entities'][1]['position_raw'][0]+=1000
        labels=learner.observe(f)
        self.assertEqual(len(labels),1)
        self.assertEqual(labels[0]['direction_class'],8)  # Rotate camp 2 into camp 1's coordinates.
        self.assertFalse(labels[0]['actual_input_observed'])
        f=frame(500);f['entities'][1]['client_control']['is_auto_ai']=False
        self.assertEqual(learner.observe(f),[])

    def test_session_identity_teleport_and_control_reset(self):
        for change in ('session','identity','teleport','frozen','paused','backwards'):
            learner=OpponentLearner();learner.observe(frame())
            f=frame(300)
            if change=='session':f['session_id']=2
            elif change=='identity':f['entities'][1]['managed_core_sequence']=2
            elif change=='teleport':f['entities'][1]['position_raw'][0]+=15000
            elif change=='frozen':f['entities'][1]['client_control']['frozen']=True
            elif change=='paused':f['match_clock']['paused']=True
            else:f['match_clock']['logic_tick_ms']=50
            with self.subTest(change=change):self.assertEqual(learner.observe(f),[])

    def test_explicit_bot_room_identity_can_replace_unreliable_auto_flag(self):
        learner=OpponentLearner(confirmed_bot_camp=2)
        before=frame();before['entities'][1]['client_control']['is_auto_ai']=False
        learner.observe(before)
        after=frame(300);after['entities'][1]['client_control']['is_auto_ai']=False
        after['entities'][1]['position_raw'][0]+=1000
        labels=learner.observe(after)
        self.assertEqual(len(labels),1)
        self.assertEqual(labels[0]['bot_identity_basis'],'room_bot_camp_confirmation')

    def test_learning_changes_predictions_and_checkpoint_roundtrip(self):
        learner=OpponentLearner()
        for i in range(100):
            f=frame(100+i*100);f['entities'][1]['position_raw'][0]+=i*100
            learner.observe(f)
        self.assertEqual(learner.updates,99)
        self.assertGreater(learner.predict(features(f,f['entities'][1]))['confidence'],.5)
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'model.npz';learner.save(path)
            restored=OpponentLearner.load(path)
            np.testing.assert_equal(restored.weights,learner.weights)
            self.assertEqual(restored.updates,99)
            self.assertEqual(restored.counts,learner.counts)
            np.testing.assert_equal(restored.macro_weights,learner.macro_weights)


class TouchTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        self.profile=deepcopy(self.config['touch_profiles']['standard1600'])
        self.profile['calibrated']=True
        self.touch=AdbTouch('adb','127.0.0.1:16416',self.profile)
        self.label={'operation':'DRAG','start':[.1,.8],'end':[.2,.7],'duration_ms':200,
                    'deadline_host_ns':time.monotonic_ns()+1_000_000_000}
        self.routing=b"FocusedDisplayId: 3\n displayId=3, name='com.tencent.tmgp.sgame/SGameActivity'\nViewport INTERNAL: displayId=3, uniqueId=local:123, port=2, logicalFrame=[0, 0, 1600, 900]\n"

    def test_android_display_routing_without_windows_focus(self):
        with patch.object(self.touch,'command',side_effect=[self.routing,b'']) as command:
            result=self.touch.dispatch(self.label,execute=True)
            self.assertTrue(result['executed'])
            self.assertEqual(command.call_args.args[:4],('shell','input','-d','3'))
            self.assertFalse(result['game_acceptance_verified'])

    def test_transient_ack_failure_is_not_retried_or_claimed_executed(self):
        with patch.object(self.touch,'dispatch',side_effect=TimeoutError('ack timeout')) as dispatch:
            result=dispatch_with_recovery(self.touch,self.label,True)
        dispatch.assert_called_once()
        self.assertFalse(result['executed']);self.assertTrue(result['input_outcome_unknown'])
        self.assertTrue(result['retry_requires_new_observation'])

    def test_invalid_touch_configuration_still_fails(self):
        with patch.object(self.touch,'dispatch',side_effect=ValueError('uncalibrated')):
            with self.assertRaises(ValueError):dispatch_with_recovery(self.touch,self.label,True)

    def test_long_press_same_start_and_end(self):
        self.label.update(operation='HOLD');self.label.pop('end')
        with patch.object(self.touch,'command',side_effect=[self.routing,b'']) as command:
            self.touch.dispatch(self.label,execute=True)
            args=command.call_args.args
            self.assertEqual(args[5:7],args[7:9])

    def test_stale_and_bad_calibration_do_not_send_input(self):
        self.label['deadline_host_ns']=0
        with patch.object(self.touch,'command') as command:
            self.assertEqual(self.touch.dispatch(self.label,execute=True)['status'],'expired')
            command.assert_not_called()
        self.label['deadline_host_ns']=time.monotonic_ns()+1_000_000_000
        self.profile['calibrated']=False
        with self.assertRaises(ValueError):self.touch.dispatch(self.label,execute=True)

    def test_wrong_app_resolution_and_invalid_coordinates_rejected(self):
        for raw in (self.routing.replace(b'sgame',b'other'),self.routing.replace(b'1600',b'1280')):
            with patch.object(self.touch,'command',return_value=raw),self.assertRaises(ValueError):
                self.touch.dispatch(self.label,execute=True)
        self.label['start']=[-1,.5]
        with self.assertRaises(ValueError):self.touch.dispatch(self.label)


class BotPolicyTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        self.binding=deepcopy(self.config['agents'][0])
        self.binding.update(hero_id=166,role_id=0)
        self.profile=deepcopy(self.config['touch_profiles']['standard1600'])
        self.profile['projection_calibrated']=True
        self.policy=BotPolicy(self.binding,self.profile,OpponentLearner())

    def test_two_advancing_ticks_then_continuous_joystick(self):
        self.assertEqual(self.policy.decide(frame())['operation'],'NOOP')
        label=self.policy.decide(frame(300))
        self.assertEqual(label['action'],'MOVE')
        self.assertEqual(label['operation'],'JOYSTICK')
        self.assertTrue(label['continuous_hold'])
        self.assertNotIn('duration_ms',label)
        self.assertGreater(label['end'][0],label['start'][0])
        self.assertEqual(self.policy.decide(frame(300))['operation'],'NOOP')

    def test_wrong_hero_pause_death_and_unknown_do_not_operate(self):
        for change in ('hero','pause','dead','control'):
            f=frame()
            if change=='hero':f['entities'][0]['presentation_config_id']=107
            elif change=='pause':f['match_clock']['paused']=True
            elif change=='dead':f['entities'][0]['client_control']['is_dead']=True
            else:f['entities'][0]['client_control']=None
            self.assertIsNotNone(context(f,166)[1])

    def test_skill_attempt_is_not_final_castability(self):
        self.policy.decide(frame())
        f=frame(300);f['entities'][1]['position_raw'][0]=1000
        f['entities'][0]['client_skills']=[{'core_slot':1,'level':1,'is_cd_ready':True,'is_enabled':True,'is_unloaded':False}]
        label=self.policy.decide(f)
        self.assertEqual(label['action'],'SKILL_1')
        self.assertIsNone(label['castable'])
        self.assertFalse(label['eligibility_complete'])
        f=frame(500);f['entities'][1]['position_raw'][0]=1000
        f['entities'][0]['client_skills']=[{'core_slot':1,'level':1,'is_cd_ready':False,'is_enabled':True,'is_unloaded':False}]
        self.assertEqual(self.policy.decide(f)['action'],'ATTACK')

    def test_config_uses_zhaoyun_and_distinct_endpoints(self):
        active=validate_config(self.config)
        self.assertEqual(active[1]['hero_id'],107)
        self.config['agents'][1]['port']=active[0]['port']
        with self.assertRaises(ValueError):validate_config(self.config)

    def test_native_blocker_prevents_exploratory_skill(self):
        self.policy.decide(frame())
        f=frame(300);f['entities'][1]['position_raw'][0]=1000
        f['entities'][0]['client_skills']=[{'core_slot':1,'level':1,'is_cd_ready':True,'is_enabled':True,'is_unloaded':False}]
        f['entities'][0]['native_mechanics']={'mechanics':{'skill_restrictions':{'slots':[{'core_slot':1,'cast_evidence':{'known_blocking':True}}]}}}
        self.assertEqual(self.policy.decide(f)['action'],'ATTACK')

    def test_feedback_preserves_observation_scope_and_identity(self):
        before=frame();before['entities'][0]['client_skills']=[{'core_slot':1,'cooldown_ms':0}]
        after=frame(300);after['entities'][0]['position_raw'][0]=100
        after['entities'][0]['client_skills']=[{'core_slot':1,'cooldown_ms':3000}]
        previous={'frame':before,'label':{'action':'SKILL_1'}}
        feedback=action_feedback(previous,after)
        self.assertEqual(feedback['self_displacement_raw'],[100,0,0])
        self.assertEqual(feedback['cooldown_start_observations'][0]['after_ms'],3000)
        self.assertFalse(feedback['game_acceptance_verified'])
        after['entities'][0]['managed_core_sequence']=2
        self.assertIsNone(action_feedback(previous,after))

    def test_three_transport_failures_stop_with_complete_frame_journals(self):
        config=deepcopy(self.config)
        config.update(native_candidate=None,navigation=None,end_screen=None,decision_hz=1000)
        binding={'slot_id':'clash','role_id':0,'hero_id':166,'serial':'127.0.0.1:19999',
                 'port':20000,'touch_profile':'standard1600'}
        client=Mock()
        client.pull_with_core.side_effect=[(frame(tick),[b'raw']*4) for tick in (100,300,500)]
        touch=Mock();touch.dispatch.side_effect=TimeoutError('ack timeout');touch.close.return_value=[]
        with tempfile.TemporaryDirectory() as temporary, \
                patch('hok_ai.bot_match.GameClient') as factory,patch('hok_ai.bot_match.AdbTouch',return_value=touch):
            factory.return_value.__enter__.return_value=client
            output=Path(temporary)/'agent'
            config['stop_file']=str(Path(temporary)/'STOP_BOTS')
            report=run_agent(config,binding,output,5,True,threading.Event())
            self.assertTrue(factory.call_args.kwargs['readonly_configurations'])
            self.assertTrue(factory.return_value.readonly_skill_evidence_cache)
            self.assertEqual(report['status'],'failed')
            self.assertEqual(report['input_transport_failures'],3)
            self.assertEqual(report['frames'],3)
            with gzip.open(output/'observations.jsonl.gz','rt',encoding='utf-8') as stream:
                self.assertEqual(len(stream.readlines()),3)
            operations=[json.loads(line) for line in (output/'operations.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual(len(operations),3)
            self.assertTrue(all(op['dispatch']['input_outcome_unknown'] for op in operations))
            self.assertEqual(len((output/'rewards.jsonl').read_text(encoding='utf-8').splitlines()),3)


if __name__=='__main__':unittest.main()
