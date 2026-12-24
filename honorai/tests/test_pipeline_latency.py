from copy import deepcopy
import io,json,unittest
from unittest.mock import patch
import numpy as np
from test_bot_match import frame,entity
from hok_ai.observation_views import NativeFrame
from hok_ai.bot_observation import actors,sorted_heroes,enemy_buildings
from hok_ai.bot_rich_features import rich_features
from hok_ai.bot_observer import player_context
from hok_ai.pipeline_latency import measured,LatencyWindow
from hok_ai.bot_recording import FrameEvidence


class PipelineLatencyTests(unittest.TestCase):
    def test_start_budget_excludes_real_gesture_duration_without_subtraction(self):
        f={'bundle_request_start_perf_ns':0,'host_receive_perf_ns':10_000_000}
        row=measured(f,{'operation':'DRAG','duration_ms':400},{'executed':True,'host_start_ns':40_000_000,
            'host_input_command_sent_ns':45_000_000,'input_start_ack_host_ns':65_000_000,
            'input_start_observation':'guest_pre_input_command_notification','host_end_ns':455_000_000},
            bundle_ready_ns=25_000_000,decision_start_ns=30_000_000,dispatch_end_ns=456_000_000)
        self.assertEqual(row['request_to_input_start_upper_bound_ms'],65)
        self.assertTrue(row['under_150ms_to_input_start']);self.assertFalse(row['under_150ms_to_ack'])
        self.assertFalse(row['gesture_duration_included_in_start_target'])
        self.assertFalse(row['actual_motion_event_start_verified'])

    def test_unknown_legacy_start_is_not_inferred_from_completion_minus_duration(self):
        row=measured({'bundle_request_start_perf_ns':0}, {'operation':'DRAG','duration_ms':400},
            {'executed':True,'host_start_ns':20_000_000,'host_end_ns':450_000_000},
            bundle_ready_ns=10_000_000,decision_start_ns=15_000_000,dispatch_end_ns=451_000_000)
        self.assertIsNone(row['request_to_input_start_upper_bound_ms']);self.assertIsNone(row['under_150ms_to_input_start'])

    def test_start_window_counts_real_breaches_and_unknowns(self):
        window=LatencyWindow()
        for value in (60,90,180,None):window.observe({'operation':'DRAG','request_to_input_start_upper_bound_ms':value})
        stats=window.report()['by_input_start']['DRAG']
        self.assertEqual(stats['samples'],3);self.assertEqual(stats['unknown_start_samples'],1)
        self.assertEqual(stats['breaches'],1);self.assertEqual(stats['p95_ms'],180)

    def test_long_gesture_breach_never_hidden_by_subtracting_hold_duration(self):
        f={'bundle_request_start_perf_ns':0,'host_receive_perf_ns':10_000_000}
        row=measured(f,{'operation':'DRAG','duration_ms':400},{'executed':True,'host_start_ns':40_000_000,'host_end_ns':455_000_000},
            bundle_ready_ns=25_000_000,decision_start_ns=30_000_000,dispatch_end_ns=456_000_000)
        self.assertEqual(row['request_to_ack_ms'],455);self.assertFalse(row['under_150ms_to_ack'])
        self.assertTrue(row['irreducible_configured_gesture_exceeds_target'])
        self.assertEqual(row['request_to_ack_minus_configured_gesture_ms'],55)
        self.assertIsNone(row['game_effect_completion_ms']);self.assertFalse(row['all_instances_target_verified'])

    def test_noop_or_unknown_ack_is_not_a_fast_success(self):
        f={'bundle_request_start_perf_ns':0,'host_receive_perf_ns':10_000_000}
        for dispatch in ({'executed':False},{'executed':True},{'executed':True,'host_start_ns':10_000_000,'host_end_ns':9_000_000}):
            row=measured(f,{'operation':'NOOP'},dispatch,bundle_ready_ns=20_000_000,decision_start_ns=25_000_000,dispatch_end_ns=26_000_000)
            self.assertIsNone(row['under_150ms_to_ack']);self.assertIsNone(row['request_to_ack_ms'])

    def test_window_keeps_tail_breaches_and_different_operations(self):
        window=LatencyWindow(maximum=4)
        for value in (90,100,110,200):window.observe({'operation':'JOYSTICK','request_to_ack_ms':value})
        report=window.report();self.assertEqual(report['by_operation']['JOYSTICK']['p95_ms'],200)
        self.assertEqual(report['by_operation']['JOYSTICK']['breaches'],1);self.assertFalse(report['hard_realtime_guarantee'])
        window.observe({'operation':'DRAG','request_to_ack_ms':450,'irreducible_configured_gesture_exceeds_target':True})
        self.assertEqual(window.report()['by_operation']['DRAG']['gesture_minimum_exceeds_target'],1)

    def test_five_heroes_bit_exact_features_masks_and_context_without_mutating_record(self):
        f=frame();f['entities']=[entity(n,1 if n<6 else 2,n*1700,n*700,h) for n,h in enumerate((166,107,106,133,175,166,107,106,133,108),1)]
        tower=entity(90,2,3000,3000);tower.update(kind='organs',actor_type_raw=2,hp=None)
        dead=deepcopy(tower);dead['position_raw']=[8000,0,9000];dead['hp']=0
        f['entities']+=[tower,deepcopy(tower),dead];plain=deepcopy(f);cached=NativeFrame(deepcopy(f))
        for own in cached['entities'][:5]:
            old=next(a for a in plain['entities'] if a['game_object_id']==own['game_object_id'])
            np.testing.assert_array_equal(rich_features(plain,old),rich_features(cached,own))
            self.assertEqual(player_context(plain,old),player_context(cached,own))
        self.assertIs(sorted_heroes(cached),sorted_heroes(cached));self.assertIs(enemy_buildings(cached,1),enemy_buildings(cached,1))
        self.assertEqual(len(enemy_buildings(cached,1)),1)
        self.assertEqual(json.dumps(cached,sort_keys=True),json.dumps(f,sort_keys=True))
        fresh=deepcopy(cached);self.assertIsNone(fresh._sorted_heroes);self.assertEqual(fresh._enemy_buildings,{})

    def test_evidence_preserves_all_wire_bytes_even_when_decision_raises(self):
        observations=io.StringIO();wires=[io.BytesIO() for _ in range(4)];raws=(b'\x00hks',b'hke',b'hkv',b'\xffhkm');f=frame()
        with self.assertRaisesRegex(RuntimeError,'decision failed'):
            with FrameEvidence(observations,wires,f,raws):raise RuntimeError('decision failed')
        self.assertEqual(json.loads(observations.getvalue()),f);self.assertEqual([s.getvalue() for s in wires],list(raws))


if __name__=='__main__':unittest.main()
