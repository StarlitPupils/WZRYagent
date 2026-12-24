import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hok_ai.paired_operation_capture import PairedStates
from hok_ai.paired_state_index import project_alignment_frame
from hok_ai.shared_command_motion import CommandMotionIndex
from hok_ai.snapshot_phase import snapshot_phase_evidence
from test_shared_command_motion import fixture


def phase_fixture(numbers=(10, 11, 12)):
    recorded, commands = fixture(numbers)
    for i, state in enumerate(recorded):
        frame = state['frame']
        frame.update(clock_domain='android_CLOCK_MONOTONIC', sequence=i * 5 + 2,
                     collector_start_guest_ns=95 + i * 100, collector_end_guest_ns=105 + i * 100)
        frame['match_clock']['clock_domain'] = 'FrameSynchr.LogicFrameTick'
        frame['player_binding_observation']['before']['sequence'] = i * 5 + 1
        frame['player_binding_observation']['after']['sequence'] = i * 5 + 5
    return recorded, commands


class SnapshotPhaseTests(unittest.TestCase):
    def test_unchanged_guest_clock_brackets_complete_hks_read_without_atomicity_claim(self):
        recorded, _ = phase_fixture()
        result = snapshot_phase_evidence(recorded[1]['frame'])
        self.assertTrue(result['clock_bracket_eligible_for_position_pairing'])
        self.assertEqual(result['hks_guest_read_interval_ns'], [195, 205])
        self.assertEqual(result['guest_bracket_interval_ns'], [180, 220])
        for field in ('atomic_snapshot_verified', 'world_position_verified', 'execution_verified', 'training_enabled'):
            self.assertFalse(result[field])

    def test_forward_crossing_and_clock_rewind_are_unknown_not_position_labels(self):
        for number in (10, 12):
            frame = phase_fixture()[0][1]['frame']
            frame['player_binding_observation']['after'].update(game_frame_interval=[number] * 2, game_tick_interval_ms=[number * 66] * 2)
            result = snapshot_phase_evidence(frame)
            self.assertEqual(result['status'], 'clock_crossing_or_disagreement_observed')
            self.assertFalse(result['clock_bracket_eligible_for_position_pairing'])

    def test_partial_before_after_packet_does_not_count_as_stable_bracket(self):
        for key in ('before', 'after'):
            for field, value in (('status', 2), ('flags', 3), ('protocol', 'other')):
                frame = phase_fixture()[0][1]['frame']
                frame['player_binding_observation'][key][field] = value
                self.assertEqual(snapshot_phase_evidence(frame)['reason'], 'binding_packet_clock_not_stable')

    def test_source_and_session_mismatches_reject(self):
        for field in ('session_id', 'clock_source_identity'):
            frame = phase_fixture()[0][1]['frame']
            frame['player_binding_observation']['before'][field] += 1
            self.assertEqual(snapshot_phase_evidence(frame)['reason'], 'collector_or_clock_source_mismatch')

    def test_clock_domains_and_sequence_order_are_explicit(self):
        frame = phase_fixture()[0][1]['frame']; frame['clock_domain'] = 'host_monotonic_ns'
        self.assertEqual(snapshot_phase_evidence(frame)['reason'], 'guest_clock_domains_unverified')
        frame = phase_fixture()[0][1]['frame']; frame['sequence'] = 100
        self.assertEqual(snapshot_phase_evidence(frame)['reason'], 'bracketing_sequence_order_unverified')

    def test_guest_interval_must_cover_position_read_start_and_end_not_just_clock_sample(self):
        for field, value in [('collector_start_guest_ns', 185), ('collector_end_guest_ns', 215),
                             ('collector_start_guest_ns', None), ('collector_end_guest_ns', True)]:
            frame = phase_fixture()[0][1]['frame']; frame[field] = value
            self.assertEqual(snapshot_phase_evidence(frame)['reason'], 'guest_read_interval_not_inside_clock_bracket')

    def test_clock_sample_outside_hks_read_is_rejected(self):
        frame = phase_fixture()[0][1]['frame']; frame['match_clock']['observed_guest_ns'] = 210
        self.assertEqual(snapshot_phase_evidence(frame)['reason'], 'guest_read_interval_not_inside_clock_bracket')

    def test_native_channel_tick_mismatch_is_not_repaired_by_250ms_tolerance(self):
        for name in ('native_core_observation', 'native_vision_observation', 'native_mechanics_observation'):
            frame = phase_fixture()[0][1]['frame']; frame[name]['core_logic_tick_ms'] += 66
            self.assertEqual(snapshot_phase_evidence(frame)['reason'], 'native_channel_tick_or_session_mismatch')

    def test_pause_missing_packet_and_malformed_interval_do_not_enable_pairing(self):
        frame = phase_fixture()[0][1]['frame']; frame['match_clock']['paused'] = True
        self.assertEqual(snapshot_phase_evidence(frame)['reason'], 'playback_not_confirmed_advancing')
        frame = phase_fixture()[0][1]['frame']; del frame['player_binding_observation']['after']
        self.assertEqual(snapshot_phase_evidence(frame)['reason'], 'bracketing_clock_evidence_unavailable')
        frame = phase_fixture()[0][1]['frame']; frame['player_binding_observation']['after']['game_frame_interval'] = [True, 11]
        self.assertEqual(snapshot_phase_evidence(frame)['reason'], 'bracketing_clock_interval_unavailable')

    def test_compact_projection_preserves_read_intervals_domain_and_phase(self):
        frame = phase_fixture()[0][1]['frame']; frame['snapshot_phase_observation'] = snapshot_phase_evidence(frame)
        compact = project_alignment_frame(frame)
        self.assertEqual(snapshot_phase_evidence(compact), frame['snapshot_phase_observation'])
        compact['snapshot_phase_observation']['status'] = 'different'
        self.assertEqual(frame['snapshot_phase_observation']['status'], 'same_clock_frame_bracket_observed')

    def test_capture_uses_existing_single_socket_order_and_records_phase(self):
        frame = phase_fixture()[0][1]['frame']; pair = frame.pop('player_binding_observation')
        order = []; observations = iter([pair['before'], pair['after']])
        def binding(client):
            order.append('binding'); return next(observations), b'raw-binding'
        def bundle(*args, **kwargs):
            order.append('bundle'); return frame, (b'a', b'b', b'c', b'd')
        recorder = object.__new__(PairedStates); recorder.player_bindings = True
        recorder.client = SimpleNamespace(pull_with_core=bundle)
        with patch('hok_ai.player_binding_stream.pull_on_client', side_effect=binding):
            result, raws, bindings = recorder.pull_state()
        self.assertEqual(order, ['binding', 'bundle', 'binding'])
        self.assertEqual(bindings, (b'raw-binding', b'raw-binding'))
        self.assertTrue(result['snapshot_phase_observation']['clock_bracket_eligible_for_position_pairing'])


class PhaseGuardedMotionTests(unittest.TestCase):
    def test_guard_accepts_stable_read_intervals(self):
        recorded, commands = phase_fixture()
        result = CommandMotionIndex(recorded, commands, require_snapshot_phase=True).observe(0)
        self.assertEqual(result['status'], 'motion_pair_observed_execution_unverified')
        self.assertTrue(result['snapshot_phase_guard_required'])

    def test_crossed_duplicate_is_removed_but_remaining_same_frame_conflict_still_rejects(self):
        recorded, commands = phase_fixture((10, 11, 11, 12))
        self.assertEqual(CommandMotionIndex(recorded, commands, require_snapshot_phase=True).observe(0)['reason'],
                         'same_frame_position_conflict')
        recorded[2]['frame']['player_binding_observation']['after'].update(game_frame_interval=[12, 12], game_tick_interval_ms=[792, 792])
        result = CommandMotionIndex(recorded, commands, require_snapshot_phase=True).observe(0)
        self.assertEqual(result['status'], 'motion_pair_observed_execution_unverified')
        self.assertEqual(result['state_indices'], [[1], [3]])
        self.assertEqual(result['phase_screened_endpoint_state_indices'], [[1, 2], [3]])

    def test_missing_legacy_timestamps_are_unknown_when_guard_is_required(self):
        recorded, commands = fixture()
        result = CommandMotionIndex(recorded, commands, require_snapshot_phase=True).observe(0)
        self.assertEqual(result['reason'], 'endpoint_snapshot_phase_not_eligible')
        self.assertFalse(result['training_enabled'])

    def test_forged_positive_annotation_does_not_override_actual_crossing(self):
        recorded, commands = phase_fixture()
        frame = recorded[2]['frame']; frame['snapshot_phase_observation'] = snapshot_phase_evidence(frame)
        frame['player_binding_observation']['after'].update(game_frame_interval=[13, 13], game_tick_interval_ms=[858, 858])
        result = CommandMotionIndex(recorded, commands, require_snapshot_phase=True).observe(0)
        self.assertEqual(result['reason'], 'endpoint_snapshot_phase_not_eligible')


if __name__ == '__main__':
    unittest.main()
