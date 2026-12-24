import copy
import unittest

from hok_ai.operation_alignment import StateEnvelopeBuilder
from hok_ai.shared_command_alignment import SharedCommandStateIndex
from test_operation_alignment import CONTEXT, frame


def states(numbers=(10, 12), *, builder=None, offset=0):
    builder = builder or StateEnvelopeBuilder(CONTEXT, mode='spectator')
    result = []
    for index, number in enumerate(numbers):
        f = frame(number * 66)
        f['match_clock']['frame_number'] = number
        result.append(builder.wrap(f, offset + index * 10, offset + index * 10 + 5,
                                   source_ref={'state_index': index}))
    return result


def command(number=11):
    return {'source': 'shared_scheduled_frame_command', 'read_stability_verified': True,
            'code_fingerprints_verified': True, 'command_context': copy.deepcopy(CONTEXT),
            'observed_clock_scope': [8, 19], 'actor_identity': [1, 3, 166, 1],
            'frame_number_raw': number, 'fields': {'target_object_id': 2}}


class SharedAlignmentTests(unittest.TestCase):
    def test_remote_actor_and_target_join_without_claiming_execution(self):
        row = SharedCommandStateIndex(states()).align(command())
        self.assertTrue(row['per_command_state_frame_aligned'])
        self.assertEqual(row['target_identity'], [2, 3, 123, 2])
        self.assertEqual(row['game_tick_interval_ms'], [660, 792])
        for field in ('execution_verified', 'training_enabled', 'absence_is_noop', 'world_coordinates_calibrated'):
            self.assertFalse(row[field])

    def test_future_prefetch_waits_for_actual_states(self):
        index = SharedCommandStateIndex(states())
        row = index.align(command(500))
        self.assertEqual((row['status'], row['reason']), ('pending', 'future_frame_waiting_for_states'))
        self.assertFalse(row['per_command_state_frame_aligned'])

    def test_exact_frame_still_requires_preceding_state(self):
        index = SharedCommandStateIndex(states())
        self.assertEqual(index.align(command(10))['reason'], 'preceding_state_missing')
        self.assertTrue(index.align(command(12))['per_command_state_frame_aligned'])

    def test_past_missing_states_are_not_synthetic_noops(self):
        row = SharedCommandStateIndex(states()).align(command(5))
        self.assertEqual(row['reason'], 'state_interval_missing')
        self.assertFalse(row['absence_is_noop'])

    def test_no_cross_process_or_clock_join(self):
        index = SharedCommandStateIndex(states())
        for field, value in [('serial', 'other'), ('pid', 43), ('start_stat', '78')]:
            cmd = command(); cmd['command_context'][field] = value
            self.assertEqual(index.align(cmd)['reason'], 'no_states_for_exact_process_and_clock')
        cmd = command(); cmd['observed_clock_scope'][1] += 1
        self.assertEqual(index.align(cmd)['reason'], 'no_states_for_exact_process_and_clock')

    def test_unverified_command_evidence_rejected(self):
        index = SharedCommandStateIndex(states())
        for key in ('read_stability_verified', 'code_fingerprints_verified'):
            cmd = command(); cmd[key] = False
            self.assertFalse(index.align(cmd)['per_command_state_frame_aligned'])
        cmd = command(); cmd.pop('command_context')
        self.assertEqual(index.align(cmd)['reason'], 'command_process_generation_unverified')

    def test_large_frame_or_tick_gap_rejected(self):
        self.assertEqual(SharedCommandStateIndex(states((10, 20))).align(command(11))['reason'], 'state_bracket_gap_exceeds_bound')
        observed = states(); observed[1]['frame']['match_clock']['logic_tick_ms'] = 1000
        for name in ('native_core_observation', 'native_vision_observation', 'native_mechanics_observation'):
            observed[1]['frame'][name]['core_logic_tick_ms'] = 1000
        self.assertEqual(SharedCommandStateIndex(observed).align(command())['reason'], 'state_bracket_gap_exceeds_bound')

    def test_actor_generation_changed_or_duplicate_rejected(self):
        for duplicate in (False, True):
            observed = states()
            entities = observed[1]['frame']['entities']
            if duplicate:
                entities.append(copy.deepcopy(entities[0]))
            else:
                entities[0]['managed_core_sequence'] += 1
            self.assertEqual(SharedCommandStateIndex(observed).align(command())['reason'], 'actor_identity_missing_changed_or_ambiguous')

    def test_target_reuse_is_unknown_not_guess(self):
        observed = states()
        observed[1]['frame']['entities'][1]['managed_core_sequence'] += 1
        row = SharedCommandStateIndex(observed).align(command())
        self.assertTrue(row['per_command_state_frame_aligned'])
        self.assertEqual(row['target_status'], 'unknown')

    def test_target_sentinels_are_unknown(self):
        for target in (None, 0, 65535, 4294967295):
            cmd = command(); cmd['fields']['target_object_id'] = target
            self.assertEqual(SharedCommandStateIndex(states()).align(cmd)['target_status'], 'unknown')

    def test_scene_end_breaks_join_even_with_same_match_id(self):
        observed = states((10, 11, 12))
        observed[1]['state_available'] = False
        row = SharedCommandStateIndex(observed).align(command())
        self.assertFalse(row['per_command_state_frame_aligned'])

    def test_incoherent_native_channels_break_join(self):
        observed = states()
        observed[1]['frame']['native_core_observation']['core_logic_tick_ms'] += 1000
        self.assertFalse(SharedCommandStateIndex(observed).align(command())['per_command_state_frame_aligned'])

    def test_rewind_reusing_same_frame_is_ambiguous(self):
        observed = states((10, 12, 10, 12))
        row = SharedCommandStateIndex(observed).align(command())
        self.assertEqual(row['reason'], 'ambiguous_match_segment_after_rewind_or_reset')

    def test_recording_epoch_change_breaks_join(self):
        observed = states(); observed[1]['match_scope'][2] = 2
        row = SharedCommandStateIndex(observed).align(command())
        self.assertFalse(row['per_command_state_frame_aligned'])

    def test_out_of_order_states_rejected(self):
        observed = states(); observed.reverse()
        with self.assertRaises(ValueError):
            SharedCommandStateIndex(observed)

    def test_empty_archive_does_not_align(self):
        self.assertEqual(SharedCommandStateIndex([]).align(command())['reason'], 'no_states_for_exact_process_and_clock')


if __name__ == '__main__':
    unittest.main()
