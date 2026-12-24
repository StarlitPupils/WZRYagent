import copy
import math
import unittest

from hok_ai.shared_command_motion import CommandMotionIndex, angle_error, fit_direction_hypotheses
from test_controlled_actor_evidence import observation, sender_command
from test_shared_command_alignment import states


def fixture(numbers=(10, 11, 12)):
    recorded = states(numbers)
    for i, state in enumerate(recorded):
        frame = state['frame']; number = numbers[i]
        frame['match_clock']['paused'] = False
        frame['match_clock']['observed_guest_ns'] = 100 + i * 100
        frame['player_binding_observation'] = {
            'before': observation(number, 1 + i * 2, 80 + i * 100, 90 + i * 100),
            'after': observation(number, 2 + i * 2, 110 + i * 100, 120 + i * 100)}
        frame['entities'][0]['position_raw'] = [i * 100, 0, -i * 100]
    cmd = sender_command()
    cmd.update(kind='move_direction', decode_status='decoded_declared_fields',
               class_name='PlayerSCMoveDirCommand', fields={'degree_raw': 45}, source_command_index=7)
    return recorded, [cmd]


def diagnostic_row(frame, hero=166, *, name='PlayerSCMoveDirCommand', offset=0):
    raw = (frame * 43 % 360) - 180
    return {'status': 'motion_pair_observed_execution_unverified', 'match_id': 'one-recording',
            'game_frame_interval': [frame, frame + 1], 'class_name': name,
            'direction_raw': raw, 'observed_xz_angle_degrees': -raw + offset,
            'actor_identity': [hero, 3, hero, 1], 'unresolved_flags_raw': 0,
            'isolated_in_retained_request_log': True}


class CommandMotionTests(unittest.TestCase):
    def test_exact_endpoints_and_binding_generation_without_execution_claim(self):
        recorded, commands = fixture()
        row = CommandMotionIndex(recorded, commands).observe(0)
        self.assertEqual(row['status'], 'motion_pair_observed_execution_unverified')
        self.assertEqual(row['game_frame_interval'], [11, 12])
        self.assertEqual(row['displacement_xz_raw'], [100, -100])
        self.assertAlmostEqual(row['observed_xz_angle_degrees'], -45)
        for key in ('training_enabled', 'execution_verified', 'absence_is_noop',
                    'world_direction_calibration_verified', 'causal_attribution_verified',
                    'retained_request_log_is_complete'):
            self.assertFalse(row[key])

    def test_stationary_actor_is_not_stop_or_noop_label(self):
        recorded, commands = fixture()
        recorded[2]['frame']['entities'][0]['position_raw'] = recorded[1]['frame']['entities'][0]['position_raw']
        row = CommandMotionIndex(recorded, commands).observe(0)
        self.assertEqual(row['status'], 'stationary_or_below_diagnostic_threshold')
        self.assertNotIn('observed_xz_angle_degrees', row)
        self.assertFalse(row['absence_is_noop'])

    def test_large_step_retained_as_outlier_not_angle_label(self):
        recorded, commands = fixture()
        recorded[2]['frame']['entities'][0]['position_raw'] = [200000, 0, 0]
        row = CommandMotionIndex(recorded, commands).observe(0)
        self.assertEqual(row['status'], 'displacement_outlier')
        self.assertNotIn('observed_xz_angle_degrees', row)

    def test_missing_position_invalid_numbers_and_reused_identity_are_unknown(self):
        for field, value in [('position_raw', None), ('position_raw', [True, 0, 0]),
                             ('position_raw', [math.nan, 0, 0]), ('managed_core_sequence', 90)]:
            recorded, commands = fixture()
            recorded[2]['frame']['entities'][0][field] = value
            self.assertEqual(CommandMotionIndex(recorded, commands).observe(0)['reason'],
                             'endpoint_position_or_identity_unavailable')

    def test_captain_pool_reuse_and_missing_endpoint_binding_reject(self):
        for variant in ('generation', 'unavailable'):
            recorded, commands = fixture()
            for packet in recorded[2]['frame']['player_binding_observation'].values():
                if variant == 'generation':
                    packet['players'][0]['captain_pool_generation'] += 1
                else:
                    packet['players'][0]['row_status'] = 1
            result = CommandMotionIndex(recorded, commands).observe(0)
            self.assertEqual(result['reason'], 'endpoint_captain_generation_changed' if variant == 'generation'
                             else 'endpoint_controlled_actor_unavailable_or_changed')

    def test_conflicting_positions_within_same_frame_are_unknown(self):
        recorded, commands = fixture((10, 11, 11, 12))
        self.assertEqual(CommandMotionIndex(recorded, commands).observe(0)['reason'], 'same_frame_position_conflict')

    def test_no_interpolation_when_command_frame_state_is_missing(self):
        recorded, commands = fixture((10, 12, 13))
        # Retain positive same-frame binding at 11 but no position snapshot at 11.
        recorded[1]['frame']['player_binding_observation']['before']['game_frame_interval'] = [11, 11]
        recorded[1]['frame']['player_binding_observation']['before']['game_tick_interval_ms'] = [726, 726]
        self.assertEqual(CommandMotionIndex(recorded, commands).observe(0)['reason'], 'exact_command_frame_state_unavailable')

    def test_end_of_segment_and_failed_read_do_not_bridge(self):
        for unavailable in (True, False):
            recorded, commands = fixture()
            if unavailable:
                recorded[2]['state_available'] = False
            else:
                recorded.pop()
            self.assertEqual(CommandMotionIndex(recorded, commands).observe(0)['reason'], 'following_state_unavailable')

    def test_long_following_frame_gap_is_unknown(self):
        recorded, commands = fixture((10, 11, 16))
        self.assertEqual(CommandMotionIndex(recorded, commands).observe(0)['reason'], 'following_frame_gap_exceeds_bound')

    def test_competing_requests_and_unknown_kinds_are_exposed(self):
        recorded, commands = fixture()
        other = copy.deepcopy(commands[0]); other.update(kind='unknown', frame_number_raw=12)
        commands.append(other)
        row = CommandMotionIndex(recorded, commands).observe(0)
        self.assertEqual(row['other_observed_requests_in_inclusive_interval'], 1)
        self.assertEqual(row['other_observed_request_kinds'], {'unknown': 1})
        self.assertFalse(row['isolated_in_retained_request_log'])

    def test_conflicting_directions_in_one_frame_do_not_select_one(self):
        recorded, commands = fixture()
        other = copy.deepcopy(commands[0]); other['fields']['degree_raw'] = -90
        commands.append(other)
        self.assertEqual(CommandMotionIndex(recorded, commands).observe(0)['reason'],
                         'multiple_movement_directions_within_command_frame')

    def test_paused_or_unknown_playback_does_not_generate_motion_pair(self):
        for value in (True, None):
            recorded, commands = fixture()
            recorded[2]['frame']['match_clock']['paused'] = value
            self.assertEqual(CommandMotionIndex(recorded, commands).observe(0)['reason'],
                             'endpoint_playback_not_confirmed_advancing')

    def test_future_and_other_process_do_not_match(self):
        for variant in ('future', 'process'):
            recorded, commands = fixture()
            if variant == 'future':
                commands[0]['frame_number_raw'] = 100
            else:
                commands[0]['command_context']['start_stat'] = 'different'
            self.assertEqual(CommandMotionIndex(recorded, commands).observe(0)['reason'], 'state_alignment_unavailable')

    def test_angle_wrap(self):
        self.assertEqual(angle_error(179, -179), 2)
        self.assertEqual(angle_error(0, 180), 180)

    def test_displacement_cannot_verify_absolute_coordinate_offset(self):
        recorded, commands = fixture()
        original = CommandMotionIndex(recorded, commands).observe(0)
        for state in recorded:
            p = state['frame']['entities'][0]['position_raw']
            state['frame']['entities'][0]['position_raw'] = [p[0] + 30000, p[1], p[2] - 40000]
        translated = CommandMotionIndex(recorded, commands).observe(0)
        self.assertEqual(original['observed_xz_angle_degrees'], translated['observed_xz_angle_degrees'])
        self.assertFalse(translated['world_direction_calibration_verified'])


class DirectionHypothesisTests(unittest.TestCase):
    def test_all_heroes_share_game_frame_partition_and_endpoints_are_purged(self):
        rows = [diagnostic_row(frame, hero) for frame in range(100) for hero in (166, 123)]
        result = fit_direction_hypotheses(rows)
        self.assertEqual(result['partition_counts'], {'train': 132, 'holdout': 60, 'purged': 8})
        model = result['models_by_command_class']['PlayerSCMoveDirCommand']
        self.assertEqual((model['selected']['sign'], model['selected']['scale']), (-1, 1))
        self.assertAlmostEqual(model['selected']['holdout']['mean_angle_error_degrees'], 0)
        self.assertEqual(set(model['holdout_by_hero']), {'123', '166'})
        self.assertFalse(result['training_enabled'])

    def test_holdout_does_not_fit_offset_or_choose_sign(self):
        rows = [diagnostic_row(frame) for frame in range(100)]
        original = fit_direction_hypotheses(rows)['models_by_command_class']['PlayerSCMoveDirCommand']['selected']
        for row in rows[70:]:
            row['observed_xz_angle_degrees'] += 90
        changed = fit_direction_hypotheses(rows)['models_by_command_class']['PlayerSCMoveDirCommand']['selected']
        self.assertEqual(original['train'], changed['train'])
        self.assertEqual(original['offset_degrees_fit_on_train_only'], changed['offset_degrees_fit_on_train_only'])
        self.assertEqual((changed['sign'], changed['scale']), (-1, 1))
        self.assertAlmostEqual(changed['holdout']['mean_angle_error_degrees'], 90)

    def test_command_classes_have_separate_scales(self):
        rows = [diagnostic_row(frame) for frame in range(100)]
        second = copy.deepcopy(rows)
        for row in second:
            row['class_name'] = 'MoveDirectionCommand'; row['direction_raw'] *= 100
        models = fit_direction_hypotheses(rows + second)['models_by_command_class']
        self.assertEqual(models['MoveDirectionCommand']['selected']['scale'], .01)
        self.assertEqual(models['PlayerSCMoveDirCommand']['selected']['scale'], 1)

    def test_insufficient_data_and_unknowns_do_not_fit_or_generate_labels(self):
        rows = [diagnostic_row(1)]
        unknown = diagnostic_row(2); unknown['status'] = 'unknown'; rows.append(unknown)
        result = fit_direction_hypotheses(rows)
        self.assertEqual(sum(result['partition_counts'].values()), 1)
        model = result['models_by_command_class']['PlayerSCMoveDirCommand']
        self.assertEqual(model['status'], 'insufficient_temporal_partitions')
        self.assertNotIn('selected', model)


if __name__ == '__main__':
    unittest.main()
