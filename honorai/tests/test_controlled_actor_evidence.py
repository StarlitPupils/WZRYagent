import copy
import unittest
from hok_ai.controlled_actor_evidence import paired_binding_observations, observed_captain
from hok_ai.player_binding_stream import decode_frame
from hok_ai.shared_command_alignment import SharedCommandStateIndex
from hok_ai.shared_frame_commands import stable_sender_binding
from test_player_binding_stream import packet
from test_shared_command_alignment import states, command
from test_operation_alignment import actor
from test_partial_owner_bindings import bindings


def observation(number, seq, start, end, identity=None):
    value = decode_frame(packet(seq=seq))
    value.update(game_frame_interval=[number, number], game_tick_interval_ms=[number*66, number*66],
                 observed_guest_start_ns=start, observed_guest_end_ns=end)
    if identity is not None:
        value['players'][0]['actor_identity'] = identity
    return value


def observed_states():
    recorded = states((10, 12))
    for index, state in enumerate(recorded):
        current = state['frame']; current['match_clock']['observed_guest_ns'] = 100 + index * 100
        current['player_binding_observation'] = {
            'before': observation(10 if index == 0 else 11, 1 + index*2, 80 + index*100, 90 + index*100),
            'after': observation(10 if index == 0 else 12, 2 + index*2, 110 + index*100, 120 + index*100)}
    return recorded


def sender_command():
    result = command(); result.update(sender_player_id=698, sender_compressed_key=8)
    return result


class ControlledActorTests(unittest.TestCase):
    def test_known_sender_survives_captain_change_without_guessing_actor(self):
        before, after = bindings()
        result = stable_sender_binding({'compressed_player_key': 8, 'base_player_id_raw': 0}, before, after)
        self.assertEqual(result, {'player_id': 698, 'compressed_key': 8})
        self.assertIsNone(stable_sender_binding({'compressed_player_key': 30}, before, after))

    def test_same_frame_binding_and_state_match_does_not_claim_execution_order(self):
        row = SharedCommandStateIndex(observed_states()).align(sender_command())
        self.assertTrue(row['controlled_actor_observed_in_command_frame'])
        self.assertTrue(row['per_command_state_frame_aligned'])
        self.assertFalse(row['controlled_actor_at_command_frame_verified'])
        self.assertFalse(row['execution_verified'])
        self.assertFalse(row['training_enabled'])

    def test_unknown_roster_actor_can_use_actual_same_frame_observation(self):
        request = sender_command(); request['actor_identity'] = None
        row = SharedCommandStateIndex(observed_states()).align(request)
        self.assertTrue(row['per_command_state_frame_aligned'])
        self.assertEqual(row['actor_identity'], [1, 3, 166, 1])

    def test_controlled_object_can_differ_from_still_present_roster_hero(self):
        recorded = observed_states()
        for state in recorded:
            state['frame']['entities'].append(actor(9, hero=225, camp=1))
        recorded[1]['frame']['player_binding_observation']['before']['players'][0]['actor_identity'] = [9, 3, 225, 1]
        row = SharedCommandStateIndex(recorded).align(sender_command())
        self.assertEqual(row['actor_identity'], [9, 3, 225, 1])
        self.assertEqual(row['captured_roster_actor_identity'], [1, 3, 166, 1])

    def test_conflicting_captains_in_one_frame_do_not_fall_back_to_roster(self):
        recorded = observed_states()
        recorded[0]['frame']['player_binding_observation']['after'] = observation(11, 2, 110, 120, [9, 3, 225, 1])
        row = SharedCommandStateIndex(recorded).align(sender_command())
        self.assertEqual(row['reason'], 'controlled_actor_changed_within_logic_frame')
        self.assertFalse(row['per_command_state_frame_aligned'])

    def test_missing_or_recycled_captain_does_not_fall_back(self):
        recorded = observed_states()
        recorded[1]['frame']['player_binding_observation']['before']['players'][0].update(row_status=2, actor_identity=None)
        row = SharedCommandStateIndex(recorded).align(sender_command())
        self.assertEqual(row['reason'], 'controlled_actor_read_unavailable_or_changed')

    def test_other_clock_collector_scene_or_guest_time_is_not_evidence(self):
        base = observed_states()[1]['frame']
        variants = []
        for key, value in (('session_id', 9), ('clock_source_identity', 20), ('status', 5), ('flags', 3)):
            current = copy.deepcopy(base); current['player_binding_observation']['before'][key] = value; variants.append(current)
        current = copy.deepcopy(base); current['match_clock']['observed_guest_ns'] = 500; variants.append(current)
        for current in variants:
            self.assertEqual(paired_binding_observations(current), [])

    def test_clock_rewind_or_overlong_binding_pair_is_rejected(self):
        current = observed_states()[1]['frame']
        current['player_binding_observation']['before']['game_frame_interval'] = [13, 13]
        self.assertEqual(paired_binding_observations(current), [])
        current = observed_states()[1]['frame']
        current['player_binding_observation']['after']['game_tick_interval_ms'] = [2000, 2000]
        self.assertEqual(paired_binding_observations(current), [])

    def test_no_same_frame_capture_does_not_create_actor_identity(self):
        recorded = states((10, 12)); request = sender_command(); request['actor_identity'] = None
        row = SharedCommandStateIndex(recorded).align(request)
        self.assertEqual(row['reason'], 'controlled_actor_identity_unknown_without_same_frame_evidence')

    def test_player_or_key_mismatch_not_nearest_or_other_captain(self):
        snapshots = [observation(11, 1, 80, 90)]
        self.assertEqual(observed_captain(snapshots, player_id=700, compressed_key=8)['status'], 'unknown')
        self.assertEqual(observed_captain(snapshots, player_id=698, compressed_key=9)['status'], 'unknown')
