import copy
import struct
import unittest
from hok_ai.shared_frame_commands import stable_player_bindings, decode_shared_command
from hok_ai.shared_command_journal import SharedCommandJournal, player_key_session
from test_shared_command_journal import window
from test_shared_frame_commands import fixture


def bindings():
    before = [{'compressed_key': 18, 'player_id': 1807, 'actor_identity': [1, 3, 548, 2], 'captain_pool_generation': 7},
              {'compressed_key': 8, 'player_id': 698, 'actor_identity': [51, 23, 125, 1], 'captain_pool_generation': 81}]
    after = copy.deepcopy(before)
    after[1].update(actor_identity=[7216, 7404, 225, 1], captain_pool_generation=89)
    return before, after


def partial_window(numbers):
    snapshot, decoded = window(numbers)
    before, after = bindings()
    snapshot.update(player_bindings_before=before, player_bindings_after=after, player_binding_identity_stable=False,
                    serial='A', pid=42, start_stat='77', clock_address='0x10000')
    return snapshot, decoded


class PartialOwnerTests(unittest.TestCase):
    def test_changed_player_does_not_reject_other_independent_bindings(self):
        before, after = bindings()
        stable, unknown = stable_player_bindings(before, after)
        self.assertEqual(stable, before[:1])
        self.assertEqual(unknown, [698])

    def test_pool_generation_change_alone_also_masks_owner(self):
        before, after = bindings(); after[1]['actor_identity'] = before[1]['actor_identity']
        self.assertEqual(stable_player_bindings(before, after)[1], [698])

    def test_key_reassignment_and_duplicate_players_cannot_map_by_position(self):
        before, after = bindings(); after[0]['compressed_key'] = 19
        self.assertEqual(stable_player_bindings(before, after)[0], [])
        after.append(copy.deepcopy(after[0]))
        with self.assertRaises(ValueError):
            stable_player_bindings(before, after)

    def test_session_cursor_stays_same_for_captain_changes_not_new_processes(self):
        a, _ = partial_window([1, 2, 3]); b = copy.deepcopy(a)
        b['player_bindings_before'] = b['player_bindings_after']
        self.assertEqual(player_key_session(a), player_key_session(b))
        b['start_stat'] = '78'
        self.assertNotEqual(player_key_session(a), player_key_session(b))

    def test_partial_policy_keeps_unknown_owner_as_unknown_and_stable_overlap(self):
        journal = SharedCommandJournal()
        a, decoded = partial_window([1, 2, 3])
        first = journal.update(a, decoded, session_key=player_key_session(a), allow_partial_bindings=True)
        self.assertEqual(first['status'], 'baseline')
        b, decoded = partial_window([1, 2, 3, 4]); decoded[-1]['actor_identity'] = None
        second = journal.update(b, decoded, session_key=player_key_session(b), allow_partial_bindings=True)
        self.assertEqual(len(second['events']), 1)
        self.assertIsNone(second['events'][0]['actor_identity'])
        self.assertEqual(second['unavailable_owner_player_ids'], [698])
        self.assertEqual(second['unavailable_owner_observations'], 1)
        self.assertFalse(second['training_enabled'])

    def test_legacy_strict_policy_still_rejects_unstable_global_map(self):
        snapshot, decoded = partial_window([1, 2, 3])
        self.assertEqual(SharedCommandJournal().update(snapshot, decoded, session_key='A')['status'], 'unknown')

    def test_session_observed_change_masks_apparently_stable_endpoint_owners(self):
        snapshot, decoded = partial_window([1, 2, 3])
        snapshot['player_bindings_after'] = copy.deepcopy(snapshot['player_bindings_before'])
        snapshot['player_binding_identity_stable'] = True
        decoded[0]['actor_identity'] = [51, 23, 125, 1]
        row = SharedCommandJournal().update(snapshot, decoded, session_key='A', allow_partial_bindings=True, masked_player_ids=[698])
        self.assertEqual(row['reason'], 'decoded_owner_not_in_stable_player_bindings')

    def test_changed_owner_cannot_be_smuggled_into_decoded_record(self):
        snapshot, decoded = partial_window([1, 2, 3]); decoded[0]['actor_identity'] = [51, 23, 125, 1]
        row = SharedCommandJournal().update(snapshot, decoded, session_key='A', allow_partial_bindings=True)
        self.assertEqual(row['reason'], 'decoded_owner_not_in_stable_player_bindings')

    def test_sc_raw_fields_survive_when_transformed_sender_is_unresolved(self):
        row, raw, classes, _ = fixture('PlayerSCMoveDirCommand', player=0)
        struct.pack_into('<H', raw, 0x2a, (8 << 11) | 90); row['raw_hex'] = raw.hex()
        stable, _ = stable_player_bindings(*bindings())
        decoded = decode_shared_command(row, classes, stable)
        self.assertIsNone(decoded['actor_identity'])
        self.assertEqual(decoded['fields']['degree_raw'], 90)
        self.assertEqual(decoded['compressed_player_key'], 8)
        self.assertEqual(decoded['reason'], 'sender_binding_missing_or_ambiguous')
