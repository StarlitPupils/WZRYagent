import copy
import struct
import unittest
from hok_ai.shared_command_journal import SharedCommandJournal, command_token


def window(numbers, *, now=50):
    rows, decoded = [], []
    for number in numbers:
        raw = bytearray(128)
        struct.pack_into('<Q', raw, 0, 0x20000)
        struct.pack_into('<i', raw, 8, number + 1)
        struct.pack_into('<III', raw, 0x1c, 1807, 100 + number, 0)
        rows.append({'status': 'raw_observed', 'declared_bytes_stable': True,
                     'class_name': 'MoveDirectionCommand', 'address': hex(0x30000 + number * 256), 'raw_hex': raw.hex()})
        decoded.append({'read_stability_verified': True, 'frame_number_raw': 100 + number,
                        'actor_identity': [1, 3, 548, 2], 'kind': 'move_direction'})
    snapshot = {'status': 'captured_raw_nonatomic', 'process_generation_verified_after': True,
                'player_binding_identity_stable': True, 'commands': rows, 'game_frame_before': now}
    return snapshot, decoded


class JournalTests(unittest.TestCase):
    def update(self, journal, numbers, *, now=50, session='A'):
        return journal.update(*window(numbers, now=now), session_key=session)

    def test_history_baseline_not_incremental_commands(self):
        row = self.update(SharedCommandJournal(), [1, 2, 3])
        self.assertEqual(row['status'], 'baseline')
        self.assertEqual(row['events'], [])
        self.assertEqual(row['baseline_observations'], 3)

    def test_ordered_overlap_emits_new_entries_once_including_same_frame(self):
        journal = SharedCommandJournal()
        self.update(journal, [1, 2, 3, 4])
        row = self.update(journal, [2, 3, 4, 5, 6])
        self.assertEqual([r['frame_number_raw'] for r in row['events']], [105, 106])
        self.assertTrue(row['retained_window_overlap_verified'])
        self.assertEqual(self.update(journal, [2, 3, 4, 5, 6])['events'], [])
        self.assertEqual(len(journal.previous), 5)

    def test_identical_fields_do_not_erase_distinct_pool_entries(self):
        snapshot, decoded = window([1, 2, 3, 4])
        for i in (2, 3):
            raw = bytearray.fromhex(snapshot['commands'][i]['raw_hex'])
            struct.pack_into('<I', raw, 0x20, 102)
            snapshot['commands'][i]['raw_hex'] = raw.hex(); decoded[i]['frame_number_raw'] = 102
        journal = SharedCommandJournal()
        initial = dict(snapshot, commands=snapshot['commands'][:3])
        journal.update(initial, decoded[:3], session_key='A')
        row = journal.update(snapshot, decoded, session_key='A')
        self.assertEqual(len(row['events']), 1)

    def test_missing_boundary_is_gap_and_rebase_never_synthetic_new_actions(self):
        journal = SharedCommandJournal()
        self.update(journal, [1, 2, 3])
        row = self.update(journal, [10, 11, 12])
        self.assertEqual(row['reason'], 'retained_boundary_missing_gap_or_revision')
        self.assertEqual(row['events'], [])
        self.assertTrue(row['rebased_without_emitting_history'])
        row = self.update(journal, [10, 11, 12, 13])
        self.assertTrue(row['previous_read_interrupted'])
        self.assertEqual(len(row['events']), 1)

    def test_boundary_without_matching_preceding_order_is_unknown(self):
        journal = SharedCommandJournal()
        self.update(journal, [1, 2, 3])
        row = self.update(journal, [0, 1, 3, 4])
        self.assertEqual(row['reason'], 'ordered_overlap_anchor_mismatch')
        self.assertEqual(row['events'], [])

    def test_read_failure_does_not_replace_prior_anchor(self):
        journal = SharedCommandJournal()
        self.update(journal, [1, 2, 3])
        journal.update({'status': 'interrupted'}, [], session_key='A')
        row = self.update(journal, [1, 2, 3, 4])
        self.assertEqual(len(row['events']), 1)
        self.assertTrue(row['previous_read_interrupted'])

    def test_rewind_and_process_or_roster_change_rebase(self):
        for new_session, now in [('B', 60), ('A', 40)]:
            journal = SharedCommandJournal()
            self.update(journal, [1, 2, 3], now=50)
            row = self.update(journal, [1, 2, 3, 4], now=now, session=new_session)
            self.assertEqual(row['events'], [])
            self.assertTrue(row['rebased_without_emitting_history'])

    def test_unstable_and_recycled_source_does_not_emit(self):
        journal = SharedCommandJournal()
        self.update(journal, [1, 2, 3])
        snapshot, decoded = window([1, 2, 3, 4])
        snapshot['commands'][1]['declared_bytes_stable'] = False
        self.assertEqual(journal.update(snapshot, decoded, session_key='A')['events'], [])

    def test_neighbouring_object_bytes_not_part_of_token(self):
        snapshot, _ = window([1]); row = snapshot['commands'][0]
        altered = copy.deepcopy(row); raw = bytearray.fromhex(row['raw_hex']); raw[100] = 99
        altered['raw_hex'] = raw.hex()
        self.assertEqual(command_token(row), command_token(altered))
        raw[8] += 1; altered['raw_hex'] = raw.hex()
        self.assertNotEqual(command_token(row), command_token(altered))

    def test_duplicate_entries_or_nonmonotonic_frame_order_are_unknown(self):
        journal = SharedCommandJournal()
        for numbers in ([1, 1, 2], [2, 1, 3]):
            self.assertEqual(self.update(journal, numbers)['status'], 'unknown')

    def test_empty_window_never_means_no_operation(self):
        row = self.update(SharedCommandJournal(), [])
        self.assertEqual(row['reason'], 'empty_queue_is_not_no_operation')
        for key in ('coverage_complete', 'training_enabled', 'execution_verified', 'absence_is_noop'):
            self.assertFalse(row[key])

    def test_bad_decoded_frame_or_excessive_records_rejected(self):
        snapshot, decoded = window([1, 2, 3]); decoded[0]['frame_number_raw'] += 1
        self.assertEqual(SharedCommandJournal().update(snapshot, decoded, session_key='A')['status'], 'unknown')
        self.assertEqual(self.update(SharedCommandJournal(max_records=3), [1, 2, 3, 4])['status'], 'unknown')
