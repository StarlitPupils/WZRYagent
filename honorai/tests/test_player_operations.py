import copy
import json
import struct
import unittest

from hok_ai.player_operations import (decode_operation, capture_player_commands,
                                      OperationJournal, encode_operation_batch)


class PlayerOperationTests(unittest.TestCase):
    def test_movement_signed_direction_and_byte_sequence(self):
        raw = bytearray(0x10)
        struct.pack_into('<hB', raw, 0xc, -9000, 255)
        r = decode_operation('CSDT_CMD_MOVE', raw)
        self.assertEqual(r['fields'], {'degree_raw': -9000, 'move_sequence': 255})
        self.assertFalse(r['execution_verified'])

    def test_attack_preserves_raw_start_and_uint32_target(self):
        raw = bytearray(0x14); raw[0xc] = 2
        struct.pack_into('<I', raw, 0x10, 0xffffffff)
        self.assertEqual(decode_operation('CSDT_CMD_BASEATTACK', raw)['fields'],
                         {'start_raw': 2, 'target_object_id': 0xffffffff})

    def test_target_skill_padding_and_signedness(self):
        raw = bytearray([0x7f] * 0x1c); raw[0xc] = 3; raw[0x14] = 0
        struct.pack_into('<i', raw, 0x10, -1)
        struct.pack_into('<HI', raw, 0x16, 65535, 0xfeed1234)
        r = decode_operation('CSDT_CMD_USEOBJECTIVESKILL', raw)['fields']
        self.assertEqual((r['slot'], r['skill_sequence'], r['target_object_id_raw'], r['drag_flag_raw']),
                         (3, 65535, -1, 0xfeed1234))

    def test_position_requires_nested_object(self):
        raw = bytes(0x24)
        with self.assertRaises(ValueError):
            decode_operation('CSDT_CMD_USEPOSITIONSKILL', raw)
        nested = bytearray(0x14); struct.pack_into('<ii', nested, 0xc, -12000, 9000)
        self.assertEqual(decode_operation('CSDT_CMD_USEPOSITIONSKILL', raw, position=nested)['fields']['position_raw'], [-12000, 9000])

    def test_cancel_protocol_is_separate_from_local_input(self):
        raw = bytearray(0x18); struct.pack_into('<IiB', raw, 0xc, 8, -1, 2)
        r = decode_operation('FRAMEPKG_CMD_PLAYER_CANCEL_SKILL', raw)
        self.assertEqual(r['source'], 'frame_protocol_object')
        self.assertEqual(r['fields'], {'object_id': 8, 'parameter_raw': -1, 'slot': 2})
        self.assertFalse(r['manual_touch_verified'])
        self.assertIsNone(decode_operation('Unknown', b''))
        with self.assertRaises(ValueError): decode_operation('CSDT_CMD_MOVE', bytes(15))

    @staticmethod
    def snapshot(*sequences, success=True):
        return {'success': success, 'frame_window': '0x10000', 'commands': [
            {'status': 'typed', 'payload_class': 'CSDT_CMD_MOVE', 'outer_sequence': seq,
             'operation': {'kind': 'move_request', 'fields': {'degree_raw': seq}}} for seq in sequences]}

    def test_first_snapshot_is_historical_baseline_and_repeated_poll_deduplicates(self):
        j = OperationJournal()
        self.assertEqual(j.update(self.snapshot(10, 9), session_key='A')['events'], [])
        self.assertEqual(j.update(self.snapshot(10, 9), session_key='A')['events'], [])
        r = j.update(self.snapshot(12, 11, 10), session_key='A')
        self.assertEqual([e['outer_sequence'] for e in r['events']], [11, 12])
        self.assertTrue(r['coverage_complete'])
        self.assertFalse(r['all_player_actions_captured'])

    def test_uint32_wrap_and_gap_are_explicit(self):
        j = OperationJournal(); j.update(self.snapshot(0xffffffff), session_key='A')
        r = j.update(self.snapshot(1, 0, 0xffffffff), session_key='A')
        self.assertEqual([e['outer_sequence'] for e in r['events']], [0, 1])
        self.assertTrue(r['coverage_complete'])
        r = j.update(self.snapshot(4, 3), session_key='A')
        self.assertFalse(r['coverage_complete'])
        self.assertEqual(r['diagnostic'], 'previous_ring_boundary_absent_or_ambiguous')

    def test_failure_and_session_change_do_not_invent_actions(self):
        j = OperationJournal(); j.update(self.snapshot(1), session_key='A')
        self.assertEqual(j.update(self.snapshot(success=False), session_key='A')['status'], 'unknown')
        r = j.update(self.snapshot(2, 1), session_key='A')
        self.assertTrue(r['previous_read_interrupted'])
        self.assertFalse(r['coverage_complete'])
        self.assertEqual(j.update(self.snapshot(2), session_key='B')['status'], 'baseline')

    def test_sequence_conflict_does_not_advance_watermark(self):
        j = OperationJournal(); j.update(self.snapshot(1), session_key='A')
        changed = self.snapshot(2, 1); changed['commands'][1]['operation']['fields']['degree_raw'] = 44
        r = j.update(changed, session_key='A')
        self.assertEqual(r['diagnostic'], 'previous_ring_boundary_absent_or_ambiguous')
        self.assertEqual(len(j.update(self.snapshot(2, 1), session_key='A')['events']), 0)

    def test_same_outer_sequence_can_contain_multiple_operations(self):
        j = OperationJournal(); base = self.snapshot(10)
        j.update(base, session_key='A')
        snap = self.snapshot(11, 11, 10)
        snap['commands'][0]['ring_index'] = 20
        snap['commands'][1]['ring_index'] = 19
        r = j.update(snap, session_key='A')
        self.assertEqual([e['ring_index'] for e in r['events']], [19, 20])
        self.assertFalse(r['outer_sequence_is_unique_action_id'])

    def test_unknown_command_preserved_and_jsonl_roundtrips(self):
        j = OperationJournal(); j.update(self.snapshot(1), session_key='A')
        snap = self.snapshot(2, 1); snap['commands'][0]['operation'] = None
        r = j.update(snap, session_key='A')
        self.assertEqual(r['events'][0]['decode_status'], 'unknown')
        self.assertEqual(json.loads(encode_operation_batch(r)), r)
        self.assertTrue(encode_operation_batch(r).endswith(b'\n'))

    def test_old_directional_capture_fields_remain_identical(self):
        # Exercise the actual legacy memory fixture, including its double reads.
        from test_local_commands import LocalCommandTests
        from hok_ai.local_commands import capture_local_commands
        fixture = LocalCommandTests(); fixture.setUp()
        old = capture_local_commands(fixture.read, fixture.root, recent=1)
        new = capture_player_commands(fixture.read, fixture.root, recent=1)
        self.assertEqual(old['commands'][0]['directional_skill'], new['commands'][0]['directional_skill'])
        self.assertEqual(new['commands'][0]['operation']['fields']['degree_raw'], -9000)
        self.assertNotIn('operation', old['commands'][0])

    def test_new_field_change_invalidates_extended_capture(self):
        from test_local_commands import LocalCommandTests
        fixture = LocalCommandTests(); fixture.setUp()
        fixture.object(0x30400, 'CSDT_CMD_MOVE')
        count = 0
        def changing(at, n):
            nonlocal count
            raw = fixture.read(at, n)
            if (at, n) == (0x30400, 0x10):
                count += 1
                if count > 1: return raw[:0xc] + bytes(4)
            return raw
        struct.pack_into('<hB', fixture.data, 0x3040c-fixture.base, 9000, 1)
        result = capture_player_commands(changing, fixture.root, recent=1)
        self.assertFalse(result['success'])
        self.assertIsNone(result['commands'])

    def test_ccsync_byte_buffer_preserved_without_operation_guess(self):
        from test_local_commands import LocalCommandTests
        fixture = LocalCommandTests(); fixture.setUp()
        fixture.object(0x30200, 'CSDT_GAMING_CCSYNCINFO_EXTEND')
        fixture.pack(0x3020c, '<H', 2)
        fixture.pack(0x30210, '<Q', 0x40000)
        fixture.pack(0x40010, '<Q', 2)
        fixture.data[0x40018-fixture.base:0x4001a-fixture.base] = b'\x03\x00'
        result = capture_player_commands(fixture.read, fixture.root, recent=1)
        self.assertTrue(result['success'])
        command = result['commands'][0]
        self.assertEqual(command['ccsync_raw_hex'], '0300')
        self.assertIsNone(command['operation'])
        self.assertFalse(command['ccsync_semantics_verified'])


if __name__ == '__main__':
    unittest.main()
