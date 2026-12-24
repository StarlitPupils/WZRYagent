import struct
import unittest

from hok_ai.received_commands import capture_received_packets, ReceivedPacketJournal


class Memory:
    def __init__(self):
        self.data = bytearray(2 * 1024 * 1024)
        self.cursor = 0x11000
        self.classes = {}
        self.window = self.object('FrameWindow', {'_receiveWindow': 8})
        self.array = self.object('SCPKG_FRAPBOOT_SINGLE[]', size=0x18 + 900 * 8)
        self.pack(self.array + 0x10, '<Q', 900)
        self.pack(self.window + 8, '<Q', self.array)

    def alloc(self, size):
        at = self.cursor
        self.cursor += (size + 15) // 16 * 16
        return at

    def pack(self, at, fmt, *values):
        struct.pack_into(fmt, self.data, at, *values)

    def string(self, value):
        at = self.alloc(128)
        self.data[at:at + len(value)] = value.encode()
        return at

    def object(self, name, fields=None, size=0x100):
        if name not in self.classes:
            cp = self.alloc(0x180); table = self.alloc(8192)
            self.pack(cp + 0x10, '<Q', self.string(name)); self.pack(cp + 0x80, '<Q', table)
            for i, (field, offset) in enumerate((fields or {}).items()):
                self.pack(table + i * 32, '<QQQiI', self.string(field), 0, cp, offset, 0)
            self.classes[name] = cp
        at = self.alloc(size); self.pack(at, '<Q', self.classes[name])
        return at

    def packet(self, index, frame, payload=b'\x01\x00\x02'):
        at = self.object('SCPKG_FRAPBOOT_SINGLE', {'dwKFrapsNo': 0xc, 'wLen': 0x10, 'szInfoBuff': 0x18})
        self.pack(at + 0xc, '<I', frame); self.pack(at + 0x10, '<H', len(payload))
        if payload:
            data = self.object('Byte[]', size=0x18 + len(payload)); self.pack(data + 0x10, '<Q', len(payload))
            self.data[data + 0x18:data + 0x18 + len(payload)] = payload
            self.pack(at + 0x18, '<Q', data)
        self.pack(self.array + 0x18 + index * 8, '<Q', at)
        return at

    def read(self, at, n):
        if not 0x10000 <= at <= len(self.data) - n:
            raise OSError('Unmapped fixture memory')
        return bytes(self.data[at:at + n])


class ReceivedCommandTests(unittest.TestCase):
    def test_empty_network_window_is_unknown_not_noop(self):
        m = Memory(); r = capture_received_packets(m.read, m.window)
        self.assertTrue(r['success']); self.assertEqual(r['packets'], [])
        self.assertFalse(r['coverage_complete']); self.assertFalse(r['absence_is_noop'])
        self.assertFalse(r['all_player_requests_captured'])

    def test_structural_packet_capture_never_claims_decoded_inputs(self):
        m = Memory(); m.packet(7, 100, b'\x01\x10\x20')
        r = capture_received_packets(m.read, m.window)
        self.assertTrue(r['success']); self.assertEqual(r['nonnull_slots'], 1)
        p = r['packets'][0]
        self.assertEqual((p['frame_number_raw'], p['payload_hex']), (100, '011020'))
        self.assertIsNone(p['sender_object_id']); self.assertFalse(p['training_enabled'])
        self.assertFalse(r['operation_fields_decoded'])

    def test_select_latest_frames_by_number_not_ring_index(self):
        m = Memory(); m.packet(850, 100); m.packet(2, 300); m.packet(400, 200)
        r = capture_received_packets(m.read, m.window, max_packets=2)
        self.assertTrue(r['success']); self.assertTrue(r['packet_window_truncated'])
        self.assertEqual([p['frame_number_raw'] for p in r['packets']], [300, 200])

    def test_zero_length_packet_with_null_payload_is_retained_unknown(self):
        m = Memory(); m.packet(0, 5, b'')
        r = capture_received_packets(m.read, m.window)
        self.assertTrue(r['success']); self.assertEqual(r['packets'][0]['payload_hex'], '')
        self.assertFalse(r['absence_is_noop'])

    def test_wrong_class_or_capacity_fail_closed(self):
        for variant in ('class', 'capacity'):
            m = Memory()
            if variant == 'class':
                wrong = m.object('CSDT_GAMING_UPER_INFO_EXTEND[]'); m.pack(m.window + 8, '<Q', wrong)
            else:
                m.pack(m.array + 0x10, '<Q', 901)
            r = capture_received_packets(m.read, m.window)
            self.assertFalse(r['success']); self.assertEqual(r['packets'], [])

    def test_payload_length_over_capacity_rejected(self):
        m = Memory(); packet = m.packet(0, 5, b'abc'); m.pack(packet + 0x10, '<H', 4)
        r = capture_received_packets(m.read, m.window)
        self.assertFalse(r['success']); self.assertEqual(r['packets'], [])

    def test_new_packet_in_other_slot_does_not_discard_stable_selected_packet(self):
        m = Memory(); m.packet(0, 5)
        seen = 0
        def read(at, n):
            nonlocal seen
            if at == m.array + 0x18 and n == 900 * 8:
                seen += 1
                if seen == 2:
                    m.packet(1, 6)
            return m.read(at, n)
        r = capture_received_packets(read, m.window)
        self.assertTrue(r['success']); self.assertTrue(r['receive_array_changed_during_capture'])
        self.assertEqual([p['frame_number_raw'] for p in r['packets']], [5])
        self.assertFalse(r['coverage_complete'])

    def test_mutation_during_read_retains_evidence_without_emitting_packets(self):
        m = Memory(); packet = m.packet(0, 5)
        reads = 0
        def read(at, n):
            nonlocal reads
            if at == packet + 0xc:
                reads += 1
                return struct.pack('<I', 6)
            return m.read(at, n)
        r = capture_received_packets(read, m.window)
        self.assertFalse(r['success']); self.assertEqual(r['packets'], [])
        self.assertGreater(reads, 0); self.assertTrue(r['read_capture'])

    def test_exact_read_transcript_can_replay_without_live_memory(self):
        m = Memory(); m.packet(5, 200); r = capture_received_packets(m.read, m.window)
        transcript = iter(r['read_capture'])
        def replay(at, n):
            row = next(transcript)
            self.assertEqual((hex(at), n), (row['address'], row['size']))
            return bytes.fromhex(row['data_hex'])
        actual = capture_received_packets(replay, m.window)
        for key in ('observed_host_start_ns', 'observed_host_end_ns'):
            actual[key] = r[key]
        self.assertEqual(actual, r)
        self.assertIsNone(next(transcript, None))

    @staticmethod
    def snapshot(*numbers):
        return {'success': True, 'frame_window': 'A', 'receive_array': 'B',
                'packets': [{'frame_number_raw': n, 'payload_sha256': str(n)} for n in numbers]}

    def test_baseline_not_historical_new_actions_and_following_empty_not_noop(self):
        j = ReceivedPacketJournal(); r = j.update(self.snapshot(10, 11), session_key='P')
        self.assertEqual(r['events'], []); self.assertEqual(r['status'], 'baseline')
        r = j.update(self.snapshot(11, 12, 13), session_key='P')
        self.assertEqual([x['frame_number_raw'] for x in r['events']], [12, 13])
        self.assertFalse(r['coverage_complete']); self.assertFalse(r['absence_is_noop'])
        r = j.update(self.snapshot(), session_key='P')
        self.assertFalse(r['absence_is_noop'])

    def test_first_occupancy_after_empty_is_baseline(self):
        j = ReceivedPacketJournal(); j.update(self.snapshot(), session_key='P')
        r = j.update(self.snapshot(9), session_key='P')
        self.assertEqual(r['status'], 'baseline'); self.assertEqual(r['events'], [])

    def test_gap_and_recovery_do_not_imply_no_operation(self):
        j = ReceivedPacketJournal(); j.update(self.snapshot(10, 11), session_key='P')
        j.update({'success': False}, session_key='P')
        r = j.update(self.snapshot(12, 13), session_key='P')
        self.assertTrue(r['previous_read_interrupted']); self.assertTrue(r['raw_packet_gap_possible'])
        self.assertFalse(r['coverage_complete'])

    def test_revised_frame_or_rewind_rebases_without_fake_new_events(self):
        for variant in ('revision', 'rewind'):
            j = ReceivedPacketJournal(); j.update(self.snapshot(10, 11), session_key='P')
            s = self.snapshot(10, 11) if variant == 'revision' else self.snapshot(1, 2)
            if variant == 'revision':
                s['packets'][0]['payload_sha256'] = 'changed'
            r = j.update(s, session_key='P')
            self.assertEqual(r['status'], 'unknown'); self.assertEqual(r['events'], [])

    def test_process_change_is_not_new_remote_actions(self):
        j = ReceivedPacketJournal(); j.update(self.snapshot(10), session_key='P')
        r = j.update(self.snapshot(11), session_key='Q')
        self.assertEqual(r['status'], 'baseline'); self.assertEqual(r['events'], [])

    def test_duplicate_frame_numbers_are_ambiguous(self):
        j = ReceivedPacketJournal(); j.update(self.snapshot(10), session_key='P')
        r = j.update(self.snapshot(11, 11), session_key='P')
        self.assertEqual(r['status'], 'unknown'); self.assertEqual(r['events'], [])


if __name__ == '__main__':
    unittest.main()
