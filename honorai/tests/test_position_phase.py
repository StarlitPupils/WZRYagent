import copy
import io
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hok_ai.position_read_stream import (HEADER, PHASE_ROW, decode_frame, frame_size, pull_on_client,
    position_read_evidence, verify_paired_wire, PositionPhaseHistory)
from test_position_read_stream import packet, checksum, fixture, raw_hks


def phase_packet():
    raw = bytearray(packet()+bytes(64)); raw[:6] = b'HPR2\x02\x01'
    struct.pack_into('<I', raw, 8, len(raw)); struct.pack_into('<H', raw, 50, PHASE_ROW)
    struct.pack_into('<QQ', raw, HEADER+184, 901, 903)
    struct.pack_into('<IH', raw, HEADER+248, 1, 2)
    for offset, when in ((256, 132), (288, 143)):
        struct.pack_into('<QIIQQ', raw, HEADER+offset, 77, 49269, 0, when, 0)
    return checksum(raw)


def phase_evidence():
    frame, _, before, after = fixture()
    return position_read_evidence(frame, decode_frame(phase_packet()), before, after)


class PositionPhaseTests(unittest.TestCase):
    def test_two_clock_domains_and_source_tokens_are_preserved(self):
        value = decode_frame(phase_packet()); row = value['heroes'][0]
        self.assertEqual(value['protocol'], 'HPR2')
        self.assertEqual(row['before_clock']['tick_ms'], 49236)
        self.assertEqual(row['native_core_clock_before']['tick_ms'], 49269)
        self.assertEqual(row['position_source_token'], 901)
        self.assertEqual(row['position_selector_index'], 2)
        self.assertTrue(phase_evidence()['heroes'][0]['position_phase_diagnostic_eligible'])
        self.assertTrue(verify_paired_wire(raw_hks(), phase_packet()))
        self.assertFalse(value['training_enabled'])

    def test_old_protocol_is_unchanged_and_new_width_is_strict(self):
        self.assertNotIn('native_core_clock_before', decode_frame(packet())['heroes'][0])
        for offset, fmt, value in ((50, '<H', 256), (8, '<I', 320), (HEADER+254, '<H', 1), (HEADER+256+24, '<Q', 1)):
            raw = bytearray(phase_packet()); struct.pack_into(fmt, raw, offset, value)
            with self.assertRaises(ValueError): decode_frame(checksum(raw))

    def test_native_clock_bracket_cannot_be_outside_actual_read(self):
        for offset, when in ((256, 129), (256, 136), (288, 139), (288, 146)):
            raw = bytearray(phase_packet()); struct.pack_into('<Q', raw, HEADER+offset+16, when)
            with self.assertRaises(ValueError): decode_frame(checksum(raw))

    def test_crossing_or_unknown_native_clock_stays_unknown(self):
        for offset, fmt, value, reason in ((288+8, '<I', 49302, 'native_core_clock_crossed_during_position_read'),
                (256+12, '<I', 1, 'native_core_clock_unavailable_changed_or_rejected'),
                (256+12, '<I', 2, 'native_core_clock_unavailable_changed_or_rejected'),
                (256, '<Q', 78, 'native_core_clock_unavailable_changed_or_rejected')):
            raw = bytearray(phase_packet()); struct.pack_into(fmt, raw, HEADER+offset, value)
            frame, _, before, after = fixture()
            row = position_read_evidence(frame, decode_frame(checksum(raw)), before, after)['heroes'][0]
            self.assertTrue(row['narrow_read_diagnostic_eligible'])
            self.assertFalse(row['position_phase_diagnostic_eligible'])
            self.assertEqual(row['position_phase_unknown_reason'], reason)

    def test_native_tick_bounds_and_failed_source_evidence_reject(self):
        for offset, fmt, value in ((256+8, '<I', 604800001), (184, '<Q', 0), (252, '<H', 257), (256+16, '<Q', 0)):
            raw = bytearray(phase_packet()); struct.pack_into(fmt, raw, HEADER+offset, value)
            with self.assertRaises(ValueError): decode_frame(checksum(raw))
        raw = bytearray(phase_packet()); struct.pack_into('<I', raw, HEADER+212, 0)
        with self.assertRaises(ValueError): decode_frame(checksum(raw))

    def test_missing_read_does_not_invent_native_clock(self):
        raw = bytearray(phase_packet()); raw[HEADER+48:] = bytes(PHASE_ROW-48); struct.pack_into('<I', raw, HEADER+160, 1)
        probe = decode_frame(checksum(raw)); self.assertFalse(probe['heroes'][0]['native_core_clock_before']['sampled'])
        frame, _, before, after = fixture()
        self.assertFalse(position_read_evidence(frame, probe, before, after)['heroes'][0]['position_phase_diagnostic_eligible'])

    def test_history_distinguishes_native_advancement_source_switch_and_unexplained_change(self):
        for change, expected in (('core','client_unchanged_core_advanced'), ('position','both_clocks_unchanged'),
                                ('source','position_source_changed'), ('client','client_advanced_core_unchanged')):
            first = phase_evidence(); second = copy.deepcopy(first); row = second['heroes'][0]
            row['position_read_guest_interval_ns'] = [150,155]; row['position_raw'][0] += 20
            if change == 'core': row['native_core_clock_before']['tick_ms'] += 33; row['native_core_clock_after']['tick_ms'] += 33
            if change == 'source': row['position_source_token'] += 1; row['before_clock']['frame'] += 1
            if change == 'client': row['before_clock']['frame'] += 1; row['before_clock']['tick_ms'] += 66
            history = PositionPhaseHistory(); self.assertEqual(history.observe(first), [])
            result = history.observe(second); self.assertEqual(result[0]['category'], expected)
            self.assertTrue(result[0]['position_changed']); self.assertFalse(result[0]['phase_semantics_verified'])
            self.assertFalse(result[0]['execution_verified']); self.assertFalse(result[0]['training_enabled'])

    def test_history_breaks_on_invalid_sample_rewind_recycle_and_large_gap(self):
        for change in ('unknown','rewind','generation','gap','clock_source','session'):
            first = phase_evidence(); second = copy.deepcopy(first); row = second['heroes'][0]
            row['position_read_guest_interval_ns'] = [150,155]
            if change == 'unknown': row['position_phase_diagnostic_eligible'] = False
            if change == 'rewind': row['native_core_clock_before']['tick_ms'] -= 33
            if change == 'generation': row['pool_generation_before'] += 1
            if change == 'gap': row['position_read_guest_interval_ns'] = [300_000_150,300_000_155]
            if change == 'clock_source': row['native_core_clock_before']['source'] += 1
            if change == 'session': second['session_id'] += 1
            history = PositionPhaseHistory(); history.observe(first); self.assertEqual(history.observe(second), [], change)

    def test_client_explicit_phase_request_and_expected_protocol(self):
        frame, _, _, _ = fixture(); hks = raw_hks(); sent=[]
        client = SimpleNamespace(socket=SimpleNamespace(sendall=sent.append), exact=io.BytesIO(hks+phase_packet()).read, session=None, sequence=None)
        with patch('hok_ai.game_stream.frame_size', return_value=len(hks)), patch('hok_ai.game_stream.decode_frame', return_value=frame):
            result = pull_on_client(client, position_phase=True)
        self.assertEqual(sent,[b'PRD2']); self.assertEqual(result[1]['protocol'],'HPR2')
        client = SimpleNamespace(socket=SimpleNamespace(sendall=sent.append), exact=io.BytesIO(hks+packet()).read, session=None, sequence=None)
        with patch('hok_ai.game_stream.frame_size', return_value=len(hks)), patch('hok_ai.game_stream.decode_frame', return_value=frame):
            with self.assertRaises(ValueError): pull_on_client(client, position_phase=True)


if __name__ == '__main__': unittest.main()
