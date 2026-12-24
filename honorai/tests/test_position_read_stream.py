import copy
import io
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

from hok_ai.position_read_stream import HEADER, ROW, decode_frame, frame_size, position_read_evidence, pull_on_client, NarrowReadHistory, verify_paired_wire


def checksum(raw):
    raw = bytearray(raw); struct.pack_into('<I', raw, 12, 0)
    struct.pack_into('<I', raw, 12, zlib.crc32(raw) & 0xffffffff)
    return bytes(raw)


def packet():
    raw = bytearray(HEADER + ROW); raw[:6] = b'HPR1\x01\x01'
    struct.pack_into('<HI', raw, 6, HEADER, len(raw))
    struct.pack_into('<4QHH', raw, 16, 18, 4, 100, 200, 1, ROW)
    p = HEADER
    struct.pack_into('<8I4Q', raw, p, 21, 26, 518, 1, 0, 7, 0, 1, 9, 77, 135, 140)
    for offset, when in ((64, 130), (112, 145)):
        struct.pack_into('<QQIIIIQQ', raw, p+offset, 62, 49236, 746, 1, 0, 6, when, 0)
    struct.pack_into('<IIQQ', raw, p+160, 0, 1, 91, 91)
    struct.pack_into('<3iI', raw, p+200, -45663, 0, 41368, 1)
    struct.pack_into('<4I', raw, p+216, 21, 26, 518, 1)
    struct.pack_into('<4I', raw, p+232, 21, 26, 518, 1)
    return checksum(raw)


def fixture():
    probe = decode_frame(packet())
    entity = dict(kind='heroes', slot=0, config_id=518, game_object_id=21, managed_core_sequence=26, presentation_config_id=518,
                  camp=1, validity=7, issues=0, local_slot_generation=9, related_actor_id=77,
                  position_raw=[-45663, 0, 41368], position_backend=1)
    frame = dict(session_id=18, sequence=4, collector_start_guest_ns=100, collector_end_guest_ns=200, entities=[entity])
    binding = dict(session_id=18, sequence=3, clock_source_identity=62, observed_guest_start_ns=80,
                   observed_guest_end_ns=90, players=[dict(same_frame_binding_observed=True,
                   actor_identity=[21, 26, 518, 1], captain_pool_generation=91, player_id=698)])
    after = copy.deepcopy(binding); after.update(sequence=5, observed_guest_start_ns=210, observed_guest_end_ns=220)
    return frame, probe, binding, after


def raw_hks():
    raw = bytearray(448+1536); raw[:6] = b'HKS5\x05\x01'
    raw[16:48] = packet()[16:48]; struct.pack_into('<IHH', raw, 56, 1, 6, 1536); struct.pack_into('<HH', raw, 80, 32, 160)
    p = 448; struct.pack_into('<HH', raw, p+8, 1, 0)
    for source, target, size in ((0,228,4),(4,500,4),(8,232,4),(12,16,4),(20,20,8),(28,224,4),(32,136,8),(40,32,8),(200,40,12)):
        raw[p+target:p+target+size] = packet()[HEADER+source:HEADER+source+size]
    return bytes(raw)


class PositionReadTests(unittest.TestCase):
    def test_narrow_interval_retains_two_clocks_and_no_training_claim(self):
        frame, probe, before, after = fixture()
        result = position_read_evidence(frame, probe, before, after)
        row = result['heroes'][0]
        self.assertEqual(row['position_read_guest_interval_ns'], [135, 140])
        self.assertTrue(row['narrow_read_diagnostic_eligible'])
        self.assertEqual(row['player_id'], 698)
        self.assertFalse(result['training_enabled'])
        self.assertFalse(row['fixed_position_per_logic_frame_verified'])

    def test_checksum_bounds_and_reserved_data_rejected(self):
        raw = bytearray(packet()); raw[-1] ^= 1
        for value in (bytes(raw), packet()[:-1], packet()[:20]):
            with self.assertRaises(ValueError): decode_frame(value)
        for offset, fmt, value in ((48, '<H', 257), (50, '<H', 1), (52, '<I', 1),
                                   (HEADER+184, '<I', 1), (HEADER+248, '<I', 1)):
            raw = bytearray(packet()); struct.pack_into(fmt, raw, offset, value)
            with self.assertRaises(ValueError): decode_frame(checksum(raw))

    def test_read_timing_must_be_inside_clock_and_snapshot(self):
        for offset, value in ((48, 129), (56, 146), (64+32, 99), (112+32, 201)):
            raw = bytearray(packet()); struct.pack_into('<Q', raw, HEADER+offset, value)
            with self.assertRaises(ValueError): decode_frame(checksum(raw))

    def test_identity_and_pool_changes_are_unknown_or_rejected(self):
        for offset in (176, 232):
            raw = bytearray(packet()); raw[HEADER+offset] += 1
            with self.assertRaises(ValueError): decode_frame(checksum(raw))
            struct.pack_into('<I', raw, HEADER+160, 2)
            probe = decode_frame(checksum(raw))
            frame, _, before, after = fixture()
            self.assertEqual(position_read_evidence(frame, probe, before, after)['heroes'][0]['unknown_reason'], 'hero_identity_unverified')

    def test_clock_crossing_and_pause_are_unknown(self):
        for offset, value, reason in ((112+8, 49302, 'logic_clock_crossed_during_position_read'),
                                      (112+28, 7, 'active_clock_unavailable')):
            raw = bytearray(packet()); struct.pack_into('<Q' if offset == 120 else '<I', raw, HEADER+offset, value)
            frame, _, before, after = fixture()
            row = position_read_evidence(frame, decode_frame(checksum(raw)), before, after)['heroes'][0]
            self.assertEqual(row['unknown_reason'], reason)
            self.assertFalse(row['narrow_read_diagnostic_eligible'])

    def test_binding_wrong_scope_or_captain_is_unknown(self):
        for field, value in (('session_id', 19), ('sequence', 4), ('clock_source_identity', 63), ('observed_guest_end_ns', 101)):
            frame, probe, before, after = fixture(); before[field] = value
            row = position_read_evidence(frame, probe, before, after)['heroes'][0]
            self.assertEqual(row['unknown_reason'], 'player_captain_binding_unverified')
        frame, probe, before, after = fixture(); after['players'][0]['captain_pool_generation'] += 1
        self.assertFalse(position_read_evidence(frame, probe, before, after)['heroes'][0]['narrow_read_diagnostic_eligible'])

    def test_masked_invalid_position_is_unknown_never_absence(self):
        frame, probe, before, after = fixture()
        frame['entities'][0].update(validity=3, position_raw=None, issues=64)
        probe['heroes'][0].update(validity=3, issues=64)
        row = position_read_evidence(frame, probe, before, after)['heroes'][0]
        self.assertEqual(row['unknown_reason'], 'position_backend_or_read_rejected')

    def test_hks_population_and_position_mismatch_fail(self):
        for key, value in (('slot', 1), ('position_raw', [1, 2, 3]), ('related_actor_id', 78)):
            frame, probe, before, after = fixture(); frame['entities'][0][key] = value
            with self.assertRaises(ValueError): position_read_evidence(frame, probe, before, after)

    def test_duplicate_hero_identity_is_unknown(self):
        frame, probe, before, after = fixture()
        frame['entities'].append(dict(frame['entities'][0], slot=1))
        probe['heroes'].append(dict(probe['heroes'][0], slot=1))
        for row in position_read_evidence(frame, probe, before, after)['heroes']:
            self.assertEqual(row['unknown_reason'], 'hero_identity_ambiguous')

    def test_native_and_managed_hero_or_generation_mismatch_is_unknown(self):
        for field, value, reason in (('config_id', 125, 'hero_identity_unverified'),
                                     ('local_slot_generation', 0, 'position_backend_or_read_rejected')):
            frame, probe, before, after = fixture(); frame['entities'][0][field] = value
            if field == 'local_slot_generation': probe['heroes'][0][field] = value
            self.assertEqual(position_read_evidence(frame, probe, before, after)['heroes'][0]['unknown_reason'], reason)

    def test_positive_clock_must_respect_verified_tick_bounds(self):
        raw = bytearray(packet()); struct.pack_into('<Q', raw, HEADER+64+8, 604800001)
        with self.assertRaises(ValueError): decode_frame(checksum(raw))

    def test_missing_attempt_stays_unknown(self):
        raw = bytearray(packet()); raw[HEADER+48:] = bytes(ROW-48)
        struct.pack_into('<I', raw, HEADER+160, 1)
        frame, _, before, after = fixture()
        row = position_read_evidence(frame, decode_frame(checksum(raw)), before, after)['heroes'][0]
        self.assertEqual(row['unknown_reason'], 'position_read_unavailable')

    def test_duplicate_slots_and_nonmonotonic_scope_fail(self):
        raw = bytearray(packet()); raw.extend(raw[HEADER:]); struct.pack_into('<I', raw, 8, len(raw)); struct.pack_into('<H', raw, 48, 2)
        with self.assertRaises(ValueError): decode_frame(checksum(raw))
        frame, probe, before, after = fixture(); probe['sequence'] += 1
        with self.assertRaises(ValueError): position_read_evidence(frame, probe, before, after)

    def test_client_requests_opt_in_and_retains_both_raw_frames(self):
        frame, _, _, _ = fixture(); hks = raw_hks()
        stream = io.BytesIO(hks + packet()); sent = []
        client = SimpleNamespace(socket=SimpleNamespace(sendall=sent.append), exact=stream.read, session=None, sequence=None)
        with patch('hok_ai.game_stream.frame_size', return_value=len(hks)), patch('hok_ai.game_stream.decode_frame', return_value=frame):
            result = pull_on_client(client)
        self.assertEqual(sent, [b'PRD1']); self.assertEqual(result[2:], (hks, packet()))
        self.assertEqual(client.sequence, 4)

    def test_raw_pairing_checks_masked_fields_and_coordinates(self):
        self.assertTrue(verify_paired_wire(raw_hks(), packet()))
        for offset in (16, 56, 60, 80, 448+8, 448+228, 448+40, 448+136):
            raw = bytearray(raw_hks()); raw[offset] ^= 1
            with self.assertRaises(ValueError): verify_paired_wire(bytes(raw), packet())

    def test_history_reports_changed_coordinate_without_claiming_parser_fault(self):
        evidence = position_read_evidence(*fixture()); history = NarrowReadHistory()
        self.assertEqual(history.observe(evidence), [])
        next_read = copy.deepcopy(evidence)
        next_read['heroes'][0]['position_read_guest_interval_ns'] = [150, 155]
        next_read['heroes'][0]['position_raw'][0] += 20
        result = history.observe(next_read)
        self.assertEqual(len(result), 1); self.assertTrue(result[0]['position_changed'])
        self.assertFalse(result[0]['source_fault_verified']); self.assertFalse(result[0]['training_enabled'])

    def test_history_resets_after_unknown_gap_session_recycle_or_clock_advance(self):
        for kind in ('unknown', 'gap', 'session', 'generation', 'clock'):
            evidence = position_read_evidence(*fixture()); history = NarrowReadHistory(); history.observe(evidence)
            current = copy.deepcopy(evidence); row = current['heroes'][0]
            row['position_read_guest_interval_ns'] = [150, 155]
            if kind == 'unknown': row['narrow_read_diagnostic_eligible'] = False
            if kind == 'gap': row['position_read_guest_interval_ns'] = [300_000_150, 300_000_155]
            if kind == 'session': current['session_id'] += 1
            if kind == 'generation': row['pool_generation_before'] += 1
            if kind == 'clock': row['before_clock']['tick_ms'] += 66
            self.assertEqual(history.observe(current), [], kind)
            if kind == 'unknown':
                self.assertEqual(history.observe(evidence), [])


if __name__ == '__main__': unittest.main()
