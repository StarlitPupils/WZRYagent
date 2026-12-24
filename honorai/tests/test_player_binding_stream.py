import io
import struct
import unittest
import zlib
from types import SimpleNamespace
from hok_ai.player_binding_stream import decode_frame, pull_on_client, HEADER, ROW


def checksum(raw):
    struct.pack_into('<I', raw, 12, 0)
    struct.pack_into('<I', raw, 12, zlib.crc32(raw) & 0xffffffff)
    return bytes(raw)


def packet(*, seq=1, status=0, flags=7, row_status=0):
    raw = bytearray(HEADER + ROW)
    raw[:6] = b'HPB1\x01\x01'
    struct.pack_into('<HI', raw, 6, HEADER, len(raw))
    struct.pack_into('<7Q', raw, 16, 8, seq, 80, 90, 19, 726, 726)
    struct.pack_into('<3IHHQI', raw, 72, 11, 11, status, 1, ROW, 71, flags)
    struct.pack_into('<6IQIIQ', raw, HEADER, 8, 698, 1, 3, 166, 1, 1 << 40, row_status, 0, 0)
    return checksum(raw)


class BindingStreamTests(unittest.TestCase):
    def test_full_identity_and_u64_pool_generation_without_execution_claim(self):
        value = decode_frame(packet())
        self.assertEqual(value['players'][0]['actor_identity'], [1, 3, 166, 1])
        self.assertEqual(value['players'][0]['captain_pool_generation'], 1 << 40)
        self.assertFalse(value['execution_verified'])
        self.assertFalse(value['controlled_actor_at_command_frame_verified'])
        self.assertFalse(value['training_enabled'])

    def test_cross_frame_or_inactive_packets_keep_raw_identity_but_mask_actor(self):
        for status, flags in ((2, 3), (5, 2), (1, 0)):
            value = decode_frame(packet(status=status, flags=flags))
            self.assertIsNone(value['players'][0]['actor_identity'])
            self.assertEqual(value['players'][0]['actor_identity_raw'], [1, 3, 166, 1])

    def test_missing_recycled_or_invalid_row_does_not_bind(self):
        for status in (1, 2, 4):
            self.assertIsNone(decode_frame(packet(row_status=status))['players'][0]['actor_identity'])

    def test_checksum_truncation_and_declared_bounds_fail(self):
        raw = bytearray(packet()); raw[-1] ^= 1
        for current in (bytes(raw), packet()[:-1], packet()[:20]):
            with self.assertRaises(ValueError):
                decode_frame(current)
        for offset, fmt, value in ((84, '<H', 41), (86, '<H', 44), (8, '<I', 0)):
            raw = bytearray(packet()); struct.pack_into(fmt, raw, offset, value)
            with self.assertRaises(ValueError):
                decode_frame(checksum(raw))

    def test_positive_flags_and_clock_fields_must_agree(self):
        for raw in (packet(flags=3), packet(flags=15)):
            with self.assertRaises(ValueError):
                decode_frame(raw)
        for offset in (64, 76):
            raw = bytearray(packet()); raw[offset] += 1
            with self.assertRaises(ValueError):
                decode_frame(checksum(raw))

    def test_positive_incomplete_identity_and_reserved_data_rejected(self):
        for offset, fmt, value in ((HEADER+4, '<I', 0), (HEADER+20, '<I', 3), (HEADER+24, '<Q', 0), (HEADER+40, '<Q', 1), (104, '<Q', 1)):
            raw = bytearray(packet()); struct.pack_into(fmt, raw, offset, value)
            with self.assertRaises(ValueError):
                decode_frame(checksum(raw))

    def test_duplicate_keys_or_player_ids_rejected(self):
        raw = bytearray(packet()); raw.extend(raw[HEADER:])
        struct.pack_into('<I', raw, 8, len(raw)); struct.pack_into('<H', raw, 84, 2)
        for distinct_key in (False, True):
            if distinct_key:
                struct.pack_into('<I', raw, HEADER+ROW, 9)
            with self.assertRaises(ValueError):
                decode_frame(checksum(raw))

    def test_client_uses_optional_request_and_same_sequence_guard(self):
        stream = io.BytesIO(packet() + packet())
        sent = []
        client = SimpleNamespace(socket=SimpleNamespace(sendall=sent.append), exact=stream.read, session=None, sequence=None)
        result, raw = pull_on_client(client)
        self.assertEqual(sent, [b'PBID'])
        self.assertEqual(raw, packet())
        self.assertEqual(client.sequence, 1)
        with self.assertRaises(ValueError):
            pull_on_client(client)
