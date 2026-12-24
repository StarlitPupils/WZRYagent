from pathlib import Path
import socket
import struct
import unittest
import zlib

from hok_ai.game_stream import (decode_frame, frame_size, GameClient, HEADER_SIZE,
                                GLOBAL_SIZE, GROUP_COUNT, GROUP_SIZE, ROW_SIZE)

FIXTURE = Path(__file__).parent/'fixtures/hks2-training-frame.bin'
ROWS = HEADER_SIZE+GLOBAL_SIZE+GROUP_COUNT*GROUP_SIZE


def checked(data):
    data = bytearray(data)
    struct.pack_into('<I', data, 92, 0)
    struct.pack_into('<I', data, 92, zlib.crc32(data)&0xffffffff)
    return bytes(data)


class GameStreamTests(unittest.TestCase):
    def setUp(self):
        # Captured from the actual native producer in the user's training session.
        self.raw = FIXTURE.read_bytes()
        self.frame = decode_frame(self.raw)

    def test_real_native_frame_multientity_and_unknowns(self):
        self.assertEqual([g['list_count'] for g in self.frame['groups'][:2]], [10, 23])
        heroes = [e for e in self.frame['entities'] if e['kind']=='heroes']
        self.assertEqual(sum(e['placement_hint']=='off_map_sentinel' for e in heroes), 6)
        self.assertEqual(sum(e['placement_hint']=='world_coordinate_candidate' for e in heroes), 4)
        self.assertEqual(len(self.frame['camera_matrix_raw']), 16)
        self.assertTrue(self.frame['partial_original_coverage'])
        for e in self.frame['entities']:
            self.assertIsNone(e['visibility'])
            self.assertIsNone(e['alive'])
            self.assertIsNone(e['respawn_seconds'])

    def test_resource_id_is_not_limited_to_hero_range(self):
        self.assertTrue(any(e['kind']=='resources' and (e['config_id'] or 0)>649
                            for e in self.frame['entities']))

    def test_unclassified_actors_keep_provenance_and_health(self):
        candidates = [e for e in self.frame['entities'] if e['kind']=='other_actor_candidates']
        self.assertEqual(len(candidates), 24)
        self.assertTrue(all(e['source_path']=='manager_298' and e['hp'] is not None for e in candidates))

    def test_corruption_truncation_and_trailing_bytes_rejected(self):
        bad = bytearray(self.raw);bad[-1] ^= 1
        for raw in (bad, self.raw[:-1], self.raw+b'\0', b''):
            with self.subTest(size=len(raw)), self.assertRaises(ValueError):
                decode_frame(raw)

    def test_lengths_bounded_before_body_read(self):
        header = bytearray(self.raw[:HEADER_SIZE])
        struct.pack_into('<I', header, 8, 0xffffffff)
        with self.assertRaises(ValueError):
            frame_size(header)

    def test_group_cannot_point_outside_packet(self):
        bad = bytearray(self.raw)
        struct.pack_into('<I', bad, HEADER_SIZE+GLOBAL_SIZE+12, 512)
        with self.assertRaises(ValueError):
            decode_frame(checked(bad))

    def test_invalid_field_is_unknown_and_zero_hp_can_be_valid(self):
        bad = bytearray(self.raw)
        struct.pack_into('<I', bad, ROWS+20, 1|2|4|8)
        struct.pack_into('<I', bad, ROWS+52, 0)
        frame = decode_frame(checked(bad))
        self.assertEqual(frame['entities'][0]['hp'], 0)
        self.assertIsNone(frame['entities'][0]['cooldowns'][0]['seconds'])
        struct.pack_into('<I', bad, ROWS+20, 0)
        frame = decode_frame(checked(bad))
        self.assertIsNone(frame['entities'][0]['hp'])
        self.assertIsNone(frame['entities'][0]['position_raw'])
        self.assertIsNone(frame['entities'][0]['config_id'])

    def test_invalid_matrix_nan_rejected(self):
        bad = bytearray(self.raw)
        struct.pack_into('<f', bad, HEADER_SIZE+8, float('nan'))
        with self.assertRaises(ValueError):
            decode_frame(checked(bad))

    def test_collection_timestamps_checked(self):
        bad = bytearray(self.raw)
        struct.pack_into('<Q', bad, ROWS+128, 0)
        with self.assertRaises(ValueError):
            decode_frame(checked(bad))

    def test_reserved_or_unrecognized_validity_rejected(self):
        for offset, value in ((ROWS+144, 1), (ROWS+20, 1<<31)):
            bad = bytearray(self.raw);struct.pack_into('<I', bad, offset, value)
            with self.assertRaises(ValueError):
                decode_frame(checked(bad))

    def test_network_stream_fragmentation_and_eof(self):
        receiver, sender = socket.socketpair()
        client = GameClient.__new__(GameClient)
        client.socket = receiver
        sender.sendall(b'abc');sender.shutdown(socket.SHUT_WR)
        self.assertEqual(client.exact(2), b'ab')
        with self.assertRaises(ConnectionError):
            client.exact(2)
        client.close();sender.close()


if __name__ == '__main__':
    unittest.main()
