from dataclasses import replace
import io
import socket
import struct
import threading
import time
import unittest
import zlib

from hok_ai.state_stream import (ENTITY, HEADER, FrameDecoder, EntityState, StateFrame,
                                  StateClient, LatestState, capture, decode_frame, encode_frame)


def example(sequence=1):
    return StateFrame(3, 0, 1, 0x0102030405060708, sequence, 123456, 0, 25, 0,
                      (EntityState(7, 166, 1, valid=7 | (31 << 8), xyz=(100, 0, -300), hp=800, max_hp=1000,
                                   cooldown_seconds=(0, 1, 2, 3, 4), raw_cooldown_seconds=(0, 1, 2, 3, 4)),))


class StateStreamTests(unittest.TestCase):
    def test_wire_layout_and_crc_match_independent_offsets(self):
        data = encode_frame(example())
        self.assertEqual(HEADER.size, 64)
        self.assertEqual(ENTITY.size, 96)
        self.assertEqual(len(data), 160)
        self.assertEqual(data[:8], b'HKS1\x01\x03\x01\x00')
        self.assertEqual(data[16:24], b'\x08\x07\x06\x05\x04\x03\x02\x01')
        self.assertEqual(struct.unpack_from('<i', data, 64+28)[0], -300)
        self.assertEqual(struct.unpack_from('<I', data, 64+32)[0], 800)
        self.assertEqual(struct.unpack_from('<5i', data, 64+40), (0, 1, 2, 3, 4))
        blanked = data[:60] + b'\0'*4 + data[64:]
        self.assertEqual(struct.unpack_from('<I', data, 60)[0], zlib.crc32(blanked))
        self.assertEqual(decode_frame(data), example())

    def test_unknown_fields_are_not_zero_or_ready(self):
        frame = replace(example(), entities=(EntityState(7, 0, 0),))
        observation = decode_frame(encode_frame(frame)).observation()
        self.assertFalse(observation['control_ready'])
        self.assertTrue(observation['synthetic'])
        hero = observation['heroes'][0]
        self.assertIsNone(hero['hp'])
        self.assertIsNone(hero['xyz'])
        self.assertEqual(hero['cooldown_slots_seconds'], [None]*5)
        self.assertIsNone(hero['visibility'])
        self.assertIsNone(observation['source_age_ms'])

    def test_every_split_and_coalesced_frames_emit_without_next_prefix(self):
        first, second = encode_frame(example()), encode_frame(example(2))
        for boundary in range(len(first)+1):
            decoder = FrameDecoder()
            self.assertEqual(decoder.feed(first[:boundary]) + decoder.feed(first[boundary:]), [example()])
            decoder.finish()
        decoder = FrameDecoder()
        self.assertEqual(decoder.feed((first+second)*40), [example(), example(2)]*40)
        decoder.finish()

    def test_corruption_truncation_limits_and_semantics_are_rejected(self):
        data = bytearray(encode_frame(example()))
        data[-10] ^= 8
        with self.assertRaisesRegex(ValueError, 'checksum'):
            decode_frame(data)
        decoder = FrameDecoder()
        decoder.feed(encode_frame(example())[:-1])
        with self.assertRaisesRegex(ValueError, 'Truncated'):
            decoder.finish()
        data = bytearray(encode_frame(example()))
        struct.pack_into('<H', data, 6, 65535)
        with self.assertRaisesRegex(ValueError, 'count'):
            decoder = FrameDecoder()
            decoder.feed(data)
        bad_hero = replace(example().entities[0], hp=1001)
        with self.assertRaisesRegex(ValueError, 'health'):
            encode_frame(replace(example(), entities=(bad_hero,)))
        unknown_cd = replace(example().entities[0], valid=7)
        with self.assertRaisesRegex(ValueError, 'Unknown cooldown'):
            encode_frame(replace(example(), entities=(unknown_cd,)))
        with self.assertRaisesRegex(ValueError, 'synthetic'):
            encode_frame(replace(example(), flags=0))

    def test_latest_slot_has_no_backlog_and_expires(self):
        slot = LatestState()
        self.assertIsNone(slot.get())
        slot.publish(example(1), 1000)
        slot.publish(example(2), 1000)
        self.assertEqual(slot.get().frame.sequence, 2)
        time.sleep(.002)
        self.assertIsNone(slot.get(max_local_age_ms=0))

    def test_real_tcp_fragmentation_pulls_and_stale_sequence(self):
        server = socket.socket()
        server.bind(('127.0.0.1', 0))
        server.listen(1)
        port = server.getsockname()[1]
        failures = []

        def serve():
            try:
                connection, _ = server.accept()
                with connection:
                    connection.settimeout(1)
                    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    for sequence in (1, 2, 2):
                        request = bytearray()
                        while len(request) < 4:
                            part = connection.recv(4-len(request))
                            if not part:
                                raise ConnectionError('Missing pull')
                            request.extend(part)
                        self.assertEqual(request, b'PULL')
                        payload = encode_frame(example(sequence))
                        for begin, end in ((0, 3), (3, 63), (63, 99), (99, len(payload))):
                            connection.sendall(payload[begin:end])
            except BaseException as exc:
                failures.append(exc)
            finally:
                server.close()

        worker = threading.Thread(target=serve)
        worker.start()
        try:
            with StateClient(port=port, allow_self_test=True) as client:
                self.assertEqual(client.pull()[0].sequence, 1)
                self.assertEqual(client.pull()[0].sequence, 2)
                with self.assertRaisesRegex(ValueError, 'stale'):
                    client.pull()
        finally:
            worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertEqual(failures, [])

    def test_capture_report_is_rtt_and_recording_is_decodable(self):
        class FakeClient:
            sequence = 0
            def pull(self):
                self.sequence += 1
                f = example(self.sequence)
                return f, encode_frame(f), 1000000
        output = io.BytesIO()
        report = capture(FakeClient(), duration=.02, hz=100, output=output)
        self.assertGreaterEqual(report['frames'], 1)
        self.assertEqual(report['request_to_full_frame_ms']['p95'], 1)
        self.assertFalse(report['real_game_validated'])
        decoder = FrameDecoder()
        self.assertEqual(len(decoder.feed(output.getvalue())), report['frames'])
        decoder.finish()


if __name__ == '__main__':
    unittest.main()
