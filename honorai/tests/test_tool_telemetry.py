from __future__ import annotations

import json
from pathlib import Path
import tempfile
import socket
import threading
import time
import unittest

from hok_ai.tool_telemetry import GameDataFramer, ToolRecorder, decode_tool_payload, listen_tool


class ToolTelemetryTests(unittest.TestCase):
    def packet(self, value=1):
        return ("gameData"+",".join([str(value)]*11)+"==[==][==]2,3---4,5---6").encode()

    def test_tcp_split_and_coalesced_messages_preserve_exact_packets(self):
        a, b = self.packet(), self.packet(2)
        framer = GameDataFramer()
        self.assertEqual(framer.feed(a[:3]), [])
        self.assertEqual(framer.feed(a[3:]+b[:5]), [])
        self.assertEqual(framer.feed(b[5:]), [a])
        self.assertEqual(framer.feed(b"", eof=True), [b])

    def test_game_data_fields_are_kept_unmapped_until_verified(self):
        event = decode_tool_payload(self.packet(), 7)[0]
        self.assertEqual(event["hero_records_unmapped"], [[1]*11])
        self.assertFalse(event["control_ready"])
        self.assertIsNone(event["source_age_ms"])
        with self.assertRaises(ValueError):
            decode_tool_payload(b"gameData1,2==[==][==]", 0)

    def test_skill_diagnostics_cannot_be_misrepresented_as_game_frame(self):
        document = dict(enabled=1, replay=0, ready=1, enemies=5, frames=100, skills=[])
        event = decode_tool_payload(json.dumps(document).encode(), 0)[0]
        self.assertEqual(event["type"], "tool_diagnostic")
        self.assertNotIn("heroes", event)
        self.assertFalse(event["control_ready"])

    def test_completed_frames_preserve_source_time_and_hide_raw_actor_address(self):
        hero = dict(actor="0xabcdef", id=166, camp=1, hp=800, max=1000, xyz=[100, 0, -300], status=3, position=1)
        document = dict(schema=1, kind="completed_draw_frames", entries=[dict(ms=1234, generation=2, self=hero, heroes=[hero])])
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)/"observations.jsonl"
            collector = ToolRecorder(output, 0)
            try:
                payload = json.dumps(document).encode()
                collector.receive(payload)
                collector.receive(payload)
                changed_container = {**document, "bucket_ms": 250}
                collector.receive(json.dumps(changed_container).encode())
                self.assertEqual(collector.stats()["unique_events"], 1)
                self.assertEqual(collector.stats()["duplicate_payloads"], 1)
            finally:
                collector.close()
            event = json.loads(output.read_text(encoding="utf-8").splitlines()[1])
            self.assertEqual(event["source_timestamp_ms"], 1234)
            self.assertEqual(len(event["heroes"]), 1)
            self.assertEqual(event["heroes"][0]["xyz"][2], -300)
            self.assertNotIn("0xabcdef", output.read_text(encoding="utf-8"))

    def test_nonfinite_and_incomplete_exports_are_rejected(self):
        with self.assertRaises(ValueError):
            decode_tool_payload(b'{"enabled":1,"replay":0,"ready":1,"enemies":5,"frames":NaN,"skills":[]}', 0)
        with self.assertRaises(ValueError):
            decode_tool_payload(b'{"schema":1,"kind":"completed_draw_frames","entries":[{"heroes":["bad"]}]}', 0)

    def test_tcp_listener_receives_fragmented_and_coalesced_frames(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)/"tcp.jsonl"
            result, ports = [], []
            ready = threading.Event()
            def on_ready(port):
                ports.append(port)
                ready.set()
            worker = threading.Thread(target=lambda: result.append(listen_tool("tcp", 0, output, duration_s=1, ready=on_ready)), daemon=True)
            worker.start()
            try:
                self.assertTrue(ready.wait(1))
                with socket.create_connection(("127.0.0.1", ports[0]), timeout=1) as connection:
                    a, b = self.packet(), self.packet(2)
                    connection.sendall(a[:5])
                    connection.sendall(a[5:]+b)
            finally:
                worker.join(timeout=2)
            self.assertFalse(worker.is_alive())
            self.assertEqual(result[0]["unique_events"], 2)

    def test_udp_listener_deduplicates_repeated_datagrams(self):
        with tempfile.TemporaryDirectory() as temp:
            result, ports = [], []
            ready = threading.Event()
            def on_ready(port):
                ports.append(port)
                ready.set()
            worker = threading.Thread(target=lambda: result.append(listen_tool("udp", 0, Path(temp)/"udp.jsonl", duration_s=0.5, ready=on_ready)), daemon=True)
            worker.start()
            try:
                self.assertTrue(ready.wait(1))
                with socket.socket(type=socket.SOCK_DGRAM) as sender:
                    for _ in range(10):
                        sender.sendto(self.packet(), ("127.0.0.1", ports[0]))
                        time.sleep(0.02)
            finally:
                worker.join(timeout=2)
            self.assertFalse(worker.is_alive())
            self.assertEqual(result[0]["unique_events"], 1)
            self.assertGreater(result[0]["duplicate_payloads"], 0)


if __name__ == "__main__":
    unittest.main()
