"""HKS1 binary telemetry and local emulator client; standard library only.

Run: python -m hok_ai.state_stream capture --help
The Android collector sends a complete snapshot in response to each PULL.
This transport carries observations, never a validated contracts.GameFrame.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import socket
import statistics
import struct
import threading
import time
from typing import BinaryIO
import zlib

HEADER = struct.Struct("<4sBBHIIQQQQIIII")
ENTITY = struct.Struct("<QHBBII3iII5i5iIII4B")
MAX_ENTITIES = 32
MAX_FRAME = HEADER.size + MAX_ENTITIES * ENTITY.size
IDENTITY_VALID, POSITION_VALID, HEALTH_VALID = 1, 2, 4
TEST_FRAME, LAYOUT_UNVERIFIED = 1, 2
KNOWN_VALID_BITS = 7 | sum(1 << (8+i) for i in range(5))


@dataclass(frozen=True)
class EntityState:
    identity: int
    hero_id: int
    camp: int
    role: int = 0
    valid: int = 0
    issues: int = 0
    xyz: tuple[int, int, int] = (0, 0, 0)
    hp: int = 0
    max_hp: int = 0
    cooldown_seconds: tuple[int, ...] = (-1,)*5
    raw_cooldown_seconds: tuple[int, ...] = (-1,)*5
    position_status: int = 0
    source_status: int = 0
    health_source: int = 0

    def observation(self) -> dict:
        """Mask invalid fields, rather than presenting zero as real game data."""
        identity_valid = bool(self.valid & IDENTITY_VALID)
        return {
            "identity_token": f"{self.identity:016x}",
            "hero_id": self.hero_id if identity_valid else None,
            "camp": self.camp if identity_valid else None,
            "xyz": self.xyz if self.valid & POSITION_VALID else None,
            "hp": self.hp if self.valid & HEALTH_VALID else None,
            "max_hp": self.max_hp if self.valid & HEALTH_VALID else None,
            "cooldown_slots_seconds": [v if self.valid & (1 << (8+i)) else None
                                       for i, v in enumerate(self.cooldown_seconds)],
            "raw_cooldown_slots_seconds": [v if v >= 0 else None for v in self.raw_cooldown_seconds],
            "valid_mask": self.valid, "issue_mask": self.issues,
            "position_status": self.position_status, "source_status": self.source_status,
            "health_source": self.health_source,
            "visibility": None, "buffs": None, "control_effects": None,
        }


@dataclass(frozen=True)
class StateFrame:
    kind: int
    source_id: int
    flags: int
    session_id: int
    sequence: int
    collector_monotonic_ns: int
    source_tick: int
    read_us: int
    source_generation: int
    entities: tuple[EntityState, ...]

    @property
    def is_test(self) -> bool:
        return self.kind == 3 or bool(self.flags & TEST_FRAME)

    def observation(self) -> dict:
        return {
            "type": "tool_observation", "source_format": "HKS1",
            "source_id": self.source_id, "session_id": f"{self.session_id:016x}",
            "sequence": self.sequence, "collector_monotonic_ns": self.collector_monotonic_ns,
            "source_tick": self.source_tick or None, "read_us": self.read_us,
            "source_generation": self.source_generation, "flags": self.flags,
            "synthetic": self.is_test, "control_ready": False,
            "coordinate_space": "tool_world_unverified", "source_age_ms": None,
            "heroes": [entity.observation() for entity in self.entities],
        }


def _header(data: bytes | bytearray) -> tuple:
    if len(data) < HEADER.size:
        raise ValueError("Truncated HKS1 header")
    fields = HEADER.unpack_from(data)
    magic, version, kind, count = fields[:4]
    if magic != b"HKS1" or version != 1 or kind not in (1, 3):
        raise ValueError("Unknown HKS1 format/version/source kind")
    if not 1 <= count <= MAX_ENTITIES or fields[-2] != 0:
        raise ValueError("Invalid HKS1 count or reserved header")
    if fields[5] & ~(TEST_FRAME | LAYOUT_UNVERIFIED):
        raise ValueError("Unknown HKS1 frame flags")
    if (kind == 3) != bool(fields[5] & TEST_FRAME):
        raise ValueError("Inconsistent synthetic source flag")
    return fields


def encode_frame(frame: StateFrame) -> bytes:
    rows = bytearray()
    for e in frame.entities:
        if len(e.xyz) != 3 or len(e.cooldown_seconds) != 5 or len(e.raw_cooldown_seconds) != 5:
            raise ValueError("Invalid entity vector length")
        rows.extend(ENTITY.pack(e.identity, e.hero_id, e.camp, e.role, e.valid, e.issues,
                                *e.xyz, e.hp, e.max_hp, *e.cooldown_seconds, *e.raw_cooldown_seconds,
                                e.position_status, e.source_status, e.health_source, 0, 0, 0, 0))
    data = bytearray(HEADER.pack(b"HKS1", 1, frame.kind, len(frame.entities), frame.source_id,
                                frame.flags, frame.session_id, frame.sequence, frame.collector_monotonic_ns,
                                frame.source_tick, frame.read_us, frame.source_generation, 0, 0)) + rows
    struct.pack_into("<I", data, 60, zlib.crc32(data))
    decode_frame(data)  # One validation path for both external and Python producers.
    return bytes(data)


def decode_frame(data: bytes | bytearray) -> StateFrame:
    h = _header(data)
    if len(data) != HEADER.size + h[3]*ENTITY.size:
        raise ValueError("Invalid HKS1 frame length")
    crc = zlib.crc32(data[:60])
    crc = zlib.crc32(b"\0\0\0\0", crc)
    crc = zlib.crc32(data[64:], crc)
    if crc != h[-1]:
        raise ValueError("HKS1 checksum mismatch")
    entities, identities = [], set()
    for i in range(h[3]):
        v = ENTITY.unpack_from(data, HEADER.size + i*ENTITY.size)
        e = EntityState(v[0], v[1], v[2], v[3], v[4], v[5], tuple(v[6:9]), v[9], v[10],
                        tuple(v[11:16]), tuple(v[16:21]), v[21], v[22], v[23])
        if not e.identity or e.identity in identities or any(v[24:]) or e.role != 0:
            raise ValueError("Invalid HKS1 identity/role/reserved bytes")
        if e.valid & ~KNOWN_VALID_BITS:
            raise ValueError("Unknown HKS1 valid bits")
        if e.valid & IDENTITY_VALID and (not 1 <= e.hero_id <= 649 or e.camp not in (1, 2)):
            raise ValueError("Invalid HKS1 hero identity")
        if e.valid & ~IDENTITY_VALID and not e.valid & IDENTITY_VALID:
            raise ValueError("State fields require a valid hero identity")
        if e.valid & HEALTH_VALID and not (0 < e.max_hp and 0 <= e.hp <= e.max_hp):
            raise ValueError("Invalid HKS1 health")
        for j, value in enumerate(e.cooldown_seconds):
            if e.valid & (1 << (8+j)):
                if not 0 <= value <= 3600:
                    raise ValueError("Invalid confirmed cooldown")
            elif value != -1:
                raise ValueError("Unknown cooldown must use -1")
        if any(not -1 <= value <= 3600 for value in e.raw_cooldown_seconds):
            raise ValueError("Invalid raw cooldown")
        identities.add(e.identity)
        entities.append(e)
    return StateFrame(h[2], h[4], h[5], h[6], h[7], h[8], h[9], h[10], h[11], tuple(entities))


class FrameDecoder:
    """Bounded incremental framing, with no wait for the next frame or EOF."""

    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data: bytes) -> list[StateFrame]:
        frames = []
        # Accept coalesced frames without creating an unbounded pending buffer.
        view = memoryview(data)
        while view:
            take = min(len(view), MAX_FRAME - len(self.buffer))
            self.buffer.extend(view[:take])
            view = view[take:]
            while len(self.buffer) >= HEADER.size:
                h = _header(self.buffer)
                size = HEADER.size + h[3]*ENTITY.size
                if len(self.buffer) < size:
                    break
                frames.append(decode_frame(self.buffer[:size]))
                del self.buffer[:size]
            if len(self.buffer) >= MAX_FRAME:
                raise ValueError("HKS1 buffer exceeded maximum frame size")
        return frames

    def finish(self) -> None:
        if self.buffer:
            raise ValueError("Truncated HKS1 stream")


def _receive_exact(sock: socket.socket, length: int) -> bytes:
    output = bytearray(length)
    view = memoryview(output)
    while view:
        n = sock.recv_into(view)
        if not n:
            raise ConnectionError("Collector disconnected in the middle of a frame")
        view = view[n:]
    return bytes(output)


class StateClient:
    """One persistent TCP connection. Pulls sample on demand and avoid a backlog."""

    def __init__(self, host="127.0.0.1", port=18767, *, timeout=2, allow_self_test=False):
        if host not in ("127.0.0.1", "localhost", "::1") or not 1 <= port <= 65535:
            raise ValueError("Use a local ADB-forwarded endpoint")
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.allow_self_test = allow_self_test
        self.last_session = self.last_sequence = None
        self._lock = threading.Lock()

    def pull(self) -> tuple[StateFrame, bytes, int]:
        with self._lock:
            started = time.perf_counter_ns()
            self.sock.sendall(b"PULL")
            header = _receive_exact(self.sock, HEADER.size)
            h = _header(header)
            payload = header + _receive_exact(self.sock, h[3]*ENTITY.size)
            ended = time.perf_counter_ns()
            frame = decode_frame(payload)
            if frame.is_test and not self.allow_self_test:
                raise ValueError("Self-test data rejected; pass allow_self_test=True only for transport tests")
            if self.last_session == frame.session_id and frame.sequence <= self.last_sequence:
                raise ValueError("Duplicate or stale HKS1 sequence")
            self.last_session, self.last_sequence = frame.session_id, frame.sequence
            return frame, payload, ended-started

    def close(self):
        self.sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


@dataclass(frozen=True)
class ReceivedState:
    frame: StateFrame
    received_ns: int
    round_trip_ns: int

    @property
    def local_age_ms(self) -> float:
        return (time.perf_counter_ns() - self.received_ns)/1e6


class LatestState:
    """An overwrite-only slot for a consuming application; no historical queue."""

    def __init__(self):
        self._lock = threading.Lock()
        self._value: ReceivedState | None = None

    def publish(self, frame: StateFrame, round_trip_ns: int):
        with self._lock:
            self._value = ReceivedState(frame, time.perf_counter_ns(), round_trip_ns)

    def get(self, *, max_local_age_ms=100.0) -> ReceivedState | None:
        if not math.isfinite(max_local_age_ms) or max_local_age_ms < 0:
            raise ValueError("Invalid local age limit")
        with self._lock:
            return self._value if self._value and self._value.local_age_ms <= max_local_age_ms else None


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered)-1, max(0, math.ceil(q*len(ordered))-1))]


def capture(client: StateClient, *, duration: float, hz: float, output: BinaryIO | None = None,
            latest: LatestState | None = None, latest_json: Path | None = None) -> dict:
    if not math.isfinite(duration) or not .01 <= duration <= 3600 or not math.isfinite(hz) or not 1 <= hz <= 1000:
        raise ValueError("Use duration 0.01..3600 seconds and rate 1..1000 Hz")
    deadline, samples, reads, sizes, start = 0., [], [], [], time.perf_counter()
    last_frame = None
    while time.perf_counter()-start < duration:
        frame, payload, elapsed = client.pull()
        received = time.perf_counter()
        samples.append(elapsed/1e6)
        reads.append(frame.read_us/1000)
        sizes.append(len(payload))
        last_frame = frame
        if latest:
            latest.publish(frame, elapsed)
        if output:
            output.write(payload)  # Buffered recording, no per-frame fsync/JSON overhead.
        deadline = max(deadline+1/hz, received-start)
        delay = start+deadline-time.perf_counter()
        if delay > 0:
            time.sleep(delay)
    elapsed_s = time.perf_counter()-start
    if not samples or last_frame is None:
        raise RuntimeError("No HKS1 frames received")
    if latest_json:
        latest_json.parent.mkdir(parents=True, exist_ok=True)
        latest_json.write_text(json.dumps(last_frame.observation(), ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "schema": 1, "transport": "persistent_tcp_pull", "frames": len(samples),
        "elapsed_s": elapsed_s, "achieved_hz": len(samples)/elapsed_s, "requested_hz": hz,
        "frame_bytes_min": min(sizes), "frame_bytes_max": max(sizes),
        "request_to_full_frame_ms": {"min": min(samples), "median": statistics.median(samples),
                                     "p95": _percentile(samples, .95), "p99": _percentile(samples, .99), "max": max(samples)},
        "collector_read_ms": {"median": statistics.median(reads), "p95": _percentile(reads, .95)},
        "synthetic": last_frame.is_test, "real_game_validated": False,
        "clock_note": "RTT includes request, collector read and return; Android and Windows clocks are not subtracted.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    receive = commands.add_parser("capture", help="Receive HKS1 from a running native collector")
    receive.add_argument("--port", type=int, default=18767)
    receive.add_argument("--hz", type=float, default=120)
    receive.add_argument("--duration", type=float, default=10)
    receive.add_argument("--output", type=Path, help="Optional concatenated HKS1 recording")
    receive.add_argument("--report", type=Path)
    receive.add_argument("--latest-json", type=Path, help="Write the final observation after capture")
    receive.add_argument("--allow-self-test", action="store_true")
    decode = commands.add_parser("decode", help="Decode a binary recording to JSONL offline")
    decode.add_argument("input", type=Path)
    decode.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "capture":
        with StateClient(port=args.port, allow_self_test=args.allow_self_test) as client:
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open("wb") as output:
                    report = capture(client, duration=args.duration, hz=args.hz, output=output, latest_json=args.latest_json)
            else:
                report = capture(client, duration=args.duration, hz=args.hz, latest_json=args.latest_json)
        result = json.dumps(report, ensure_ascii=False, indent=2)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(result+"\n", encoding="utf-8")
        print(result)
    elif args.command == "decode":
        if args.input.resolve() == args.output.resolve():
            raise ValueError("Input and output must differ")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        decoder = FrameDecoder()
        with args.input.open("rb") as source, args.output.open("w", encoding="utf-8") as output:
            while chunk := source.read(65536):
                for frame in decoder.feed(chunk):
                    output.write(json.dumps(frame.observation(), ensure_ascii=False)+"\n")
            decoder.finish()


if __name__ == "__main__":
    main()
