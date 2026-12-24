from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import socket
import time

from .mumu import MuMuClient
from .storage import Recorder

MAX_TOOL_PAYLOAD = 2*1024*1024
GAME_DATA_PREFIX = b"gameData"


class GameDataFramer:
    """Handle split/coalesced TCP writes without treating recv() as a frame."""

    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data: bytes, *, eof=False) -> list[bytes]:
        self.buffer.extend(data)
        if len(self.buffer) > MAX_TOOL_PAYLOAD:
            self.buffer.clear()
            raise ValueError("Tool stream exceeded bounded frame size")
        if self.buffer and not GAME_DATA_PREFIX.startswith(self.buffer[:len(GAME_DATA_PREFIX)]):
            raise ValueError("Expected gameData prefix")
        frames = []
        while True:
            boundary = self.buffer.find(GAME_DATA_PREFIX, len(GAME_DATA_PREFIX))
            if boundary < 0:
                break
            frames.append(bytes(self.buffer[:boundary]))
            del self.buffer[:boundary]
        if eof and self.buffer:
            if not self.buffer.startswith(GAME_DATA_PREFIX):
                raise ValueError("Incomplete gameData prefix at end of stream")
            frames.append(bytes(self.buffer))
            self.buffer.clear()
        return frames


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Tool record contains a non-finite/non-numeric field")
    return value


def decode_completed_frames(document: dict, vm_index: int) -> list[dict]:
    if document.get("schema") != 1 or document.get("kind") != "completed_draw_frames":
        raise ValueError("Not a recognized completed_draw_frames export")
    entries = document["entries"]
    if not isinstance(entries, list) or len(entries) > 160:
        raise ValueError("Invalid diagnostic history length")
    result = []
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("heroes", []), list):
            raise ValueError("Invalid completed frame object")
        heroes = {}
        issues = []
        rows = [entry["self"]] if isinstance(entry.get("self"), dict) else []
        rows += entry.get("heroes", [])
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Diagnostic hero must be an object")
            hero_id, camp = row.get("id", 0), row.get("camp", 0)
            if not hero_id and not camp:
                continue  # Fixed diagnostic arrays contain unused zero slots.
            if type(hero_id) is not int or not 1 <= hero_id < 8192 or type(camp) is not int or camp not in (1, 2):
                raise ValueError("Invalid diagnostic hero identity")
            xyz = row["xyz"]
            if len(xyz) != 3:
                raise ValueError("Expected three tool coordinates")
            xyz = [_number(v) for v in xyz]
            hp, maximum = _number(row["hp"]), _number(row["max"])
            if not 0 <= hp <= maximum or maximum <= 0:
                raise ValueError("Invalid diagnostic HP")
            actor = str(row.get("actor", ""))
            if not actor or actor in ("0x0", "0"):
                raise ValueError("Missing diagnostic actor identity")
            entity = {"hero_id": hero_id, "camp": camp, "xyz": xyz, "hp": hp, "max_hp": maximum,
                      "identity_token": hashlib.sha256(actor.encode()).hexdigest()[:24],
                      "source_status": row.get("status"), "position_status": row.get("position"),
                      "failure": row.get("failure"), "health_source": row.get("health_source")}
            key = (camp, hero_id)
            if key in heroes and heroes[key] != entity:
                issues.append(f"Conflicting duplicate hero {camp}:{hero_id}")
            else:
                heroes[key] = entity
        result.append({"type": "tool_observation", "source_format": "completed_draw_frames-v1",
                       "source_vm_index": vm_index, "source_timestamp_ms": entry.get("ms"),
                       "source_generation": entry.get("generation"), "source_age_ms": None,
                       "heroes": list(heroes.values()), "coordinate_space": "tool_world_unverified",
                       "missing_semantics": ["clock_alignment", "coordinate_transform", "visibility", "skill_slot_mapping"],
                       "issues": issues, "control_ready": False})
    return result


def decode_tool_payload(data: bytes, vm_index: int) -> list[dict]:
    if len(data) > MAX_TOOL_PAYLOAD:
        raise ValueError("Tool payload too large")
    text = data.decode("utf-8-sig")
    if text.startswith("gameData"):
        body = text[len("gameData"):]
        if "[==][==]" not in body:
            raise ValueError("Incomplete gameData envelope")
        hero_section, rest = body.split("[==][==]", 1)
        records = []
        for row in hero_section.split("=="):
            if not row:
                continue
            fields = row.split(",")
            if len(fields) != 11 or not all(re.fullmatch(r"[+-]?\d{1,12}", v) for v in fields):
                raise ValueError("Invalid eleven-integer gameData record")
            records.append([int(v) for v in fields])
        return [{"type": "tool_observation", "source_format": "gameData-unmapped-v1", "source_vm_index": vm_index,
                 "hero_records_unmapped": records, "other_sections_unmapped": rest.split("---"),
                 "source_age_ms": None, "control_ready": False,
                 "missing_semantics": ["eleven_field_mapping", "clock_alignment", "visibility", "world_coordinates"]}]
    def reject_constant(value):
        raise ValueError(f"Non-finite JSON constant {value}")
    document = json.loads(text, parse_constant=reject_constant)
    if not isinstance(document, dict):
        raise ValueError("Tool JSON root must be an object")
    if document.get("kind") == "completed_draw_frames":
        return decode_completed_frames(document, vm_index)
    if all(k in document for k in ("enabled", "replay", "ready", "enemies", "frames", "skills")):
        return [{"type": "tool_diagnostic", "source_format": "skill_snap-v1", "source_vm_index": vm_index,
                 "frames": document["frames"], "skills_count": len(document["skills"]), "control_ready": False,
                 "reason": "Skill-snap diagnostic is not a complete game-state export"}]
    raise ValueError("Unrecognized tool JSON; a verified export mapping is required")


class ToolRecorder:
    def __init__(self, output: Path, vm_index: int):
        self.recorder = Recorder(output, {"mode": "readonly-tool-ingress", "source_vm_index": vm_index})
        self.vm_index = vm_index
        self.seen: set[str] = set()
        self.seen_events: set[str] = set()
        self.events = 0
        self.accepted = self.duplicates = self.rejected = 0

    def receive(self, payload: bytes):
        digest = hashlib.sha256(payload).hexdigest()
        if digest in self.seen:
            self.duplicates += 1
            return
        try:
            observations = decode_tool_payload(payload, self.vm_index)
        except (ValueError, KeyError, TypeError) as exc:
            self.rejected += 1
            self.recorder.write({"type": "rejected_payload", "payload_hash": digest, "reason": str(exc)})
            raise
        if len(self.seen) >= 2048:
            self.seen.clear()
        self.seen.add(digest)
        received_ns = time.monotonic_ns()
        for observation in observations:
            event_hash = hashlib.sha256(json.dumps(observation, sort_keys=True).encode()).hexdigest()
            if event_hash in self.seen_events:
                continue
            if len(self.seen_events) >= 8192:
                self.seen_events.clear()
            self.seen_events.add(event_hash)
            self.recorder.write({**observation, "received_ns": received_ns, "payload_hash": digest})
            self.events += 1
        self.accepted += 1

    def close(self):
        self.recorder.close()

    def stats(self):
        return {"accepted_payloads": self.accepted, "duplicate_payloads": self.duplicates,
                "rejected_payloads": self.rejected, "unique_events": self.events, "game_control_ready": False}


def collect_tool_file(client: MuMuClient, vm_index: int, remote_path: str, output: Path,
                      duration_s=10.0, interval_s=0.5):
    if duration_s <= 0 or interval_s < 0.05:
        raise ValueError("Positive duration and interval>=50 ms required")
    if not re.fullmatch(r"/(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.json", remote_path) or ".." in remote_path.split("/"):
        raise ValueError("Expected an absolute Android JSON export path")
    serial = client.instance(vm_index).serial
    client.run(client.adb, "connect", serial)
    recorder = ToolRecorder(output, vm_index)
    try:
        end = time.monotonic()+duration_s
        while time.monotonic() < end:
            # head bounds transfer size; no reading game memory or changing tool state.
            payload = client.run(client.adb, "-s", serial, "exec-out", "head", "-c", str(MAX_TOOL_PAYLOAD+1), remote_path)
            try:
                recorder.receive(payload)
            except (ValueError, KeyError, TypeError):
                pass  # Torn writes are quarantined; never become valid observations.
            time.sleep(min(interval_s, max(0, end-time.monotonic())))
        return recorder.stats()
    finally:
        recorder.close()


def listen_tool(transport: str, port: int, output: Path, vm_index=0, duration_s=10, ready=None):
    if transport not in ("tcp", "udp") or not 0 <= port <= 65535 or duration_s <= 0:
        raise ValueError("Invalid tool listener configuration")
    recorder = ToolRecorder(output, vm_index)
    end = time.monotonic()+duration_s
    kind = socket.SOCK_STREAM if transport == "tcp" else socket.SOCK_DGRAM
    try:
        with socket.socket(socket.AF_INET, kind) as listener:
            listener.bind(("127.0.0.1", port))
            listener.settimeout(min(0.5, duration_s))
            if transport == "tcp":
                listener.listen(1)
            if ready is not None:
                ready(listener.getsockname()[1])
            while time.monotonic() < end:
                try:
                    if transport == "udp":
                        packet, _ = listener.recvfrom(65535)
                        recorder.receive(packet)
                    else:
                        connection, _ = listener.accept()
                        with connection:
                            connection.settimeout(0.5)
                            framer = GameDataFramer()
                            while time.monotonic() < end:
                                try:
                                    chunk = connection.recv(65536)
                                except socket.timeout:
                                    continue
                                for packet in framer.feed(chunk, eof=not chunk):
                                    recorder.receive(packet)
                                if not chunk:
                                    break
                except socket.timeout:
                    continue
                except (ValueError, KeyError, TypeError):
                    continue  # Malformed clients cannot stop the local receiver.
        return recorder.stats()
    finally:
        recorder.close()
