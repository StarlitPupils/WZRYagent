"""Downstream HKS2 intake. Does not start collectors or issue game actions.

The producer/decoder owns field meanings. This module preserves its full decoded
snapshot, adds host-side observation history and records outstanding semantics.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import time

from . import game_stream
from .game_stream import GameClient, HEADER_SIZE, decode_frame, frame_size

ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, value: dict):
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)


def _key(entity: dict) -> tuple:
    # Native generations belong to a local source slot, not a game-wide actor.
    return (entity["kind"], entity["slot"], entity["id"], entity["local_slot_generation"])


class HKS2ObservationStore:
    def __init__(self, roster: dict, capacity=64):
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("Observation history capacity must be positive")
        self.history = deque(maxlen=capacity)
        self.roster = {(a["camp"], a["hero_id"]): a for a in roster["agents"]}
        if len(self.roster) != len(roster["agents"]):
            raise ValueError("Expected roster cannot contain duplicate hero/camp bindings")
        self.retired_sessions = set()

    def append(self, snapshot: dict) -> dict:
        if snapshot.get("protocol") not in ("HKS2", "HKS3", "HKS4", "HKS5"):
            raise ValueError("Expected decoded HKS2..HKS5 snapshot")
        before = self.history[-1]["snapshot"] if self.history else None
        same_session = before is not None and before["session_id"] == snapshot["session_id"]
        if snapshot["session_id"] in self.retired_sessions:
            raise ValueError("Snapshot belongs to a retired collector session")
        if same_session:
            if snapshot["protocol"] != before["protocol"]:
                raise ValueError("Wire protocol changed within collector session")
            if snapshot["source"] != before["source"]:
                raise ValueError("Source identity changed within collector session")
            if snapshot["sequence"] <= before["sequence"]:
                raise ValueError("Duplicate/out-of-order collector sequence")
            if snapshot["collector_start_guest_ns"] < before["collector_end_guest_ns"]:
                raise ValueError("Collector clock regressed within session")
            if snapshot.get("host_receive_perf_ns", 0) < before.get("host_receive_perf_ns", 0):
                raise ValueError("Host receive clock regressed")
        snapshot = deepcopy(snapshot)
        previous_keys = {_key(e) for e in before["entities"]} if same_session else set()
        keys = [_key(e) for e in snapshot["entities"]]
        annotations, present_roster = [], set()
        for entity in snapshot["entities"]:
            expected = self.roster.get((entity.get("camp"), entity.get("config_id"))) if entity["kind"] == "heroes" else None
            on_map_candidate = entity.get("placement_hint") == "world_coordinate_candidate"
            if expected and on_map_candidate:
                present_roster.add((expected["camp"], expected["hero_id"]))
            annotations.append({"kind": entity["kind"], "slot": entity["slot"], "id": entity["id"],
                                "local_slot_generation": entity["local_slot_generation"],
                                "expected_roster_slot": expected["slot_id"] if expected else None,
                                "expected_role_id": expected["role_id"] if expected else None,
                                "new_observation_lineage": _key(entity) not in previous_keys})
        missing = [a["slot_id"] for key, a in self.roster.items() if key not in present_roster]
        blockers = ["world_coordinate_transform_unverified"]
        heroes = [e for e in snapshot["entities"] if e["kind"] == "heroes"]
        if snapshot.get("match_clock_seconds") is None:
            blockers.append("match_clock_unknown")
        vision_field = "gameplay_visibility" if snapshot['protocol'] in ('HKS4','HKS5') else "visibility"
        if not heroes or any(e.get(vision_field) is None for e in heroes):
            blockers.append("hero_visibility_unknown")
        if not heroes or any(e.get("alive") is None for e in heroes):
            blockers.append("hero_alive_semantics_unknown")
        if any(cd.get("canonical_skill") is None for e in heroes for cd in e.get("cooldowns", [])):
            blockers.append("skill_slot_mapping_unknown")
        if missing:
            blockers.append("expected_roster_not_on_map")
        if any(g["status"] in ("read_failed", "changed_during_read", "bounds_rejected") for g in snapshot["groups"]):
            blockers.append("source_group_read_problem")
        if any(e.get("issues", 0) for e in snapshot["entities"]):
            blockers.append("source_entity_read_problem")
        if len(set(keys)) != len(keys):
            blockers.append("duplicate_observation_lineage")
        if before is not None and not same_session:
            self.retired_sessions.add(before["session_id"])
            self.history.clear()
        record = {"type": "hks2_observation", "schema_version": 1, "snapshot": snapshot,
                  "entity_annotations": annotations,
                  "quality": {"policy_ready": False, "stage": "observation_intake_only",
                              "semantic_blockers": blockers, "expected_roster_missing": missing,
                              "entity_counts": dict(Counter(e["kind"] for e in snapshot["entities"])),
                              "hero_placement_counts": dict(Counter(e["placement_hint"] for e in heroes)),
                              "group_status": {g["kind"]: g["status"] for g in snapshot["groups"]},
                              "sequence_gap": max(0, snapshot["sequence"]-before["sequence"]-1) if same_session else 0,
                              "session_changed": before is not None and not same_session,
                              "observation_lineages_added": len(set(keys)-previous_keys),
                              "observation_lineages_removed": len(previous_keys-set(keys)),
                              "source_update_age_ms": None, "unique_game_tick_count": None}}
        self.history.append(record)
        return record


def replay_packets(path: Path):
    """Validate archived wire packets with the producer-owned decoder."""
    with path.open("rb") as stream:
        while True:
            header = stream.read(HEADER_SIZE)
            if not header:
                return
            size = frame_size(header)
            body = stream.read(size-HEADER_SIZE)
            yield decode_frame(header+body)


def _distribution(values):
    if not values:
        return None
    values = sorted(values)
    return {name: values[round((len(values)-1)*fraction)]
            for name, fraction in (("p50", .5), ("p95", .95), ("p99", .99), ("max", 1))}


def capture_observations(config: dict, output: Path, *, seconds=5.0, hz=20.0) -> dict:
    if not math.isfinite(seconds) or not 0 < seconds <= 3600 or not math.isfinite(hz) or not 0 < hz <= 240:
        raise ValueError("Capture requires 0<seconds<=3600 and 0<hz<=240")
    if config["host"] != "127.0.0.1" or type(config["port"]) is not int or not 1 <= config["port"] <= 65535:
        raise ValueError("Expected explicit local HKS2 endpoint")
    roster_path = Path(config["roster_path"])
    if not roster_path.is_absolute():
        roster_path = ROOT/roster_path
    roster_bytes = roster_path.read_bytes()
    store = HKS2ObservationStore(json.loads(roster_bytes), config.get("history_capacity", 64))
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    decoder_bytes = Path(game_stream.__file__).read_bytes()
    (output/"decoder.py").write_bytes(decoder_bytes)
    catalog = game_stream.semantic_catalog() if hasattr(game_stream, "semantic_catalog") else {}
    _write_json(output/"game_semantics.json", catalog)
    _write_json(output/"metadata.json", {"config": config, "roster_sha256": hashlib.sha256(roster_bytes).hexdigest(),
                                      "producer_lifecycle_changed": False, "automatic_actions": False,
                                      "decoder_sha256": hashlib.sha256(decoder_bytes).hexdigest(),
                                      "semantic_catalog_sha256": hashlib.sha256((output/"game_semantics.json").read_bytes()).hexdigest(),
                                      "note": "App version and Android path are deployment declarations, not HKS2 wire fields."})
    count = 0
    group_statuses, blocker_counts = Counter(), Counter()
    rtts, collections = [], []
    sessions = set()
    protocols = set()
    latest = None
    started = time.perf_counter()
    status, failure = "completed", None
    try:
        with GameClient(config["host"], config["port"], timeout=config.get("timeout_s", 3)) as client, \
                (output/"frames.hks2").open("xb") as wire, (output/"observations.jsonl").open("x", encoding="utf-8") as journal:
            deadline = started+seconds
            next_pull = started
            while time.perf_counter() < deadline:
                snapshot, raw = client.pull()
                latest = store.append(snapshot)
                wire.write(raw)
                journal.write(json.dumps(latest, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n")
                count += 1
                sessions.add(snapshot["session_id"])
                protocols.add(snapshot["protocol"])
                rtts.append(snapshot["request_round_trip_ms"])
                collections.append(snapshot["collector_ms"])
                blocker_counts.update(latest["quality"]["semantic_blockers"])
                group_statuses.update(f"{g['kind']}:{g['status']}" for g in snapshot["groups"])
                next_pull += 1/hz
                now = time.perf_counter()
                if next_pull < now:
                    next_pull = now
                pause = min(next_pull, deadline)-now
                if pause > 0:
                    time.sleep(pause)
    except BaseException as exc:
        status = "interrupted"
        failure = exc
    elapsed = time.perf_counter()-started
    report = {"status": status, "frames": count, "elapsed_s": elapsed, "pull_hz": count/elapsed,
              "sessions_seen": len(sessions), "protocols_seen": sorted(protocols), "request_round_trip_ms": _distribution(rtts),
              "native_collection_ms": _distribution(collections), "group_status_counts": dict(group_statuses),
              "semantic_blocker_counts": dict(blocker_counts), "latest_quality": latest["quality"] if latest else None,
              "policy_ready": False, "producer_restarted": False, "automatic_actions": False,
              "source_game_update_age_ms": None, "error": str(failure) if failure else None}
    if latest is not None:
        _write_json(output/"latest.json", latest)
    _write_json(output/"report.json", report)
    if failure is not None:
        raise failure
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/hks2_ingest.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--hz", type=float, default=20)
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        print(json.dumps(capture_observations(config, args.output, seconds=args.seconds, hz=args.hz), ensure_ascii=False, indent=2))
    except (ValueError, OSError, ConnectionError) as exc:
        parser.exit(1, f"HKS2 intake: {exc}\n")


if __name__ == "__main__":
    main()
