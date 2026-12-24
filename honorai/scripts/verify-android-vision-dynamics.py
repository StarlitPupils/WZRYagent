"""Re-decode and verify a capture-android-vision-dynamics recording."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hok_ai.core_stream import decode_frame, frame_size
from hok_ai.visibility_dynamics import analyze_visibility_series


def actor_record(actor):
    return {
        "game_object_id": actor["game_object_id"],
        "core_sequence": actor["core_sequence"],
        "config_id": actor["config_id"],
        "camp": actor["camp"],
        "status": actor["status"],
        "observed_guest_ns": actor["observed_guest_ns"],
        "camp_visibility": actor["camp_visibility"],
        "ordinary_camp_rules_resolved": actor["ordinary_camp_rules_resolved"],
        "neutral_viewer_rule_resolved": actor["neutral_viewer_rule_resolved"],
        "scene_geometry_in_neutral_helper": actor[
            "scene_geometry_in_neutral_helper"],
    }


def verify(source):
    summary = json.loads(
        (source / "summary.json").read_text(encoding="utf-8"))
    samples = [
        json.loads(line)
        for line in (source / "fast-samples.jsonl").read_text(
            encoding="utf-8").splitlines()
        if line
    ]
    raw = (source / "fast-frames.hkv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != summary["raw_stream"]["sha256"]:
        raise ValueError("Raw stream hash differs from summary")
    raw_info = summary["raw_stream"]["frames"]
    if len(samples) != len(raw_info):
        raise ValueError("Fast sample and raw frame counts differ")
    if summary["fast_frames"] != len(samples):
        raise ValueError("Summary fast frame count differs")

    previous_end = 0
    for sample, info in zip(samples, raw_info):
        if (info["sample_index"] != sample["sample_index"] or
                info["offset"] != previous_end):
            raise ValueError("Raw frame offsets or sample indexes differ")
        frame_raw = raw[info["offset"]:info["offset"] + info["length"]]
        if len(frame_raw) != info["length"]:
            raise ValueError("Raw frame is truncated")
        if frame_size(frame_raw[:96]) != len(frame_raw):
            raise ValueError("Raw frame declared size differs")
        frame = decode_frame(frame_raw)
        if frame["protocol"] != "HKV3":
            raise ValueError("Raw stream contains a non-HKV3 frame")
        if (frame["session_id"] != sample["session_id"] or
                frame["sequence"] != sample["sequence"] or
                frame["collector_start_guest_ns"] !=
                sample["collector_start_guest_ns"] or
                frame["collector_end_guest_ns"] !=
                sample["collector_end_guest_ns"]):
            raise ValueError("Decoded frame header differs from sample")
        if [actor_record(actor) for actor in frame["actors"]] != sample["actors"]:
            raise ValueError("Decoded actor/visibility records differ from sample")
        previous_end = info["offset"] + info["length"]
    if previous_end != len(raw):
        raise ValueError("Raw stream has trailing or unreferenced bytes")

    analysis = analyze_visibility_series(samples)
    if analysis != summary["fast_series"]:
        raise ValueError("Recomputed visibility paths differ from summary")
    by_sample = {sample["sample_index"]: sample for sample in samples}
    comparisons = matches = mismatches = unknown = unmatched = 0
    for anchor in summary["anchors"]:
        if anchor["sample_index"] not in by_sample:
            raise ValueError("Anchor points to a missing fast sample")
        if (anchor["comparisons"] != 40 or anchor["native_actor_slots"] != 10):
            raise ValueError("Anchor does not contain ten actors and four camps")
        comparisons += anchor["comparisons"]
        matches += anchor["matches"]
        mismatches += anchor["mismatches"]
        unknown += anchor["native_unknown"]
        unmatched += anchor["unmatched_fast_identities"]
        screenshot = anchor.get("screenshot")
        if screenshot:
            image = (source / screenshot["path"]).read_bytes()
            if (len(image) != screenshot["bytes"] or
                    hashlib.sha256(image).hexdigest() != screenshot["sha256"]):
                raise ValueError("Anchor screenshot hash differs")
        fast = by_sample[anchor["sample_index"]]
        fast_actors = {
            (
                actor["game_object_id"],
                actor["core_sequence"],
                actor["config_id"],
                actor["camp"],
            ): actor
            for actor in fast["actors"]
            if actor["game_object_id"] is not None
        }
        for observation in anchor["observations"]:
            identity = observation.get("identity")
            if identity is None or "viewer_camp" not in observation:
                continue
            key = (
                identity["game_object_id"],
                identity["core_sequence"],
                identity["config_id"],
                identity["camp"],
            )
            actor = fast_actors.get(key)
            if actor is None:
                raise ValueError("Anchor identity is absent from fast sample")
            record = next(
                item for item in actor["camp_visibility"]
                if item["viewer_camp"] == observation["viewer_camp"])
            if (observation["fast_visible"] != record["visible_for_camp"] or
                    observation["native_visible"] != record["visible_for_camp"] or
                    observation["equal_to_native"] is not True or
                    not (observation.get("native_vm") or {}).get("completed")):
                raise ValueError("Anchor comparison is not a completed match")

    if (summary["anchor_comparisons"] != comparisons or
            summary["anchor_matches"] != matches or
            summary["anchor_mismatches"] != mismatches or
            summary["anchor_native_unknown"] != unknown or
            summary["anchor_unmatched_fast_identities"] != unmatched):
        raise ValueError("Anchor totals differ from summary")
    if (comparisons != matches or mismatches or unknown or unmatched or
            not summary["android_fast_path_verified_at_anchors"]):
        raise ValueError("Anchor verification is incomplete")
    expected_sources = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in summary["source_sha256"]
    }
    if expected_sources != summary["source_sha256"]:
        raise ValueError("Current source differs from recording")
    return {
        "scope": "offline_HKV3_dynamic_redecode_and_anchor_consistency",
        "fast_frames": len(samples),
        "raw_bytes": len(raw),
        "raw_sha256": summary["raw_stream"]["sha256"],
        "actor_visibility_records": sum(
            len(actor["camp_visibility"] or [])
            for sample in samples for actor in sample["actors"]),
        "anchors": len(summary["anchors"]),
        "anchor_comparisons": comparisons,
        "anchor_matches": matches,
        "anchor_mismatches": mismatches,
        "anchor_unknown": unknown,
        "identity_transitions": len(analysis["transitions"]),
        "returning_state_path_counts": analysis[
            "returning_state_path_counts"],
        "full_visibility_dynamic_matrix_complete": False,
        "verified": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
