"""Check published MiniArena training histories, dashboard records and model packs."""
import argparse
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "honorai" / "evidence"


def read(path):
    return json.loads(path.read_bytes())


def verify_results():
    manifest = read(DATA / "checkpoints.json")
    mini = manifest["WZRYagent-v1.0-mini.zip"]
    records = sorted(DATA.glob("*/progress.json"))
    if len(records) != 5:
        raise ValueError("Expected five archived MiniArena runs")
    total = 0
    for path in records:
        folder = path.parent
        data = read(path)
        config = read(folder / "config.json")
        history = data["history"]
        if data["environment"] != "mini-arena-v1" or len(history) != config["generations"]:
            raise ValueError(f"Invalid training history in {folder}")
        for i, row in enumerate(history, 1):
            ev = row["evaluation"]
            if row["generation"] != i or ev["games"] != config["eval_games"]:
                raise ValueError(f"Generation or evaluation count mismatch in {folder}")
            if not 0 <= ev["score"] <= ev["games"]:
                raise ValueError(f"Score out of range in {folder}")
            if "wins" in ev and ev["score"] != ev["wins"] + ev["draws"] / 2:
                raise ValueError(f"Score does not match wins and draws in {folder}")
        best = read(folder / "champion.json")
        key = "runs/" + folder.name + "/" + best["checkpoint"].replace(chr(92), "/").split("/")[-1]
        if mini[key] != best["sha256"]:
            raise ValueError(f"Champion hash mismatch in {folder}")
        total += len(history)
        print(f"{folder.name}: {len(history)} generations")
    games = read(DATA / "hero-dashboard-20261021/dashboard.json")["games"]
    if len(games) != 124 or len({g["id"] for g in games}) != 124:
        raise ValueError("Missing or duplicate dashboard records")
    observer = read(DATA / "professional-shadow-gpu-20261024-175245/latest-training.json")
    weights = manifest["WZRYagent-v1.0-observer.zip"]
    if observer["checkpoint_sha256"] != weights["runs/professional-shadow-gpu-20261024-175245/latest-candidate.pt"]:
        raise ValueError("Observer checkpoint hash mismatch")
    print(f"PASS: {total} generation records and {len(games)} dashboard entries")


def verify_models(directory):
    checked = 0
    for bundle, entries in read(DATA / "checkpoints.json").items():
        if not any((directory / name).is_file() for name in entries):
            continue
        for name, expected in entries.items():
            with (directory / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"SHA-256 mismatch for {name}")
        print(f"PASS: {bundle} ({len(entries)} files)")
        checked += 1
    if not checked:
        raise ValueError("No extracted models in this directory")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, help="Root of extracted model packs")
    args = parser.parse_args()
    verify_results()
    if args.models:
        verify_models(args.models)
