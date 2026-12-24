"""Run verification and persist measured evidence without inventing acceptance."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hok_ai.storage import read_frames, write_json


def command(*arguments):
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    result = subprocess.run([sys.executable, *arguments], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", env=environment)
    if result.returncode:
        raise RuntimeError(result.stdout+result.stderr)
    return result


def main():
    tests = command("-m", "unittest", "discover", "-s", "tests", "-v")
    benchmark = json.loads(command("-m", "hok_ai", "benchmark", "--iterations", "200").stdout)
    runtime = json.loads(command("-m", "hok_ai", "doctor").stdout)
    run = ROOT/"runs/verification-v2-50-generations"
    progress = json.loads((run/"progress.json").read_text(encoding="utf-8"))
    assert [row["generation"] for row in progress["history"]] == list(range(1, 51))
    checkpoint = json.loads((run/"policy-r050.json").read_text(encoding="utf-8"))
    assert checkpoint["feature_schema"] == runtime["feature_schema"]
    frame_count = terminal_count = 0
    paths = sorted((run/"replay").glob("*.jsonl"))
    for path in paths:
        frames = list(read_frames(path))
        frame_count += len(frames)
        terminal_count += int(frames[-1].terminated)
    digest = hashlib.sha256()
    for path in sorted((ROOT/"hok_ai").glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    win_report = json.loads((ROOT/"runs/outcome-proxy-win.json").read_text(encoding="utf-8"))
    value = {"recorded_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
             "source_code_sha256": digest.hexdigest(), "runtime": runtime,
             "tests": {"status": "passed", "output": tests.stderr.strip()},
             "benchmark": benchmark,
             "generation_smoke": {"run": str(run), "generations": len(progress["history"]),
                                  "episodes": len(paths), "validated_frames": frame_count,
                                  "terminal_episodes": terminal_count,
                                  "optimizer_updates": sum(row["training"]["updates"] for row in progress["history"]),
                                  "max_evaluation_illegal_action_rate": max(row["evaluation"]["illegal_action_rate"] for row in progress["history"]),
                                  "scope": "integration proxy; not real HoK training or strength evaluation"},
             "win_probability": {"validated": win_report["validated"], "test": win_report["test"],
                                 "baseline_50": win_report["constant_50"], "scope": "16 proxy matches; inadequate dataset"},
             "real_game_connected": False, "real_game_acceptance": "pending simulator and telemetry interface"}
    write_json(ROOT/"docs/validation.json", value)
    print(json.dumps({"report": str(ROOT/"docs/validation.json"), "tests": "passed",
                      "frames": frame_count, "generations": len(progress["history"]),
                      "benchmark": benchmark["inference_ms"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
