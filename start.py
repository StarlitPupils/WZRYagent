"""Windows / Linux entry point for offline demonstrations and local services."""
import argparse
import datetime
from pathlib import Path
import subprocess
import sys

HOME = Path(__file__).resolve().parent / "honorai"


def run(*args, cwd=HOME):
    subprocess.run([sys.executable, "-X", "utf8", *args], cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=["demo", "train", "doctor", "dashboard", "winrate", "verify"], default="demo")
    parser.add_argument("--port", type=int, help="Override dashboard or API port")
    opt = parser.parse_args()
    if opt.port is not None and (not 1 <= opt.port <= 65535 or opt.mode not in ("dashboard", "winrate")):
        parser.error("Use --port 1..65535 with dashboard or winrate")
    name = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = HOME / "runs" / f"{opt.mode}-{name}"
    if opt.mode == "verify":
        run(HOME.parent / "verify_results.py")
    elif opt.mode == "dashboard":
        run("-m", "hok_ai.dashboard_server", "--archive-only", "--data", "evidence/hero-dashboard-20261021",
            "--port", str(opt.port or 18888))
    elif opt.mode == "winrate":
        run("run.py", "serve", "--config", "config/base.json", "--data", "data", "--port",
            str(opt.port or 18889), cwd=HOME / "systems/winrate_evaluator")
    else:
        run("-m", "hok_ai", "doctor")
        if opt.mode == "train":
            run("-m", "hok_ai", "train", "--config", "configs/smoke.json", "--output", output)
        elif opt.mode == "demo":
            run("-m", "hok_ai", "demo", "--games", "1", "--steps", "32", "--seed", "100", "--output", output)
            run("-m", "hok_ai", "replay", output / "demo-100.jsonl")
        if opt.mode != "doctor":
            print("Output:", output)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
