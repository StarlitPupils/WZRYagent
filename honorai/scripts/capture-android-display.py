"""Capture one Android display to a local PNG without shell redirection."""
import argparse
import hashlib
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", default=r"D:\MuMuPlayer\nx_main\adb.exe")
    parser.add_argument("--serial", default="127.0.0.1:16416")
    parser.add_argument("--physical-display", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = subprocess.run(
        [
            args.adb,
            "-s",
            args.serial,
            "exec-out",
            "screencap",
            "-d",
            str(args.physical_display),
            "-p",
        ],
        capture_output=True,
        timeout=20,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode or not result.stdout.startswith(b"\x89PNG"):
        raise RuntimeError(
            result.stderr.decode(errors="replace")
            or f"screencap failed with {result.returncode}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(result.stdout)
    print(
        f"{args.output} bytes={len(result.stdout)} "
        f"sha256={hashlib.sha256(result.stdout).hexdigest()}")


if __name__ == "__main__":
    main()
