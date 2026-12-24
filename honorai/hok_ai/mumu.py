from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import time

from .contracts import ROLES


@dataclass(frozen=True)
class Instance:
    index: int
    name: str
    android_version: str
    process_started: bool
    android_started: bool
    adb_host: str | None
    adb_port: int | None

    @property
    def serial(self) -> str:
        if self.adb_host not in ("127.0.0.1", "localhost") or not self.adb_port or not 1 <= self.adb_port <= 65535:
            raise ValueError(f"Instance {self.index} has no verified local ADB endpoint")
        return f"{self.adb_host}:{self.adb_port}"


def parse_instances(value: dict) -> list[Instance]:
    if not isinstance(value, dict):
        raise ValueError("MuMu info must return an object keyed by instance index")
    result = []
    for key, row in value.items():
        index = int(row.get("index", key))
        if index < 0 or int(row.get("error_code", 0)) != 0:
            raise ValueError(f"MuMu instance query failed for {key}")
        result.append(Instance(index, row.get("name", ""), row.get("android_version", "unknown"),
                               row.get("is_process_started") is True, row.get("is_android_started") is True,
                               row.get("adb_host_ip"), int(row["adb_port"]) if row.get("adb_port") else None))
    if len({i.index for i in result}) != len(result):
        raise ValueError("MuMu returned duplicate instance indices")
    return sorted(result, key=lambda row: row.index)


def validate_session(config: dict, instances: list[Instance], *, require_bound=False) -> dict:
    slots = config["agents"]
    if len(slots) != 10 or {(a["camp"], a["role_id"]) for a in slots} != {(c, r) for c in (1, 2) for r in range(5)}:
        raise ValueError("Session requires five unique roles per camp")
    if len({a["slot_id"] for a in slots}) != 10:
        raise ValueError("Session slot IDs must be unique")
    bound = [a["vm_index"] for a in slots if a["vm_index"] is not None]
    if any(type(v) is not int or v < 0 for v in bound) or len(bound) != len(set(bound)):
        raise ValueError("Each account slot requires a distinct nonnegative VM index")
    inventory = {i.index: i for i in instances}
    missing = sorted(set(bound)-inventory.keys())
    if missing:
        raise ValueError(f"Bound MuMu instances not found: {missing}")
    for slot in slots:
        if not 1 <= slot["hero_id"] < 8192 or slot["role"] != ROLES[slot["role_id"]]:
            raise ValueError("Hero vocabulary or role mapping mismatch")
    if require_bound and len(bound) != 10:
        raise ValueError("Ten VM/account bindings required before room control")
    inactive = [v for v in bound if not (inventory[v].process_started and inventory[v].android_started)]
    if require_bound and inactive:
        raise ValueError(f"Bound Android instances are not ready: {inactive}")
    return {"slots": 10, "bound_slots": len(bound), "unbound_slots": 10-len(bound),
            "available_instances": sorted(inventory), "inactive_bound_instances": inactive,
            "bindings_ready": len(bound) == 10 and not inactive,
            "game_control_ready": False,
            "red_lineup_confirmed": config.get("red_lineup_confirmed", False)}


def png_dimensions(data: bytes) -> tuple[int, int]:
    if (len(data) < 45 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[8:16] != b"\x00\x00\x00\rIHDR"
            or data[-8:-4] != b"IEND"):
        raise ValueError("ADB did not return a complete PNG screenshot")
    width, height = struct.unpack(">II", data[16:24])
    if not 1 <= width <= 16384 or not 1 <= height <= 16384:
        raise ValueError("Invalid screenshot dimensions")
    return width, height


class MuMuClient:
    def __init__(self, install_dir: Path, timeout=10):
        self.install_dir, self.timeout = install_dir.resolve(), timeout
        base = self.install_dir / "nx_main"
        self.manager = next((p for p in (base/"mumu-cli.exe", base/"MuMuManager.exe") if p.is_file()), None)
        self.adb = base/"adb.exe"
        if self.manager is None or not self.adb.is_file():
            raise FileNotFoundError("MuMu CLI/ADB not found under nx_main")

    def run(self, executable: Path, *arguments: str) -> bytes:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            result = subprocess.run([str(executable), *arguments], capture_output=True, timeout=self.timeout,
                                    check=False, creationflags=flags)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("MuMu/ADB command timed out") from exc
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf-8", errors="replace") or f"MuMu command failed ({result.returncode})")
        return result.stdout

    def manager_json(self, *arguments):
        return json.loads(self.run(self.manager, *arguments).decode("utf-8-sig"))

    def instances(self) -> list[Instance]:
        return parse_instances(self.manager_json("info", "-v", "all"))

    def instance(self, index: int) -> Instance:
        found = next((i for i in self.instances() if i.index == index), None)
        if found is None or not found.android_started:
            raise ValueError("Selected MuMu Android instance is not ready")
        return found

    def probe(self, session: dict) -> dict:
        instances = self.instances()
        version = self.manager_json("version")["version"]
        return {"version": version, "version_matches_expected": version == session["expected_version"],
                "instances": [asdict(i) for i in instances],
                "session": validate_session(session, instances)}

    def capture(self, vm_index: int, output: Path) -> dict:
        if output.suffix.lower() != ".png":
            raise ValueError("Capture output must use a .png extension")
        serial = self.instance(vm_index).serial
        self.run(self.adb, "connect", serial)
        start = time.monotonic_ns()
        data = self.run(self.adb, "-s", serial, "exec-out", "screencap", "-p")
        end = time.monotonic_ns()
        width, height = png_dimensions(data)
        output = output.resolve()
        metadata_path = output.with_suffix(".json")
        if output == metadata_path or output.exists() or metadata_path.exists():
            raise FileExistsError("Choose a new .png capture path")
        output.parent.mkdir(parents=True, exist_ok=True)
        metadata = {"type": "screen_capture", "vm_index": vm_index, "width": width, "height": height,
                    "capture_start_ns": start, "capture_end_ns": end, "capture_duration_ms": (end-start)/1e6,
                    "image_sha256": hashlib.sha256(data).hexdigest(), "game_state_decoded": False,
                    "source_age_known": False, "coordinate_space": "screen_pixels"}
        with output.open("xb") as stream:
            stream.write(data)
        with metadata_path.open("x", encoding="utf-8") as stream:
            json.dump(metadata, stream, ensure_ascii=False, indent=2)
        return {**metadata, "image": str(output), "metadata": str(metadata_path)}
