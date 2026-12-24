from __future__ import annotations

from collections import deque
import hashlib
import json
from pathlib import Path
from typing import Iterator

from .contracts import FrameNormalizer, GameFrame


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


class StateStore:
    def __init__(self, capacity: int = 128):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.frames: deque[GameFrame] = deque(maxlen=capacity)
        self.normalizer = FrameNormalizer()

    def append(self, frame: GameFrame) -> None:
        self.normalizer.accept(frame)
        if self.frames and self.frames[-1].match_id != frame.match_id:
            self.frames.clear()
        self.frames.append(frame)


class Recorder:
    """JSONL audit/replay format. Bulk training tensors live in checkpoints, not logs."""

    def __init__(self, path: Path, metadata: dict):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("x", encoding="utf-8")
        self.write({"type": "metadata", **metadata})

    def write(self, record: dict) -> None:
        self.file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")

    def frame(self, frame: GameFrame, **extra) -> None:
        self.write({"type": "frame", "frame": frame.to_dict(), **extra})

    def close(self) -> None:
        self.file.flush()
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def read_frames(path: Path) -> Iterator[GameFrame]:
    validator = FrameNormalizer()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if row.get("type") == "frame":
                    yield validator.accept(GameFrame.from_dict(row["frame"]))
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
