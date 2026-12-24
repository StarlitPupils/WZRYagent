from __future__ import annotations

from collections import deque
import hashlib
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from .contracts import GameFrame
from .storage import read_frames, write_json

WIN_SCHEMA = "outcome-diff-v1"
WIN_DIM = 10


def win_features(frame: GameFrame) -> np.ndarray:
    # Full-state/observer output, deliberately not used as an actor input.
    values = [min(frame.game_time_s / 1200, 2)]
    for kind in ("hero", "tower", "base", "minion"):
        values.append((sum(e.hp_ratio for e in frame.all_entities() if e.camp == 1 and e.kind == kind)
                       - sum(e.hp_ratio for e in frame.all_entities() if e.camp == 2 and e.kind == kind)) / 5)
    values.append((sum(e.alive for e in frame.heroes if e.camp == 1)-sum(e.alive for e in frame.heroes if e.camp == 2))/5)
    for camp in (1, 2):
        values.append(sum(e.alive and valid and cd <= 0 for e in frame.heroes if e.camp == camp
                          for valid, cd in zip(e.skill_valid, e.skill_cd_s))/25)
    values.extend([min(frame.source_age_ms/500, 2), sum(e.valid for e in frame.heroes)/10])
    return np.asarray(values, np.float32)


def probability_metrics(p: np.ndarray, y: np.ndarray, bins: int = 10, weights=None) -> dict:
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    if not len(p):
        return {"brier": None, "log_loss": None, "ece": None, "samples": 0}
    w = np.ones(len(p)) if weights is None else np.asarray(weights, float)
    w = w/w.sum()
    p = np.clip(p, 1e-7, 1-1e-7)
    assignments = np.minimum((p*bins).astype(int), bins-1)
    ece = 0.0
    for index in range(bins):
        mask = assignments == index
        if mask.any():
            ece += w[mask].sum()*abs(np.average(p[mask], weights=w[mask])-np.average(y[mask], weights=w[mask]))
    return {"brier": float(np.sum(w*(p-y)**2)),
            "log_loss": float(-np.sum(w*(y*np.log(p)+(1-y)*np.log(1-p)))),
            "ece": float(ece), "samples": len(p)}


def split_matches(matches: list[str], seed: int = 19) -> dict[str, list[str]]:
    if len(set(matches)) < 6:
        raise ValueError("At least six decided matches required for disjoint train/calibration/test sets")
    ids = sorted(set(matches))
    random.Random(seed).shuffle(ids)
    calibration = max(1, len(ids)//5)
    test = max(1, len(ids)//5)
    return {"train": ids[calibration+test:], "calibration": ids[:calibration], "test": ids[calibration:calibration+test]}


def fit_win_model(replay_paths: list[Path], output: Path, epochs: int = 250, seed: int = 19) -> dict:
    torch.manual_seed(seed)
    games: dict[str, tuple[np.ndarray, float, str, str]] = {}
    for path in replay_paths:
        frames = list(read_frames(path))
        if not frames:
            continue
        match_ids = {f.match_id for f in frames}
        if len(match_ids) != 1:
            raise ValueError(f"One replay file must contain one match: {path}")
        final = frames[-1]
        if not final.terminated or final.winner not in (1, 2):
            continue
        if final.match_id in games:
            raise ValueError(f"Duplicate match_id: {final.match_id}")
        # Do not train on terminal labels embedded in an already-finished state.
        candidates = [f for f in frames if not f.terminated and not f.truncated]
        if not candidates:
            continue
        sample_indices = np.linspace(0, len(candidates)-1, min(64, len(candidates)), dtype=int)
        features = np.stack([win_features(candidates[i]) for i in sample_indices])
        games[final.match_id] = (features, float(final.winner == 1), final.sim_version, final.patch_version)
    split = split_matches(list(games), seed)
    versions = {(v[2], v[3]) for v in games.values()}
    if len(versions) != 1:
        raise ValueError("Fit separate win models for different simulator/patch versions")
    sim_version, patch_version = next(iter(versions))
    def tensors(ids):
        x = np.concatenate([games[key][0] for key in ids])
        y = np.concatenate([np.full(len(games[key][0]), games[key][1]) for key in ids])
        w = np.concatenate([np.full(len(games[key][0]), 1/len(games[key][0])) for key in ids])
        return torch.tensor(x), torch.tensor(y, dtype=torch.float32), torch.tensor(w/w.sum(), dtype=torch.float32)
    train_x, train_y, train_w = tensors(split["train"])
    if len({games[key][1] for key in split["train"]}) < 2:
        raise ValueError("Training split needs both winners; collect more varied matches")
    mean, std = train_x.mean(0), train_x.std(0, unbiased=False).clamp_min(0.05)
    model = nn.Linear(WIN_DIM, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.025, weight_decay=0.001)
    for _ in range(epochs):
        logits = model((train_x-mean)/std).squeeze(-1)
        loss = (nn.functional.binary_cross_entropy_with_logits(logits, train_y, reduction="none")*train_w).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    cal_x, cal_y, cal_w = tensors(split["calibration"])
    with torch.no_grad():
        cal_logits = model((cal_x-mean)/std).squeeze(-1)
    # Fit a positive bounded temperature on calibration matches only.
    temperature = 1.0
    cal_valid = len({games[key][1] for key in split["calibration"]}) == 2
    if cal_valid:
        log_t = nn.Parameter(torch.zeros(()))
        cal_optimizer = torch.optim.Adam([log_t], lr=0.03)
        for _ in range(150):
            t = log_t.exp().clamp(0.05, 20)
            loss = (nn.functional.binary_cross_entropy_with_logits(cal_logits/t, cal_y, reduction="none")*cal_w).sum()
            cal_optimizer.zero_grad()
            loss.backward()
            cal_optimizer.step()
        temperature = float(log_t.detach().exp().clamp(0.05, 20))
    test_x, test_y, test_w = tensors(split["test"])
    with torch.no_grad():
        p = torch.sigmoid(model((test_x-mean)/std).squeeze(-1)/temperature).numpy()
    empirical = float(sum(games[k][1] for k in split["train"])/len(split["train"]))
    metrics = probability_metrics(p, test_y.numpy(), weights=test_w.numpy())
    constant = probability_metrics(np.full(len(p), 0.5), test_y.numpy(), weights=test_w.numpy())
    base = probability_metrics(np.full(len(p), empirical), test_y.numpy(), weights=test_w.numpy())
    reliable = (len(split["test"]) >= 20 and len({games[k][1] for k in split["test"]}) == 2
                and cal_valid and metrics["brier"] < min(constant["brier"], base["brier"])
                and metrics["log_loss"] < min(constant["log_loss"], base["log_loss"]))
    by_phase = {}
    times = test_x[:, 0].numpy()*1200
    for name, mask in {"early_0_600s": times < 600, "mid_600_1200s": (times >= 600) & (times < 1200),
                       "late_1200s_plus": times >= 1200}.items():
        by_phase[name] = probability_metrics(p[mask], test_y.numpy()[mask], weights=test_w.numpy()[mask])
    report = {"schema": WIN_SCHEMA, "sim_version": sim_version, "patch_version": patch_version,
              "split": split, "test": metrics, "constant_50": constant, "empirical_base_rate": base,
              "temperature": temperature, "calibration_has_both_classes": cal_valid,
              "test_by_phase": by_phase,
              "validated": reliable, "status": "validated" if reliable else "provisional-small-or-insufficient-dataset"}
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    torch.save({"state": model.state_dict(), "mean": mean, "std": std, "metadata": report}, output)
    write_json(output.with_suffix(".json"), report)
    return report


class LiveWinProbability:
    def __init__(self, checkpoint: Path):
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.metadata = data["metadata"]
        if self.metadata["schema"] != WIN_SCHEMA:
            raise ValueError("Win-feature schema mismatch")
        self.model = nn.Linear(WIN_DIM, 1)
        self.model.load_state_dict(data["state"])
        self.model.eval()
        self.mean, self.std = data["mean"], data["std"]
        self.temperature = self.metadata["temperature"]
        self.version = hashlib.sha256(checkpoint.read_bytes()).hexdigest()[:12]
        self.match = None
        self.smoothed = None
        self.history = deque()
        self.previous = None

    def update(self, frame: GameFrame) -> dict:
        if (frame.sim_version, frame.patch_version) != (self.metadata["sim_version"], self.metadata["patch_version"]):
            raise ValueError("Win model simulator/patch mismatch")
        if self.match != frame.match_id:
            self.match, self.smoothed, self.previous = frame.match_id, None, None
            self.history.clear()
        with torch.no_grad():
            logit = float(self.model((torch.tensor(win_features(frame))-self.mean)/self.std).item())/self.temperature
        signature = tuple(e.alive for e in sorted(frame.all_entities(), key=lambda x: x.entity_id))
        major = self.previous is not None and self.previous != signature
        self.previous = signature
        alpha = 0.35 if major else 0.12
        self.smoothed = logit if self.smoothed is None else (1-alpha)*self.smoothed+alpha*logit
        probability = 1/(1+math.exp(-max(-40, min(40, self.smoothed))))
        if frame.terminated and frame.winner is not None:
            probability = 0.5 if frame.winner == 0 else float(frame.winner == 1)
        self.history.append((frame.game_time_s, probability))
        while len(self.history) > 1 and self.history[1][0] <= frame.game_time_s-10:
            self.history.popleft()
        return {"blue_win_probability": probability, "trend_10s": probability-self.history[0][1],
                "trend_window_s": frame.game_time_s-self.history[0][0], "model_version": self.version,
                "confidence": "evaluated" if self.metadata["validated"] else "provisional",
                "frame_age_ms": frame.source_age_ms, "game_time_s": frame.game_time_s}
