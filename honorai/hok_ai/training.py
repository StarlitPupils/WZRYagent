from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

from .contracts import AgentAction, FEATURE_SCHEMA
from .env import MiniArena, scripted_actions
from .features import batch_observations, global_features
from .models import CentralCritic, SharedPolicy
from .storage import Recorder, file_hash, write_json
from .torch_device import training_device,device_report


@dataclass
class TrainConfig:
    generations: int = 50
    collect_games: int = 4
    eval_games: int = 20
    max_steps: int = 160
    hidden_size: int = 256
    epochs: int = 3
    sequence_length: int = 32
    learning_rate: float = 0.0003
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    seed: int = 20261016
    threads: int = 2
    device: str = "cpu"
    algorithm: str = "mappo"
    curriculum: bool = False
    macro_period_s: float = 1.0
    backend: str = "mini"
    bridge_port: int = 18765

    def validate(self):
        for key in ("generations", "collect_games", "eval_games", "max_steps", "hidden_size", "epochs",
                    "sequence_length", "threads"):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
        if self.algorithm not in ("mappo", "ippo") or not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("Invalid algorithm/discount")
        if self.hidden_size < 16 or not 0 < self.clip < 1:
            raise ValueError("hidden_size >=16 and 0<clip<1 required")
        for key in ("learning_rate", "value_coef", "max_grad_norm", "target_kl", "macro_period_s"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if not math.isfinite(self.entropy_coef) or self.entropy_coef < 0:
            raise ValueError("entropy_coef must be finite and nonnegative")
        if self.macro_period_s <= 0:
            raise ValueError("macro_period_s must be positive")
        if self.backend not in ("mini", "bridge"):
            raise ValueError("backend must be mini or bridge")
        if self.backend == "bridge" and self.curriculum:
            raise ValueError("Bridge curriculum needs a game-specific teacher; disable curriculum for now")


def gae(rewards: torch.Tensor, values: torch.Tensor, bootstrap: torch.Tensor,
        terminated: bool, gamma: float, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Single complete rollout; time-limit truncation keeps the bootstrap."""
    advantage = torch.zeros_like(rewards)
    last = torch.zeros_like(bootstrap)
    next_value = torch.zeros_like(bootstrap) if terminated else bootstrap
    for t in range(len(rewards) - 1, -1, -1):
        delta = rewards[t] + gamma * next_value - values[t]
        last = delta + gamma * lam * last
        advantage[t] = last
        next_value = values[t]
    return advantage, advantage + values


def wilson(wins: float, games: int, z: float = 1.96) -> tuple[float, float]:
    if games == 0:
        return 0.0, 1.0
    p = wins / games
    denom = 1 + z*z/games
    center = (p + z*z/(2*games))/denom
    width = z*math.sqrt(p*(1-p)/games + z*z/(4*games*games))/denom
    return max(0, center-width), min(1, center+width)


class OpponentPool:
    def __init__(self, root: Path):
        self.root = root
        self.path = root / "opponent_pool.json"
        self.entries = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else []

    def add(self, checkpoint: Path, generation: int):
        entry = {"path": str(checkpoint.resolve()), "generation": generation, "sha256": file_hash(checkpoint)}
        if not any(e["sha256"] == entry["sha256"] for e in self.entries):
            self.entries.append(entry)
            write_json(self.path, self.entries)

    def choose(self, rng: random.Random):
        roll = rng.random()
        if roll < 0.10:
            return "script", None
        if roll < 0.45 or not self.entries:
            return "current", None
        if roll < 0.80:
            return "recent", self.entries[-1]
        return "historical", rng.choice(self.entries)


def checkpoint_metadata(config: TrainConfig, generation: int, algorithm: str) -> dict:
    return {"feature_schema": FEATURE_SCHEMA, "sim_version": "mini-arena-v1", "patch_version": "mini-patch-v1",
            "reward_config_hash": hashlib.sha256(b"mini-terminal-hp-role-v1").hexdigest(),
            "training_data_version": "mini-generated-v1", "generation": generation,
            "algorithm": algorithm, "hidden_size": config.hidden_size, "config": asdict(config)}


def load_policy(path: Path, device="cpu", expected_sim: str | None = None) -> tuple[SharedPolicy, dict]:
    payload = torch.load(path, map_location=device, weights_only=True)
    meta = payload["metadata"]
    if meta["feature_schema"] != FEATURE_SCHEMA:
        raise ValueError("Checkpoint feature schema mismatch")
    if expected_sim is not None and meta["sim_version"] != expected_sim:
        raise ValueError(f"Checkpoint simulator mismatch: {meta['sim_version']} != {expected_sim}")
    policy = SharedPolicy(meta["hidden_size"]).to(device)
    policy.load_state_dict(payload["policy"])
    policy.eval()
    return policy, meta


class Trainer:
    def __init__(self, config: TrainConfig, output: Path):
        config.validate()
        self.config, self.output = config, output.resolve()
        self.sim_version, self.patch_version = "mini-arena-v1", "mini-patch-v1"
        self.reward_hash = hashlib.sha256(b"mini-terminal-hp-role-v1").hexdigest()
        self.training_data_version = "mini-generated-v1"
        self.symmetric_self_play = config.backend == "mini"
        self.controlled_camps = [1, 2] if self.symmetric_self_play else [1]
        self._bridge_sessions = []
        if config.backend == "bridge":
            from .bridge import BridgeEnv
            with BridgeEnv(port=config.bridge_port) as bridge:
                cap = bridge.capabilities
                self.controlled_camps = cap["controlled_camps"]
                if self.controlled_camps not in ([1], [1, 2]):
                    raise ValueError("Bridge trainer expects controlled_camps=[1] or [1,2]")
                self.symmetric_self_play = self.controlled_camps == [1, 2]
                self.sim_version, self.patch_version = cap["sim_version"], cap["patch_version"]
                self.reward_hash = cap["reward_config_hash"]
                self.training_data_version = cap["training_data_version"]
        self.output.mkdir(parents=True, exist_ok=True)
        if (self.output / "config.json").exists():
            raise FileExistsError("Choose a new run directory; existing experiments are never overwritten")
        write_json(self.output / "config.json", asdict(config))
        torch.set_num_threads(config.threads)
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        random.seed(config.seed)
        self.rng = random.Random(config.seed)
        self.device = training_device(config.device)
        self.policy = SharedPolicy(config.hidden_size).to(self.device)
        self.critic = CentralCritic().to(self.device)
        self.optimizer = torch.optim.Adam([*self.policy.parameters(), *self.critic.parameters()], lr=config.learning_rate)
        if config.backend == "bridge" and self.device.type == "cuda":
            self._warm_bridge_inference()
        self.pool = OpponentPool(self.output)
        self.champion = self.save(0, config.algorithm)
        self.pool.add(self.champion, 0)

    def _warm_bridge_inference(self):
        # Warm the actual tensor shapes without opening an episode on the bridge.
        fixture = MiniArena(max_steps=2)
        frame = fixture.reset(self.config.seed)
        batch = batch_observations(fixture.observations(1), self.device)
        with torch.random.fork_rng(devices=[self.device.index]), torch.no_grad():
            hidden = self.policy.initial_state(5)
            self.policy(batch, hidden)
            self.policy(batch, hidden, deterministic=True)
            self.critic(torch.as_tensor(global_features(frame, 1), device=self.device))
            torch.cuda.synchronize(self.device)

    def save(self, generation: int, algorithm: str) -> Path:
        path = self.output / f"policy-r{generation:03d}.pt"
        temp = path.with_suffix(".tmp")
        metadata = {**checkpoint_metadata(self.config, generation, algorithm),
                    "sim_version": self.sim_version, "patch_version": self.patch_version,
                    "reward_config_hash": self.reward_hash, "training_data_version": self.training_data_version,
                    "symmetric_self_play": self.symmetric_self_play, "controlled_camps": self.controlled_camps,
                    "hardware":device_report(self.device)}
        torch.save({"policy": self.policy.state_dict(), "critic": self.critic.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "torch_rng_state": torch.get_rng_state(),
                    "metadata": metadata}, temp)
        temp.replace(path)
        write_json(path.with_suffix(".json"), {**metadata, "model_hash": file_hash(path)})
        return path

    def make_env(self):
        if self.config.backend == "bridge":
            from .bridge import BridgeEnv
            env = BridgeEnv(port=self.config.bridge_port)
            self._bridge_sessions.append(env)
            return env
        return MiniArena(self.config.max_steps)

    def close_env(self, env):
        if self.config.backend == "bridge":
            try:
                env.stop()
            finally:
                env.close()
                self._bridge_sessions.remove(env)

    def collect(self, generation: int, index: int, algorithm: str, teacher: bool = False):
        cfg = self.config
        seed = cfg.seed + generation * 10000 + index
        hidden = self.policy.initial_state(5)
        opponent_kind, opponent_entry = self.pool.choose(self.rng) if self.symmetric_self_play else ("external-bot", None)
        opponent = copy.deepcopy(self.policy).eval() if opponent_entry is None else load_policy(Path(opponent_entry["path"]), self.device)[0]
        opponent_hidden = opponent.initial_state(5)
        next_macro, previous_macro = 0.0, torch.zeros(5, dtype=torch.long, device=self.device)
        red_next_macro, red_previous = 0.0, torch.zeros(5, dtype=torch.long, device=self.device)
        rows = []
        env = self.make_env()
        frame = env.reset(seed, f"train-g{generation:03d}-e{index:03d}")
        path = self.output / "replay" / f"{frame.match_id}.jsonl"
        with Recorder(path, {"environment": self.sim_version, "seed": seed, "generation": generation,
                             "symmetric_self_play": self.symmetric_self_play,
                             "opponent": opponent_kind, "policy_generation": generation-1}) as recorder:
            while True:
                observations = env.observations(1)
                batch = batch_observations(observations, self.device)
                batch["macro_active"] = torch.full((5,), frame.game_time_s >= next_macro, device=self.device)
                batch["macro_previous"] = previous_macro
                state = torch.as_tensor(global_features(frame, 1), device=self.device)
                heroes = {h.entity_id: h for h in frame.heroes}
                active = torch.tensor([heroes[o.agent_id].alive and heroes[o.agent_id].valid for o in observations], device=self.device)
                with torch.no_grad():
                    if teacher:
                        script = scripted_actions(frame, 1)
                        chosen = torch.tensor([list(asdict(script[o.agent_id]).values()) for o in observations], device=self.device)
                        # Demonstration macro labels are independently supervised.
                        batch["macro_active"] = torch.ones(5, dtype=torch.bool, device=self.device)
                        chosen, logp, _, local_values, new_hidden = self.policy(batch, hidden, chosen)
                    else:
                        chosen, logp, _, local_values, new_hidden = self.policy(batch, hidden)
                    values = self.critic(state) if algorithm == "mappo" else local_values
                previous_macro = chosen[:, 0].clone()
                if frame.game_time_s >= next_macro:
                    next_macro = frame.game_time_s + cfg.macro_period_s
                actions = {o.agent_id: AgentAction(*a) for o, a in zip(observations, chosen.cpu().tolist())}
                if self.symmetric_self_play and (opponent_kind == "script" or teacher):
                    actions.update(scripted_actions(frame, 2))
                elif self.symmetric_self_play:
                    red_obs = env.observations(2)
                    red_batch = batch_observations(red_obs, self.device)
                    red_batch["macro_active"] = torch.full((5,), frame.game_time_s >= red_next_macro, device=self.device)
                    red_batch["macro_previous"] = red_previous
                    with torch.no_grad():
                        red, _, _, _, opponent_hidden = opponent(red_batch, opponent_hidden)
                    red_previous = red[:, 0].clone()
                    if frame.game_time_s >= red_next_macro:
                        red_next_macro = frame.game_time_s + cfg.macro_period_s
                    actions.update({o.agent_id: AgentAction(*a) for o, a in zip(red_obs, red.cpu().tolist())})
                old_frame = frame
                frame, rewards, terminated, truncated, info = env.step(actions)
                recorder.frame(old_frame, actions={str(k): asdict(v) for k, v in actions.items()}, rewards=rewards,
                               training={"log_probs": logp.cpu().tolist(), "values": values.cpu().tolist(),
                                         "macro_active": batch["macro_active"].cpu().tolist()})
                rows.append({"obs": {k: v.cpu() for k, v in batch.items()}, "hidden": hidden.cpu(),
                             "state": state.cpu(), "actions": chosen.cpu(), "logp": logp.cpu(), "values": values.cpu(),
                             "rewards": torch.tensor([rewards[o.agent_id] for o in observations]), "active": active.cpu()})
                hidden = new_hidden
                if not terminated and self.config.backend == "bridge" and len(rows) >= cfg.max_steps:
                    frame.truncated = truncated = True
                if terminated or truncated:
                    recorder.frame(frame)
                    recorder.write({"type": "outcome", "winner": frame.winner, "terminated": terminated, "truncated": truncated})
                    break
            with torch.no_grad():
                if algorithm == "mappo":
                    bootstrap = self.critic(torch.as_tensor(global_features(frame, 1), device=self.device))
                else:
                    final_batch = batch_observations(env.observations(1), self.device)
                    bootstrap = self.policy(final_batch, hidden, deterministic=True)[3]
            adv, returns = gae(torch.stack([r["rewards"] for r in rows]), torch.stack([r["values"] for r in rows]),
                               bootstrap.cpu(), terminated, cfg.gamma, cfg.gae_lambda)
            for i, row in enumerate(rows):
                row["advantages"], row["returns"] = adv[i], returns[i]
        self.close_env(env)
        return rows, frame.winner

    def update(self, episodes, algorithm: str, behavior_cloning: bool = False) -> dict:
        cfg = self.config
        all_adv = torch.cat([torch.stack([r["advantages"] for r in ep]) for ep in episodes])
        active_adv = torch.cat([torch.stack([r["active"] for r in ep]) for ep in episodes])
        selected = all_adv[active_adv]
        mean = selected.mean() if selected.numel() else torch.tensor(0.0)
        std = selected.std(unbiased=False).clamp_min(1e-6) if selected.numel() else torch.tensor(1.0)
        chunks = [ep[i:i+cfg.sequence_length] for ep in episodes for i in range(0, len(ep), cfg.sequence_length)]
        metrics = []
        for epoch in range(cfg.epochs):
            self.rng.shuffle(chunks)
            stop = False
            for chunk in chunks:
                hidden = chunk[0]["hidden"].to(self.device).detach()
                logps, entropies, values = [], [], []
                for row in chunk:
                    batch = {k: v.to(self.device) for k, v in row["obs"].items()}
                    _, logp, entropy, local_value, hidden = self.policy(batch, hidden, row["actions"].to(self.device))
                    logps.append(logp)
                    entropies.append(entropy)
                    values.append(self.critic(row["state"].to(self.device)) if algorithm == "mappo" else local_value)
                logp, entropy, value = torch.stack(logps), torch.stack(entropies), torch.stack(values)
                stack = lambda key: torch.stack([r[key] for r in chunk]).to(self.device)
                active = stack("active").float()
                denom = active.sum().clamp_min(1)
                old_logp = stack("logp")
                ratio = (logp-old_logp).exp()
                advantage = (stack("advantages")-mean.to(self.device))/std.to(self.device)
                if behavior_cloning:
                    actor_loss = -(logp * active).sum()/denom
                else:
                    actor_loss = -(torch.minimum(ratio*advantage, ratio.clamp(1-cfg.clip, 1+cfg.clip)*advantage)*active).sum()/denom
                value_loss = (value-stack("returns")).square().mean()
                entropy_mean = (entropy*active).sum()/denom
                loss = actor_loss + cfg.value_coef*value_loss - cfg.entropy_coef*entropy_mean
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_([*self.policy.parameters(), *self.critic.parameters()], cfg.max_grad_norm)
                self.optimizer.step()
                with torch.no_grad():
                    kl = (((ratio-1)-(logp-old_logp))*active).sum()/denom
                metrics.append([float(loss.detach()), float(entropy_mean.detach()), float(kl)])
                if not behavior_cloning and kl > cfg.target_kl:
                    stop = True
                    break
            if stop:
                break
        means = np.mean(metrics, axis=0)
        return {"loss": float(means[0]), "entropy": float(means[1]), "approx_kl": float(means[2]), "updates": len(metrics)}

    def evaluate(self, opponent_path: Path | None = None) -> dict:
        opponent = load_policy(opponent_path, self.device)[0] if opponent_path else None
        outcomes = []
        incomplete_games = 0
        processing_latencies = []
        illegal = steps = 0
        # Separate seed range; paired camp swaps reduce starting-side bias.
        for game in range(self.config.eval_games):
            camp = (1 if game % 2 == 0 else 2) if self.symmetric_self_play else 1
            hidden = self.policy.initial_state(5)
            red_hidden = self.policy.initial_state(5)
            game_steps = 0
            previous = {1: torch.zeros(5, dtype=torch.long, device=self.device),
                        2: torch.zeros(5, dtype=torch.long, device=self.device)}
            next_macro = {1: 0.0, 2: 0.0}
            env = self.make_env()
            frame = env.reset(90000000 + self.config.seed + game//2)
            def act(model, observations, state_hidden, side):
                batch = batch_observations(observations, self.device)
                batch["macro_active"] = torch.full((5,), frame.game_time_s >= next_macro[side], device=self.device)
                batch["macro_previous"] = previous[side]
                selected, _, _, _, state_hidden = model(batch, state_hidden, deterministic=True)
                previous[side] = selected[:, 0].clone()
                if frame.game_time_s >= next_macro[side]:
                    next_macro[side] = frame.game_time_s+self.config.macro_period_s
                return selected, state_hidden
            while not (frame.terminated or frame.truncated):
                processing_start = time.perf_counter_ns()
                obs = env.observations(camp)
                with torch.no_grad():
                    selected, hidden = act(self.policy, obs, hidden, camp)
                actions = {o.agent_id: AgentAction(*a) for o, a in zip(obs, selected.cpu().tolist())}
                if self.symmetric_self_play and opponent:
                    red_obs = env.observations(3-camp)
                    with torch.no_grad():
                        red, red_hidden = act(opponent, red_obs, red_hidden, 3-camp)
                    actions.update({o.agent_id: AgentAction(*a) for o, a in zip(red_obs, red.cpu().tolist())})
                elif self.symmetric_self_play:
                    actions.update(scripted_actions(frame, 3-camp))
                processing_latencies.append((time.perf_counter_ns()-processing_start)/1e6)
                frame, _, _, _, info = env.step(actions)
                game_steps += 1
                illegal += info["illegal_actions"]
                steps += len(actions)
                if self.config.backend == "bridge" and not frame.terminated and game_steps >= self.config.max_steps:
                    frame.truncated = True
            if frame.terminated and frame.winner in (0, 1, 2):
                outcomes.append(0.5 if frame.winner == 0 else float(frame.winner == camp))
            else:
                incomplete_games += 1
            self.close_env(env)
        wins = outcomes.count(1.0)
        draws = outcomes.count(0.5)
        decisive = len(outcomes)-draws
        lower, upper = wilson(wins, decisive)
        return {"games": len(outcomes), "incomplete_games": incomplete_games, "wins": wins, "draws": draws, "decisive_games": decisive,
                "score": sum(outcomes), "score_rate": sum(outcomes)/len(outcomes) if outcomes else None, "win_rate": wins/decisive if decisive else None,
                "wilson_95": [lower, upper], "illegal_action_rate": illegal/max(steps, 1),
                "processing_p95_ms": float(np.percentile(processing_latencies, 95)),
                "opponent": "external-bot" if not self.symmetric_self_play else str(opponent_path) if opponent_path else "script",
                "seed_suite": "fixed-paired-v1" if self.symmetric_self_play else "fixed-blue-v1"}

    def run(self) -> dict:
        try:
            return self._run()
        finally:
            for env in list(self._bridge_sessions):
                try:
                    self.close_env(env)
                except (OSError, ValueError, RuntimeError, ConnectionError):
                    pass

    def _run(self) -> dict:
        history = []
        for generation in range(1, self.config.generations+1):
            start = time.perf_counter()
            curriculum = self.config.curriculum
            algorithm = "ippo" if curriculum and generation < 21 else self.config.algorithm
            teacher = curriculum and generation <= 10
            episodes, winners = [], []
            for index in range(self.config.collect_games):
                rows, winner = self.collect(generation, index, algorithm, teacher)
                episodes.append(rows)
                winners.append(winner)
            metrics = self.update(episodes, algorithm, behavior_cloning=teacher) if not (curriculum and generation <= 5) else {"updates": 0}
            candidate = self.save(generation, algorithm)
            evaluation = self.evaluate(self.champion)
            promoted = (self.symmetric_self_play and evaluation["decisive_games"] >= 20
                        and evaluation["wilson_95"][0] > 0.5 and evaluation["illegal_action_rate"] < 0.001
                        and evaluation["processing_p95_ms"] <= 120)
            if promoted:
                self.champion = candidate
                self.pool.add(candidate, generation)
            report = {"generation": generation, "algorithm": algorithm, "teacher": teacher,
                      "train_blue_wins": winners.count(1), "training": metrics,
                      "evaluation": evaluation, "promoted": promoted, "champion": str(self.champion),
                      "seconds": time.perf_counter()-start}
            history.append(report)
            write_json(self.output / "progress.json", {"environment": self.sim_version,
                                                       "symmetric_self_play": self.symmetric_self_play, "history": history})
            print(json.dumps(report, ensure_ascii=False), flush=True)
        write_json(self.output / "champion.json", {"checkpoint": str(self.champion), "sha256": file_hash(self.champion)})
        return {"run": str(self.output), "champion": str(self.champion), "generations": len(history)}
