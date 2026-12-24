from __future__ import annotations

from dataclasses import asdict
import time

import torch

from .contracts import ActionCommand, AgentAction, GameFrame, What
from .features import Observation, batch_observations, build_observation
from .models import SharedPolicy
from .storage import StateStore


def frame_age_ms(frame: GameFrame, now_ns: int | None = None) -> float:
    return frame.source_age_ms + max(0, (now_ns or time.monotonic_ns())-frame.received_ns)/1e6


class CommandGuard:
    def __init__(self):
        self.match = None
        self.sequences: dict[int, int] = {}

    def validate(self, frame: GameFrame, command: ActionCommand, observation: Observation, now_ns: int):
        if self.match != frame.match_id:
            self.match = frame.match_id
            self.sequences.clear()
        if command.match_id != frame.match_id or command.agent_id != observation.agent_id:
            raise ValueError("Command match/agent mismatch")
        if (command.source_frame_id != frame.frame_id or command.deadline_ns <= now_ns
                or command.deadline_ns > now_ns + 150_000_000):
            raise ValueError("Command references an old frame or expired deadline")
        if command.seq_id <= self.sequences.get(command.agent_id, -1):
            raise ValueError("Command sequence replay/reordering")
        if not observation.legal(command.action):
            raise ValueError("Illegal action")
        expected_target = observation.entity_ids[command.action.target-1] if command.action.target else 0
        if expected_target != command.target_entity_id:
            raise ValueError("Target-table identity mismatch")
        hero = next(e for e in frame.heroes if e.entity_id == command.agent_id)
        target = next((e for e in frame.all_entities() if e.entity_id == expected_target), None)
        age = frame_age_ms(frame, now_ns)+max(hero.source_age_ms, target.source_age_ms if target else 0)
        if age > 500 or (age > 300 and command.action.what != What.NOOP):
            raise ValueError("Command exceeds frame freshness limit")
        if age > 150 and command.action.what not in (What.NOOP, What.MOVE):
            raise ValueError("High-risk command uses stale observation")
        if command.hold_ms <= 0 or command.hold_ms > 150:
            raise ValueError("Unsafe command hold duration")
        self.sequences[command.agent_id] = command.seq_id


class PolicyRuntime:
    def __init__(self, policy: SharedPolicy, metadata: dict, camp: int = 1,
                 macro_period_s: float = 1.0, deadline_ms: float = 120):
        self.policy, self.metadata, self.camp = policy.eval(), metadata, camp
        self.macro_period_s, self.deadline_ms = macro_period_s, deadline_ms
        self.device = next(policy.parameters()).device
        self.store = StateStore()
        self.guard = CommandGuard()
        self.identities = None
        self.hidden = policy.initial_state(5)
        self.previous_macro = torch.zeros(5, dtype=torch.long, device=self.device)
        self.next_macro = 0
        self.seq = 0
        self.stopped = False
        self.latencies: list[float] = []

    def resume(self):
        self.stopped = False
        self.identities = None

    def tick(self, frame: GameFrame) -> tuple[list[ActionCommand], dict]:
        start = time.monotonic_ns()
        if (frame.sim_version, frame.patch_version) != (self.metadata["sim_version"], self.metadata["patch_version"]):
            raise ValueError("Policy simulator/patch mismatch; retrain or use the matching checkpoint")
        self.store.append(frame)
        age = frame_age_ms(frame, start)
        if age > 500:
            self.stopped = True
        if self.stopped or frame.terminated or frame.truncated:
            return [], {"status": "stopped" if self.stopped else "finished", "frame_age_ms": age}
        heroes = sorted([e for e in frame.heroes if e.camp == self.camp], key=lambda e: e.role_id)
        if len(heroes) != 5:
            raise ValueError("Five controlled heroes with unique roles required")
        identity = (frame.match_id, tuple((e.entity_id, e.hero_id, e.camp, e.role_id) for e in heroes))
        if identity != self.identities:
            self.hidden = self.policy.initial_state(5)
            self.previous_macro.zero_()
            self.next_macro = 0
            self.identities = identity
        obs = [build_observation(frame, e.entity_id) for e in heroes]
        batch = batch_observations(obs, self.device)
        batch["macro_active"] = torch.full((5,), frame.game_time_s >= self.next_macro, device=self.device)
        batch["macro_previous"] = self.previous_macro
        with torch.no_grad():
            chosen, _, _, _, self.hidden = self.policy(batch, self.hidden, deterministic=True)
        self.previous_macro = chosen[:, 0].clone()
        if frame.game_time_s >= self.next_macro:
            self.next_macro = frame.game_time_s+self.macro_period_s
        now = time.monotonic_ns()
        elapsed = (now-start)/1e6
        self.latencies.append(elapsed)
        age = frame_age_ms(frame, now)
        commands = []
        for hero, observation, raw in zip(heroes, obs, chosen.cpu().tolist()):
            action = AgentAction(*raw)
            selected_target = observation.entity_ids[action.target-1] if action.target else 0
            target_entity = next((e for e in frame.all_entities() if e.entity_id == selected_target), None)
            entity_age = age+max(hero.source_age_ms, target_entity.source_age_ms if target_entity else 0)
            if not hero.valid or entity_age > 300 or elapsed > self.deadline_ms:
                action = AgentAction()
            elif entity_age > 150 and action.what not in (What.NOOP, What.MOVE):
                action = AgentAction()
            target = observation.entity_ids[action.target-1] if action.target else 0
            self.seq += 1
            command = ActionCommand(frame.match_id, hero.entity_id, frame.frame_id, self.seq,
                                    now+int(self.deadline_ms*1e6), action, target)
            self.guard.validate(frame, command, observation, now)
            commands.append(command)
        if age > 500:
            self.stopped = True
            return [], {"status": "stopped", "frame_age_ms": age, "inference_ms": elapsed}
        return commands, {"status": "fresh" if age <= 150 else "degraded", "frame_age_ms": age, "inference_ms": elapsed}


def commands_as_actions(commands: list[ActionCommand]) -> dict[int, AgentAction]:
    return {command.agent_id: command.action for command in commands}


class MultiCampRuntime:
    """Two independent teams and recurrent states, optionally different policies."""

    def __init__(self, policies: dict[int, tuple[SharedPolicy, dict]]):
        if sorted(policies) not in ([1], [1, 2]):
            raise ValueError("Expected policies for camps [1] or [1,2]")
        self.teams = {camp: PolicyRuntime(policy, metadata, camp=camp)
                      for camp, (policy, metadata) in sorted(policies.items())}

    def tick(self, frame: GameFrame):
        commands, statuses = [], {}
        for camp, runtime in self.teams.items():
            selected, status = runtime.tick(frame)
            statuses[str(camp)] = status
            if not selected:
                return [], {"status": status["status"], "teams": statuses}
            commands.extend(selected)
        return commands, {"status": "degraded" if any(s["status"] == "degraded" for s in statuses.values()) else "fresh",
                          "teams": statuses}
