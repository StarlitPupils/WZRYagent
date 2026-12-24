from __future__ import annotations

from dataclasses import replace
import math
import random
import time

from .contracts import AgentAction, Entity, FrameNormalizer, GameFrame, What
from .features import Observation, build_observation, direction_vector, global_features


class MiniArena:
    """Deterministic 5v5 integration proxy. It does NOT reproduce HoK rules.

    Actions resolve from a shared snapshot, damage applies simultaneously. Includes
    role ranges, towers, minions, neutral objectives, cooldowns, death and respawn.
    """

    def __init__(self, max_steps: int = 160, dt: float = 0.2):
        self.max_steps, self.dt = max_steps, dt
        self.frame: GameFrame | None = None
        self.respawn: dict[int, float] = {}
        self.steps = 0
        self.normalizer = FrameNormalizer()

    def reset(self, seed: int = 0, match_id: str | None = None) -> GameFrame:
        self.random = random.Random(seed)
        self.steps = 0
        self.respawn.clear()
        self.normalizer = FrameNormalizer()
        heroes = []
        for camp in (1, 2):
            for role in range(5):
                x = (20 if camp == 1 else 80) + self.random.uniform(-2, 2)
                z = [20, 40, 50, 80, 72][role]
                heroes.append(Entity((camp - 1) * 5 + role + 1, camp, "hero", x, z, 100, 100,
                                     hero_id=100 + role, role_id=role,
                                     skill_valid=[True, True, True, False, True],
                                     skill_targets=["enemy", "direction", "enemy", "unknown", "self"],
                                     skill_ranges=[20, 12, 24, 0, 0], attack_range=18 if role == 3 else 12,
                                     can_attack=True, can_recall=True))
        entities = []
        for camp in (1, 2):
            entities.append(Entity(100 + camp, camp, "base", 5 if camp == 1 else 95, 50, 300, 300))
            for lane, z in enumerate((20, 50, 80)):
                entities.append(Entity(110 + camp * 10 + lane, camp, "tower", 35 if camp == 1 else 65, z, 140, 140))
                entities.append(Entity(150 + camp * 10 + lane, camp, "minion", 32 if camp == 1 else 68, z, 30, 30))
        entities.append(Entity(200, 0, "objective", 50, 50, 160, 160))
        self.frame = GameFrame(match_id or f"mini-{seed}", 0, time.monotonic_ns(), 0, "mini-patch-v1",
                               "mini-arena-v1", heroes, entities)
        self._visibility()
        return self.normalizer.accept(self.frame)

    def _visibility(self):
        for e in self.frame.all_entities():
            e.visible_to = [camp for camp in (1, 2) if e.camp == camp or
                            any(h.camp == camp and h.alive and math.hypot(h.x-e.x, h.z-e.z) <= 35
                                for h in self.frame.heroes)]

    def observations(self, camp: int = 1) -> list[Observation]:
        return [build_observation(self.frame, e.entity_id) for e in self.frame.heroes if e.camp == camp]

    def step(self, actions: dict[int, AgentAction]):
        if self.frame is None or self.frame.terminated or self.frame.truncated:
            raise RuntimeError("reset is required before step")
        before = self.frame
        after = GameFrame.from_dict(before.to_dict())
        self.frame = after
        table = {e.entity_id: e for e in after.all_entities()}
        damage: dict[int, float] = {}
        illegal = 0
        old_health = {camp: sum(e.hp_ratio for e in before.all_entities() if e.camp == camp) for camp in (1, 2)}
        role_credit = {e.entity_id: 0.0 for e in before.heroes}
        for hero in before.heroes:
            action = actions.get(hero.entity_id, AgentAction())
            observation = build_observation(before, hero.entity_id)
            if not observation.legal(action):
                illegal += 1
                action = AgentAction()
            actor = table[hero.entity_id]
            if not hero.alive:
                if self.respawn.get(hero.entity_id, math.inf) <= before.game_time_s:
                    actor.hp, actor.alive = actor.max_hp, True
                    actor.x, actor.z = (12 if actor.camp == 1 else 88), 50
                continue
            actor.skill_cd_s = [max(0, cd-self.dt) for cd in hero.skill_cd_s]
            if action.what == What.MOVE:
                dx, dz = direction_vector(action.direction)
                actor.x = min(100, max(0, actor.x + dx * self.dt * 12))
                actor.z = min(100, max(0, actor.z + dz * self.dt * 12))
            elif action.what == What.RECALL:
                actor.hp = min(actor.max_hp, actor.hp + 5 * self.dt)
            elif action.what >= 2:
                target_id = observation.entity_ids[action.target-1] if action.target else 0
                if action.what == What.ATTACK:
                    damage[target_id] = damage.get(target_id, 0) + 9
                elif 3 <= action.what <= 7:
                    k = action.what - 3
                    actor.skill_cd_s[k] = [2, 4, 7, 1, 10][k]
                    if actor.skill_targets[k] == "self":
                        actor.hp = min(actor.max_hp, actor.hp + 18)
                    elif target_id:
                        damage[target_id] = damage.get(target_id, 0) + 16 + 4 * k
                    else:
                        dx, dz = direction_vector(action.direction)
                        for enemy in before.all_entities():
                            ex, ez = enemy.x-hero.x, enemy.z-hero.z
                            dist = math.hypot(ex, ez)
                            if enemy.alive and enemy.camp != hero.camp and 0 < dist <= 12 and (ex*dx+ez*dz)/dist > 0.7:
                                damage[enemy.entity_id] = damage.get(enemy.entity_id, 0) + 12
                role_credit[hero.entity_id] += 0.005
        for entity in before.entities:
            if not entity.alive:
                continue
            if entity.kind == "minion":
                table[entity.entity_id].x = min(95, max(5, entity.x + (1 if entity.camp == 1 else -1) * self.dt * 2))
            if entity.kind in ("tower", "minion"):
                enemies = [e for e in before.heroes if e.alive and e.camp != entity.camp
                           and math.hypot(e.x-entity.x, e.z-entity.z) <= (15 if entity.kind == "tower" else 10)]
                if enemies:
                    enemy = min(enemies, key=lambda e: math.hypot(e.x-entity.x, e.z-entity.z))
                    damage[enemy.entity_id] = damage.get(enemy.entity_id, 0) + (8 if entity.kind == "tower" else 2)
        for eid, amount in damage.items():
            if eid not in table:
                continue
            victim = table[eid]
            victim.hp = max(0, victim.hp - amount)
            victim.alive = victim.hp > 0
            if not victim.alive and victim.kind == "hero":
                self.respawn[eid] = before.game_time_s + 6
        self.steps += 1
        after.frame_id += 1
        after.game_time_s = self.steps * self.dt
        after.monotonic_ns = time.monotonic_ns()
        after.received_ns = time.monotonic_ns()
        bases = [e for e in after.entities if e.kind == "base"]
        dead = {e.camp for e in bases if not e.alive}
        after.terminated = bool(dead)
        if dead:
            after.winner = 0 if len(dead) == 2 else 3 - next(iter(dead))
        elif self.steps >= self.max_steps:
            # Proxy's explicit finite-horizon scoring rule; this is a real terminal
            # for MiniArena, not an external game's time-limit truncation.
            score = {c: sum(e.hp_ratio for e in after.all_entities() if e.camp == c) for c in (1, 2)}
            after.winner = 0 if abs(score[1]-score[2]) < 1e-6 else max(score, key=score.get)
            after.terminated = True
        self._visibility()
        self.normalizer.accept(after)
        new_health = {c: sum(e.hp_ratio for e in after.all_entities() if e.camp == c) for c in (1, 2)}
        rewards = {}
        for e in after.heroes:
            other = 3 - e.camp
            shaping = 0.1 * ((new_health[e.camp]-old_health[e.camp]) - (new_health[other]-old_health[other]))
            terminal = (0 if after.winner == 0 else 1 if after.winner == e.camp else -1) if after.terminated else 0
            rewards[e.entity_id] = terminal + shaping + role_credit[e.entity_id]
        return after, rewards, after.terminated, after.truncated, {
            "illegal_actions": illegal, "training_global_state": global_features(after, 1)}


def scripted_actions(frame: GameFrame, camp: int) -> dict[int, AgentAction]:
    result = {}
    for hero in frame.heroes:
        if hero.camp != camp:
            continue
        obs = build_observation(frame, hero.entity_id)
        action = AgentAction(macro=1)
        if not hero.alive:
            result[hero.entity_id] = action
            continue
        if hero.hp_ratio < 0.3:
            action.macro = 9
            action.what = What.RECALL if hero.can_recall else What.MOVE
            action.direction = 8 if camp == 1 else 0
        else:
            for what in (What.SKILL_3, What.SKILL_1, What.ATTACK):
                available = [i for i, valid in enumerate(obs.target_mask[what]) if valid and i]
                if available:
                    action.what, action.target = int(what), available[0]
                    break
            else:
                action.what = What.MOVE
                lane_z = (20, 50, 50, 80, 80)[hero.role_id]
                target_x = 85 if camp == 1 else 15
                angle = math.atan2(lane_z-hero.z, target_x-hero.x) % (2*math.pi)
                action.direction = round(angle/(2*math.pi)*16) % 16
        result[hero.entity_id] = action if obs.legal(action) else AgentAction()
    return result
