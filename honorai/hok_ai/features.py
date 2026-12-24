from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from .contracts import AgentAction, Entity, GameFrame, What

ENTITY_DIM = 22
SCALAR_DIM = 22
GRID_CHANNELS = 8
GRID_SIZE = 24
MAX_ENTITIES = 48
DIRECTIONS = 16
GLOBAL_DIM = 20


@dataclass
class Observation:
    agent_id: int
    role_id: int
    scalar: np.ndarray
    entities: np.ndarray
    hero_ids: np.ndarray
    entity_mask: np.ndarray
    grid: np.ndarray
    what_mask: np.ndarray
    target_mask: np.ndarray
    direction_active: np.ndarray
    entity_ids: list[int]

    def legal(self, action: AgentAction) -> bool:
        return (0 <= action.macro < 11 and 0 <= action.what < 9
                and 0 <= action.direction < DIRECTIONS and 0 <= action.target <= MAX_ENTITIES
                and bool(self.what_mask[action.what])
                and bool(self.target_mask[action.what, action.target]))


def visible_entities(frame: GameFrame, own: Entity, privileged: bool = False) -> list[Entity]:
    # Remove hidden data BEFORE sorting, counts, spatial rasterization or attention.
    return [e for e in frame.all_entities() if e.valid and
            (privileged or e.camp == own.camp or own.camp in e.visible_to)]


def role_features(own: Entity, permitted: list[Entity], scale: float) -> list[float]:
    """Role context from permitted entities only; no hidden/global counts."""
    distance = lambda e: math.hypot(e.x-own.x, e.z-own.z)/scale
    allies = [e for e in permitted if e.kind == "hero" and e.camp == own.camp and e.entity_id != own.entity_id and e.alive]
    enemies = [e for e in permitted if e.camp not in (0, own.camp) and e.kind == "hero" and e.alive]
    near_allies = sum(distance(e) <= 0.25 for e in allies)/4
    near_enemies = sum(distance(e) <= 0.25 for e in enemies)/5
    friendly_tower = min((distance(e) for e in permitted if e.kind in ("tower", "base") and e.camp == own.camp and e.alive), default=1)
    enemy_tower = min((distance(e) for e in permitted if e.kind in ("tower", "base") and e.camp not in (0, own.camp) and e.alive), default=1)
    lane_pressure = sum((1 if e.camp == own.camp else -1) for e in permitted if e.kind == "minion" and e.alive and distance(e) < 0.3)/6
    resource_distance = min((distance(e) for e in permitted if e.kind in ("monster", "objective") and e.alive), default=1)
    carry = next((e for e in allies if e.role_id == 3), None)
    carry_distance = distance(carry) if carry else 1.0
    carry_health = carry.hp_ratio if carry else 0.0
    nearest_enemy = min(enemies, key=distance) if enemies else None
    health_advantage = own.hp_ratio-nearest_enemy.hp_ratio if nearest_enemy else 0.0
    lane_z = (0.2, 0.5, 0.5, 0.8, 0.8)[own.role_id]
    lane_distance = abs(own.z/scale-lane_z)
    role_pair = ((lane_pressure, health_advantage), (resource_distance, lane_pressure),
                 (lane_distance, resource_distance), (near_enemies-near_allies, friendly_tower),
                 (carry_distance, carry_health))[own.role_id]
    return [near_allies, near_enemies, friendly_tower, enemy_tower, lane_pressure, resource_distance, *role_pair]


def build_observation(frame: GameFrame, agent_id: int) -> Observation:
    own = next(e for e in frame.heroes if e.entity_id == agent_id)
    permitted = visible_entities(frame, own)
    permitted.sort(key=lambda e: (e.entity_id != own.entity_id,
                                  math.hypot(e.x - own.x, e.z - own.z), e.entity_id))
    selected = permitted[:MAX_ENTITIES]
    table = np.zeros((MAX_ENTITIES, ENTITY_DIM), np.float32)
    present = np.zeros(MAX_ENTITIES, bool)
    hero_ids = np.zeros(MAX_ENTITIES, np.int64)
    grid = np.zeros((GRID_CHANNELS, GRID_SIZE, GRID_SIZE), np.float32)
    scale = frame.map_size
    kind_index = {"hero": 0, "minion": 1, "monster": 2, "tower": 3, "objective": 4, "base": 5}
    for i, e in enumerate(selected):
        values = [float(e.entity_id == own.entity_id), float(e.camp == own.camp),
                  float(e.camp not in (0, own.camp)), e.x / scale, e.z / scale,
                  (e.x - own.x) / scale, (e.z - own.z) / scale,
                  e.hp_ratio, float(e.alive), e.vx / scale, e.vz / scale,
                  min(e.source_age_ms / 500, 2), e.role_id / 4,
                  sum(v and cd <= 0 for v, cd in zip(e.skill_valid, e.skill_cd_s)) / 5,
                  e.attack_range / scale, float(e.valid)]
        table[i, :16] = values
        table[i, 16 + kind_index[e.kind]] = 1
        present[i] = True
        hero_ids[i] = e.hero_id if e.kind == "hero" else 0
    for e in permitted:
        if not e.alive:
            continue
        x = min(GRID_SIZE - 1, int(e.x / scale * GRID_SIZE))
        z = min(GRID_SIZE - 1, int(e.z / scale * GRID_SIZE))
        ally = e.camp == own.camp
        channel = (0 if ally else 1) if e.kind == "hero" else (
            (2 if ally else 3) if e.kind == "minion" else
            (4 if ally else 5) if e.kind in ("tower", "base") else 6)
        grid[channel, z, x] += e.hp_ratio
        if not ally and e.camp != 0:
            grid[7, max(0, z-1):z+2, max(0, x-1):x+2] += 0.25
    scalar = np.array([min(frame.game_time_s / 1200, 2), own.hp_ratio,
                       float(own.alive), own.x / scale, own.z / scale,
                       min(frame.source_age_ms / 500, 2), min(own.source_age_ms / 500, 2),
                       float(own.can_recall), float(own.can_attack),
                       *[min(cd / 120, 1) if valid else -1
                         for cd, valid in zip(own.skill_cd_s, own.skill_valid)],
                       *role_features(own, permitted, scale)], np.float32)
    targets = np.zeros((9, MAX_ENTITIES + 1), bool)
    direction_active = np.zeros(9, bool)
    direction_active[What.MOVE] = True
    targets[What.NOOP, 0] = True
    if own.alive and own.valid:
        targets[What.MOVE, 0] = True
        targets[What.RECALL, 0] = own.can_recall
        for j, e in enumerate(selected, 1):
            distance = math.hypot(e.x - own.x, e.z - own.z)
            enemy = e.camp != own.camp and e.entity_id != own.entity_id
            targets[What.ATTACK, j] = (own.can_attack and e.alive and enemy and distance <= own.attack_range
                                      and e.source_age_ms + frame.source_age_ms <= 150)
        for k in range(5):
            what = 3 + k
            if not own.skill_valid[k] or own.skill_cd_s[k] > 0:
                continue
            rule = own.skill_targets[k]
            if rule in ("self", "direction"):
                targets[what, 0] = True
                direction_active[what] = rule == "direction"
            elif rule in ("enemy", "ally"):
                for j, e in enumerate(selected, 1):
                    same = e.camp == own.camp
                    allowed = same if rule == "ally" else not same
                    targets[what, j] = (e.alive and allowed and math.hypot(e.x-own.x, e.z-own.z) <= own.skill_ranges[k]
                                       and e.source_age_ms + frame.source_age_ms <= 150)
    return Observation(agent_id, own.role_id, scalar, table, hero_ids, present, grid,
                       targets.any(axis=1), targets, direction_active, [e.entity_id for e in selected])


def batch_observations(observations: list[Observation], device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
    result = {name: torch.as_tensor(np.stack([getattr(o, name) for o in observations]), device=device)
              for name in ("scalar", "entities", "hero_ids", "entity_mask", "grid", "what_mask", "target_mask", "direction_active")}
    result["role"] = torch.tensor([o.role_id for o in observations], device=device)
    return result


def global_features(frame: GameFrame, camp: int) -> np.ndarray:
    """Training critic only. No actor code should call this function."""
    values = []
    for side in (camp, 3 - camp):
        for kind in ("hero", "tower", "base", "minion"):
            entities = [e for e in frame.all_entities() if e.camp == side and e.kind == kind and e.valid]
            values.extend([sum(e.hp_ratio for e in entities) / 5,
                           sum(e.alive for e in entities) / 5])
    values.extend([min(frame.game_time_s / 1200, 2), frame.source_age_ms / 500,
                   sum(e.alive for e in frame.entities if e.kind == "objective") / 5, 1.0])
    return np.asarray(values, np.float32)


def direction_vector(index: int) -> tuple[float, float]:
    angle = index * 2 * math.pi / DIRECTIONS
    return math.cos(angle), math.sin(angle)
