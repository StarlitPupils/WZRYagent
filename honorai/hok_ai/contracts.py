from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Any

SCHEMA_VERSION = 1
FEATURE_SCHEMA = "entities-v2-role8-hero8192-24x24"
ROLES = ("clash", "jungle", "mid", "farm", "roam")
MACROS = ("farm_lane", "push", "defend", "rotate", "gank", "invade",
          "contest_objective", "group", "peel", "retreat", "reset")


class What(IntEnum):
    NOOP = 0
    MOVE = 1
    ATTACK = 2
    SKILL_1 = 3
    SKILL_2 = 4
    SKILL_3 = 5
    SKILL_4 = 6
    SUMMONER = 7
    RECALL = 8


@dataclass
class Entity:
    entity_id: int
    camp: int
    kind: str
    x: float
    z: float
    hp: float
    max_hp: float
    hero_id: int = 0
    role_id: int = 0
    y: float = 0.0
    alive: bool = True
    visible_to: list[int] = field(default_factory=list)
    skill_cd_s: list[float] = field(default_factory=lambda: [0.0] * 5)
    skill_valid: list[bool] = field(default_factory=lambda: [False] * 5)
    skill_targets: list[str] = field(default_factory=lambda: ["unknown"] * 5)
    skill_ranges: list[float] = field(default_factory=lambda: [0.0] * 5)
    attack_range: float = 0.0
    can_attack: bool = False
    can_recall: bool = False
    source_age_ms: float = 0.0
    valid: bool = True
    vx: float = 0.0
    vz: float = 0.0

    @property
    def hp_ratio(self) -> float:
        return self.hp / self.max_hp if self.max_hp > 0 else 0.0


@dataclass
class GameFrame:
    match_id: str
    frame_id: int
    monotonic_ns: int
    game_time_s: float
    patch_version: str
    sim_version: str
    heroes: list[Entity]
    entities: list[Entity] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION
    map_size: float = 100.0
    source_age_ms: float = 0.0
    validity_mask: int = 1
    winner: int | None = None
    terminated: bool = False
    truncated: bool = False
    received_ns: int = field(default_factory=time.monotonic_ns)

    def all_entities(self) -> list[Entity]:
        return self.heroes + self.entities

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict, *, received_now: bool = False) -> GameFrame:
        value = dict(value)
        value["heroes"] = [Entity(**e) for e in value["heroes"]]
        value["entities"] = [Entity(**e) for e in value.get("entities", [])]
        if received_now:
            value["received_ns"] = time.monotonic_ns()
        return cls(**value)


@dataclass
class AgentAction:
    macro: int = 0
    what: int = 0
    target: int = 0  # Entity-table slot; zero means no target.
    direction: int = 0


@dataclass
class ActionCommand:
    match_id: str
    agent_id: int
    source_frame_id: int
    seq_id: int
    deadline_ns: int
    action: AgentAction
    target_entity_id: int = 0
    hold_ms: float = 100.0

    def to_dict(self) -> dict:
        return asdict(self)


class FrameError(ValueError):
    pass


class FrameNormalizer:
    """Validate at the boundary; never turn missing data into valid skills."""

    def __init__(self):
        self.previous: GameFrame | None = None
        self.accepted = 0
        self.rejected = 0

    def accept(self, frame: GameFrame) -> GameFrame:
        try:
            self._validate(frame)
        except (ValueError, TypeError) as exc:
            self.rejected += 1
            raise FrameError(str(exc)) from exc
        previous = self.previous
        if previous and previous.match_id == frame.match_id:
            old = {e.entity_id: e for e in previous.all_entities()}
            dt = frame.game_time_s - previous.game_time_s
            for entity in frame.all_entities():
                before = old.get(entity.entity_id)
                # Identity changes invalidate history rather than mixing two heroes.
                if before and before.hero_id == entity.hero_id and before.camp == entity.camp and dt > 0:
                    entity.vx = (entity.x - before.x) / dt
                    entity.vz = (entity.z - before.z) / dt
                else:
                    entity.vx = entity.vz = 0.0
        self.previous = frame
        self.accepted += 1
        return frame

    def _validate(self, f: GameFrame) -> None:
        if f.schema_version != SCHEMA_VERSION:
            raise FrameError("Unsupported schema_version")
        if not f.match_id or not f.patch_version or not f.sim_version:
            raise FrameError("Missing match/patch/simulator identity")
        if not math.isfinite(f.map_size) or f.map_size <= 0 or not f.validity_mask:
            raise FrameError("Invalid map_size or validity_mask")
        if f.frame_id < 0 or f.monotonic_ns < 0 or not math.isfinite(f.game_time_s) or f.game_time_s < 0:
            raise FrameError("Invalid frame clock")
        if not math.isfinite(f.source_age_ms) or f.source_age_ms < 0:
            raise FrameError("Invalid frame source_age_ms")
        if f.winner not in (None, 0, 1, 2) or (f.winner is not None and not f.terminated):
            raise FrameError("Winner requires a terminal frame")
        p = self.previous
        if p and p.match_id == f.match_id:
            if f.frame_id <= p.frame_id or f.game_time_s < p.game_time_s or f.monotonic_ns < p.monotonic_ns:
                raise FrameError("Duplicate/out-of-order frame or clock regression")
            if (p.patch_version, p.sim_version, p.map_size) != (f.patch_version, f.sim_version, f.map_size):
                raise FrameError("Version or coordinate domain changed during match")
        ids: set[int] = set()
        roles: set[tuple[int, int]] = set()
        for e in f.all_entities():
            if e.entity_id <= 0 or e.entity_id in ids:
                raise FrameError("Entity IDs must be positive and unique")
            ids.add(e.entity_id)
            if e.kind not in ("hero", "minion", "monster", "tower", "objective", "base"):
                raise FrameError("Unknown entity kind")
            if e.camp not in (0, 1, 2) or not 0 <= e.role_id < 5:
                raise FrameError("Invalid camp or role")
            if e.kind == "hero":
                if not isinstance(e.hero_id, int) or not 1 <= e.hero_id < 8192:
                    raise FrameError("Hero ID outside feature vocabulary 1..8191")
                key = (e.camp, e.role_id)
                if e.camp == 0 or key in roles:
                    raise FrameError("Duplicate role within camp")
                roles.add(key)
            numeric = [e.x, e.y, e.z, e.hp, e.max_hp, e.attack_range, e.source_age_ms,
                       *e.skill_cd_s, *e.skill_ranges]
            if not all(math.isfinite(v) for v in numeric):
                raise FrameError("Non-finite entity field")
            if not 0 <= e.hp <= e.max_hp or e.max_hp <= 0 or e.alive != (e.hp > 0):
                raise FrameError("HP/alive inconsistency")
            if not 0 <= e.x <= f.map_size or not 0 <= e.z <= f.map_size:
                raise FrameError("Coordinates outside declared map")
            if e.source_age_ms < 0 or e.attack_range < 0:
                raise FrameError("Invalid entity age/range")
            if any(len(v) != 5 for v in (e.skill_cd_s, e.skill_valid, e.skill_targets, e.skill_ranges)):
                raise FrameError("Exactly five canonical skill slots required")
            if any(v < 0 or v > 3600 for v in e.skill_cd_s) or any(v < 0 for v in e.skill_ranges):
                raise FrameError("Invalid cooldown/range")
            if any(v not in ("enemy", "ally", "self", "direction", "unknown") for v in e.skill_targets):
                raise FrameError("Unknown skill target rule")
            if any(c not in (1, 2) for c in e.visible_to):
                raise FrameError("Invalid visibility camp")
        if any(e.kind != "hero" for e in f.heroes) or any(e.kind == "hero" for e in f.entities):
            raise FrameError("Heroes/entities collections disagree with kinds")
