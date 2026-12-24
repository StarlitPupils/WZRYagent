"""Conservative analysis of one ordinary UI skill gesture.

The functions in this module operate on already decoded observations.  They
connect cooldown, target health and position evidence only when the same actor
identity is present on both sides of the input.  A successful connection does
not by itself prove that the game server accepted the command.
"""
from __future__ import annotations

import math


IDENTITY_KEYS = (
    "game_object_id",
    "core_sequence",
    "config_id",
    "camp",
)


def identity_matches(left, right):
    """Return true only for a complete, equal actor identity."""
    if not left or not right:
        return False
    for key in IDENTITY_KEYS:
        if left.get(key) is None or left.get(key) != right.get(key):
            return False
    return True


def _position(value):
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    if not all(isinstance(item, int) for item in value[:3]):
        return None
    return value[0], value[1], value[2]


def displacement(before, after):
    """Return the world x/z displacement, or None for an invalid position."""
    start = _position(before)
    end = _position(after)
    if start is None or end is None:
        return None
    return end[0] - start[0], end[2] - start[2]


def vector_metrics(vector, toward):
    """Return length and cosine without normalizing a zero-length vector."""
    if vector is None or toward is None:
        return {"length": None, "cosine": None}
    length = math.hypot(*vector)
    target_length = math.hypot(*toward)
    cosine = None
    if length > 0 and target_length > 0:
        cosine = (vector[0] * toward[0] + vector[1] * toward[1]) / (
            length * target_length)
    return {"length": length, "cosine": cosine}


def _same_slot(slot, core_slot):
    return slot is not None and slot.get("core_slot") == core_slot


def analyze_skill_execution(
        samples,
        self_identity,
        target_identity,
        *,
        core_slot,
        input_index,
        minimum_displacement=500,
        minimum_direction_cosine=0.8,
        minimum_target_displacement=100):
    """Summarize a single skill gesture from normalized decoded samples.

    Each sample must contain ``sample_index``, ``host_offset_ms``,
    ``self_position_raw``, ``self_slot`` and optional ``target_hp`` /
    ``target_position_raw``.  The target fields are only accepted when the
    same target identity is recorded in the sample.
    """
    ordered = sorted(samples, key=lambda row: row["sample_index"])
    if not ordered:
        raise ValueError("No skill samples")
    if not 0 <= input_index < len(ordered):
        raise ValueError("input_index is out of bounds")

    slot_rows = []
    target_hp_rows = []
    target_effect_rows = []
    for row in ordered:
        if row.get("self_identity") and not identity_matches(
                row["self_identity"], self_identity):
            continue
        slot = row.get("self_slot")
        if _same_slot(slot, core_slot):
            slot_rows.append({
                "sample_index": row["sample_index"],
                "host_offset_ms": row.get("host_offset_ms"),
                "cooldown_ms": slot.get("cooldown_ms"),
                "is_cd_ready": slot.get("is_cd_ready"),
                "target_object_id": slot.get("target_object_id"),
            })
        if (row.get("target_identity") and
                identity_matches(row["target_identity"], target_identity)):
            if row.get("target_hp") is not None:
                target_hp_rows.append({
                    "sample_index": row["sample_index"],
                    "host_offset_ms": row.get("host_offset_ms"),
                    "hp": row["target_hp"],
                    "position_raw": row.get("target_position_raw"),
                })
            if row.get("target_effects") is not None:
                target_effect_rows.append({
                    "sample_index": row["sample_index"],
                    "effects": row["target_effects"],
                })

    before_slots = [row for row in slot_rows
                    if row["sample_index"] <= input_index]
    after_slots = [row for row in slot_rows
                   if row["sample_index"] > input_index]
    ready_before = next(
        (row for row in reversed(before_slots)
         if row["is_cd_ready"] is True and row["cooldown_ms"] == 0),
        None,
    )
    cooldown_after = next(
        (row for row in after_slots
         if row["is_cd_ready"] is False and (row["cooldown_ms"] or 0) > 0),
        None,
    )
    cooldown_transition = None
    if ready_before is not None and cooldown_after is not None:
        cooldown_transition = {
            "ready_sample_index": ready_before["sample_index"],
            "cooldown_sample_index": cooldown_after["sample_index"],
            "ready_cooldown_ms": ready_before["cooldown_ms"],
            "cooldown_ms": cooldown_after["cooldown_ms"],
            "ready_target_object_id": ready_before["target_object_id"],
            "cooldown_target_object_id": cooldown_after["target_object_id"],
        }

    hp_before = [row for row in target_hp_rows
                 if row["sample_index"] <= input_index]
    hp_after = [row for row in target_hp_rows
                if row["sample_index"] > input_index]
    target_hp_drop = None
    target_hp_before = None
    target_hp_after = None
    target_hp_drop_verified = False
    if hp_before and hp_after:
        target_hp_before = hp_before[-1]["hp"]
        target_hp_after = hp_after[0]["hp"]
        target_hp_drop = target_hp_before - target_hp_after
        target_hp_drop_verified = target_hp_drop > 0

    pre_hp_drop = None
    if len(hp_before) >= 2:
        pre_hp_drop = hp_before[-2]["hp"] - hp_before[-1]["hp"]

    self_before = next(
        (row for row in reversed(ordered)
         if row["sample_index"] <= input_index and
         row.get("self_position_raw")),
        None,
    )
    self_after_rows = [
        row for row in ordered
        if row["sample_index"] > input_index and
        row.get("self_position_raw")
    ]
    self_after = None
    movement = None
    direction = None
    if self_before is not None and self_after_rows:
        candidates = []
        for row in self_after_rows:
            candidate = displacement(
                self_before["self_position_raw"],
                row["self_position_raw"],
            )
            if candidate is not None:
                candidates.append(candidate)
        if candidates:
            movement = max(candidates, key=lambda item: math.hypot(*item))
            self_after = next(
                row for row in self_after_rows
                if displacement(
                    self_before["self_position_raw"],
                    row["self_position_raw"]) == movement)
        target_position = None
        if hp_before:
            target_position = hp_before[-1]["position_raw"]
        if target_position is not None:
            target_position = _position(target_position)
        start = _position(self_before["self_position_raw"])
        if start is not None and target_position is not None:
            direction = (target_position[0] - start[0],
                         target_position[2] - start[2])
    metrics = vector_metrics(movement, direction)
    directional_displacement_verified = bool(
        metrics["length"] is not None and
        metrics["length"] >= minimum_displacement and
        metrics["cosine"] is not None and
        metrics["cosine"] >= minimum_direction_cosine)

    target_before_position = None
    if hp_before:
        target_before_position = _position(hp_before[-1]["position_raw"])
    target_after_positions = [
        _position(row["position_raw"])
        for row in hp_after
        if row.get("position_raw") is not None
    ]
    target_after_positions = [
        position for position in target_after_positions
        if position is not None
    ]
    target_displacement = None
    target_vertical_displacement = None
    target_position_change_verified = False
    if target_before_position is not None and target_after_positions:
        target_vectors = [
            (position[0] - target_before_position[0],
             position[1] - target_before_position[1],
             position[2] - target_before_position[2])
            for position in target_after_positions
        ]
        target_displacement = max(
            math.hypot(vector[0], vector[2]) for vector in target_vectors)
        target_vertical_displacement = max(
            vector[1] for vector in target_vectors)
        target_position_change_verified = (
            target_displacement >= minimum_target_displacement or
            target_vertical_displacement >= minimum_target_displacement)

    effects_before = [
        effect
        for row in target_effect_rows
        if row["sample_index"] <= input_index
        for effect in row["effects"]
    ]
    effects_after = [
        effect
        for row in target_effect_rows
        if row["sample_index"] > input_index
        for effect in row["effects"]
    ]
    before_effect_keys = {
        (effect.get("config_id"), effect.get("instance_id"))
        for effect in effects_before
    }
    new_effects = [
        effect for effect in effects_after
        if (effect.get("config_id"), effect.get("instance_id")) not in
        before_effect_keys
    ]
    new_hard_control_observations = []
    for row in target_effect_rows:
        if row["sample_index"] <= input_index:
            continue
        for effect in row["effects"]:
            if (effect.get("control_effect_type") == "hard" and
                    (effect.get("config_id"), effect.get("instance_id")) not in
                    before_effect_keys):
                new_hard_control_observations.append({
                    "sample_index": row["sample_index"],
                    **effect,
                })
    new_hard_control_verified = bool(new_hard_control_observations)
    new_hard_control = (
        new_hard_control_observations[0]
        if new_hard_control_observations else None)

    target_object_observed = None
    if cooldown_transition is not None:
        target_object_observed = cooldown_transition[
            "cooldown_target_object_id"]
    target_object_match_verified = (
        target_object_observed == target_identity.get("game_object_id"))

    skill_effect_applied_to_target_verified = bool(
        cooldown_transition is not None and
        (target_hp_drop_verified or target_position_change_verified or
         new_hard_control_verified) and
        directional_displacement_verified)

    return {
        "core_slot": core_slot,
        "input_sample_index": input_index,
        "slot_observations": len(slot_rows),
        "target_hp_observations": len(target_hp_rows),
        "cooldown_transition": cooldown_transition,
        "target_hp_before": target_hp_before,
        "target_hp_after": target_hp_after,
        "target_hp_drop": target_hp_drop,
        "prior_target_hp_drop": pre_hp_drop,
        "self_displacement": (
            list(movement) if movement is not None else None),
        "self_displacement_length": metrics["length"],
        "direction_toward_target_cosine": metrics["cosine"],
        "target_object_id_observed": target_object_observed,
        "target_object_match_verified": target_object_match_verified,
        "target_horizontal_displacement": target_displacement,
        "target_vertical_displacement": target_vertical_displacement,
        "target_position_change_verified": target_position_change_verified,
        "new_target_effect_config_ids": sorted({
            effect.get("config_id") for effect in new_effects
            if effect.get("config_id") is not None}),
        "new_target_hard_control_effect": new_hard_control,
        "new_target_hard_control_effect_observations": (
            new_hard_control_observations),
        "new_target_hard_control_effect_verified": (
            new_hard_control_verified),
        "cooldown_transition_verified": cooldown_transition is not None,
        "target_hp_drop_verified": target_hp_drop_verified,
        "directional_displacement_verified": (
            directional_displacement_verified),
        "skill_effect_applied_to_target_verified": (
            skill_effect_applied_to_target_verified),
        "target_selection_stage_complete": False,
        "direction_stage_complete": False,
        "full_input_command_verified": False,
        "explicit_game_input_rejection_event_verified": False,
        "server_input_acknowledgement_verified": False,
        "atomic_snapshot": False,
        "target_writes": False,
    }
