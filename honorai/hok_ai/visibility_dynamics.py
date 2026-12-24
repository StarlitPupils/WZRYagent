"""Summarize visibility state paths without upgrading them to full coverage."""
from __future__ import annotations

from collections import Counter, defaultdict


def _viewer_class(viewer_camp):
    if viewer_camp == 41:
        return "observer"
    if viewer_camp == 0:
        return "neutral"
    return "ordinary"


def _context(record):
    positive_layers = record.get("positive_layers")
    return {
        "visibility_gate_active": record.get("visibility_gate_active"),
        "global_fow_enabled": record.get("global_fow_enabled"),
        "disguise_relation_active": record.get("disguise_relation_active"),
        "force_visible_from_marker": record.get("force_visible_from_marker"),
        "positive_layer_indices": (
            [index for index, value in enumerate(positive_layers) if value]
            if isinstance(positive_layers, list)
            else None
        ),
    }


def analyze_visibility_series(samples):
    """Return identity-checked true/false paths and observed context values.

    Actor identity includes game object ID, Core sequence, configuration and
    camp. A changed identity starts a new series, so object-ID reuse cannot
    manufacture a visibility transition.
    """
    ordered = sorted(samples, key=lambda row: row["sample_index"])
    prior = {}
    paths = defaultdict(list)
    transitions = []
    observations = Counter()
    actor_viewer_identities = set()
    context_values = {
        "visibility_gate_active": set(),
        "global_fow_enabled": set(),
        "disguise_relation_active": set(),
        "force_visible_from_marker": set(),
        "positive_layer_indices": set(),
    }

    for sample in ordered:
        for actor in sample.get("actors") or []:
            object_id = actor.get("game_object_id")
            core_sequence = actor.get("core_sequence")
            config_id = actor.get("config_id")
            camp = actor.get("camp")
            if object_id is None or core_sequence is None:
                continue
            identity = (object_id, core_sequence, config_id, camp)
            for record in actor.get("camp_visibility") or []:
                viewer_camp = record.get("viewer_camp")
                if viewer_camp is None:
                    continue
                key = identity + (viewer_camp,)
                actor_viewer_identities.add(key)
                viewer_class = _viewer_class(viewer_camp)
                value = record.get("visible_for_camp")
                context = _context(record)
                observations[(viewer_class, value)] += 1
                for name, item in context.items():
                    if name == "positive_layer_indices":
                        context_values[name].update(item or [])
                    elif item is not None:
                        context_values[name].add(item)

                path = paths[key]
                if not path or path[-1] != value:
                    path.append(value)

                previous = prior.get(key)
                if (previous is not None and previous["value"] is not None and
                        value is not None and previous["value"] != value):
                    transitions.append({
                        "game_object_id": object_id,
                        "core_sequence": core_sequence,
                        "config_id": config_id,
                        "camp": camp,
                        "viewer_camp": viewer_camp,
                        "viewer_class": viewer_class,
                        "from": previous["value"],
                        "to": value,
                        "from_sample_index": previous["sample_index"],
                        "to_sample_index": sample["sample_index"],
                        "from_host_offset_ms": previous["host_offset_ms"],
                        "to_host_offset_ms": sample["host_offset_ms"],
                        "from_observed_guest_ns": previous["observed_guest_ns"],
                        "to_observed_guest_ns": record.get("observed_guest_ns"),
                        "from_context": previous["context"],
                        "to_context": context,
                    })

                prior[key] = {
                    "value": value,
                    "sample_index": sample["sample_index"],
                    "host_offset_ms": sample["host_offset_ms"],
                    "observed_guest_ns": record.get("observed_guest_ns"),
                    "context": context,
                }

    path_rows = []
    path_counts = Counter()
    transition_counts = Counter()
    direction_counts = Counter()
    for key, path in sorted(paths.items(), key=lambda item: repr(item[0])):
        object_id, core_sequence, config_id, camp, viewer_camp = key
        value_path = tuple(path)
        path_counts[value_path] += 1
        path_rows.append({
            "game_object_id": object_id,
            "core_sequence": core_sequence,
            "config_id": config_id,
            "camp": camp,
            "viewer_camp": viewer_camp,
            "viewer_class": _viewer_class(viewer_camp),
            "state_path": list(value_path),
            "transition_count": max(0, len(value_path) - 1),
        })
    for transition in transitions:
        transition_counts[transition["viewer_class"]] += 1
        direction_counts[(
            transition["viewer_class"],
            transition["from"],
            transition["to"],
        )] += 1

    returning_paths = Counter()
    for value_path, count in path_counts.items():
        for length in (3, 4):
            for start in range(len(value_path) - length + 1):
                segment = value_path[start:start + length]
                if segment[0] == segment[-1] and len(set(segment[:length - 1])) > 1:
                    returning_paths[(length, segment)] += count

    return {
        "sample_count": len(ordered),
        "actor_viewer_pair_count": len(actor_viewer_identities),
        "observation_counts": {
            f"{viewer_class}:{str(value).lower()}": count
            for (viewer_class, value), count in sorted(
                observations.items(), key=lambda item: repr(item[0]))
        },
        "transitions": transitions,
        "transition_counts": dict(sorted(transition_counts.items())),
        "direction_counts": {
            f"{viewer_class}:{str(origin).lower()}->{str(destination).lower()}": count
            for (viewer_class, origin, destination), count in sorted(
                direction_counts.items(), key=lambda item: repr(item[0]))
        },
        "returning_state_path_counts": {
            f"length_{length}:{'>'.join(str(value).lower() for value in segment)}": count
            for (length, segment), count in sorted(
                returning_paths.items(), key=lambda item: repr(item[0]))
        },
        "state_paths": path_rows,
        "observed_context_values": {
            name: sorted(values, key=lambda value: repr(value))
            for name, values in context_values.items()
        },
        "full_visibility_dynamic_matrix_complete": False,
    }
