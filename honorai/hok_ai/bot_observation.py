"""Native observations for bot matches; unknown fields never become defaults in GameFrame."""
from __future__ import annotations

import math
import numpy as np
from .observation_views import NativeFrame
from .cooldown_quality import feature_value

FEATURE_SCHEMA = 'native-bot-local-v1-32'
FEATURE_DIM = 32


def identity(entity):
    return (entity.get('game_object_id'),entity.get('managed_core_sequence'),
            entity.get('presentation_config_id'),entity.get('camp'))


def position(entity):
    value = entity.get('position_raw')
    if (entity.get('placement_hint') != 'world_coordinate_candidate' or value is None or
            len(value) != 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in value)):
        return None
    return value


def actors(frame):
    """Deduplicate only the decision view; callers archive every source record."""
    if isinstance(frame,NativeFrame) and frame._actor_view is not None:return list(frame._actor_view)
    result = {}
    for entity in sorted(frame['entities'], key=lambda e: e['kind'] != 'heroes'):
        key = identity(entity)
        if any(v is None for v in key) or position(entity) is None:
            continue
        result.setdefault(key, entity)
    values=list(result.values())
    if isinstance(frame,NativeFrame):frame._actor_view=tuple(values)
    return values


def distance(a, b):
    return math.hypot(a['position_raw'][0]-b['position_raw'][0], a['position_raw'][2]-b['position_raw'][2])


def sorted_heroes(frame):
    if isinstance(frame,NativeFrame) and frame._sorted_heroes is not None:return frame._sorted_heroes
    result=tuple(sorted((a for a in actors(frame) if a['kind']=='heroes' and a['camp'] in (1,2)),key=identity))
    if isinstance(frame,NativeFrame):frame._sorted_heroes=result
    return result


def enemy_buildings(frame,camp):
    if isinstance(frame,NativeFrame) and camp in frame._enemy_buildings:return frame._enemy_buildings[camp]
    result={}
    for e in frame['entities']:
        p=position(e)
        if e.get('actor_type_raw')!=2 or e.get('camp') not in (1,2) or e['camp']==camp or p is None:continue
        hp=e.get('hp')
        if type(hp) in (int,float) and math.isfinite(hp) and hp<=0:continue
        result.setdefault((e['camp'],e.get('config_id'),p[0],p[2]),e)
    values=tuple(result.values())
    if isinstance(frame,NativeFrame):frame._enemy_buildings[camp]=values
    return values


def active(entity):
    control = entity.get('client_control')
    return bool(control is not None and control.get('is_dead') is False and
                entity.get('hp') is not None and entity['hp'] > 0 and position(entity) is not None)


def features(frame, own):
    permitted = actors(frame)  # Explicit all-collected-information experiment requested by user.
    own_key=identity(own)
    camp, pos = own['camp'], own['position_raw']
    sign = 1 if camp == 1 else -1
    enemies = [e for e in permitted if e['camp'] not in (0, camp) and e.get('hp', 0) is not None and e['hp'] > 0]
    allies = [e for e in permitted if e['camp'] == camp and identity(e) != own_key]
    target = min(enemies, key=lambda e: distance(own, e), default=None)
    values = own.get('client_values') or {}
    energy = own.get('client_energy') or {}
    control = own.get('client_control') or {}
    skills = {s['core_slot']: s for s in own.get('client_skills') or [] if s}
    effects = own.get('core_effects')
    hp, maximum = own.get('hp'), own.get('max_hp')
    scalar = [hp/maximum if hp is not None and maximum and maximum > 0 else None,
              energy.get('current', 0)/energy['maximum'] if energy.get('maximum', 0) > 0 else None,
              values['level']/15 if values.get('level') is not None else None,
              values['gold']/20000 if values.get('gold') is not None else None,
              (frame['match_clock_seconds']/1800) if frame.get('match_clock_seconds') is not None else None,
              sign*(target['position_raw'][0]-pos[0])/60000 if target else None,
              sign*(target['position_raw'][2]-pos[2])/60000 if target else None,
              len(enemies)/20, len(allies)/20,
              sum(distance(own, e) < 12000 for e in enemies)/10,
              sum(distance(own, e) < 12000 for e in allies)/10,
              len(effects)/32 if effects is not None else None,
              float(control['no_move']) if 'no_move' in control else None]
    scalar += [feature_value(own,skills.get(s))/60000 if feature_value(own,skills.get(s)) is not None else None for s in (1, 2, 3)]
    return np.asarray([0 if v is None else max(-4, min(4, v)) for v in scalar] +
                      [float(v is not None) for v in scalar], dtype=np.float32)


def context(frame, expected_hero):
    heroes = [e for e in actors(frame) if e.get('relation_to_self') == 'self' and e['kind'] == 'heroes']
    if len(heroes) != 1:
        return None, 'self_identity_missing_or_ambiguous'
    own = heroes[0]
    if own['presentation_config_id'] != expected_hero:
        return own, 'selected_hero_differs_from_binding'
    clock = frame.get('match_clock')
    if clock is None or clock['paused']:
        return own, 'match_clock_missing_or_paused'
    if not active(own):
        return own, 'self_dead_or_state_unknown'
    return own, None
