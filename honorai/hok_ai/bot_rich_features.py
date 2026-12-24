"""Expanded native policy input; every scalar carries a separate known-value mask."""
import math
import numpy as np

from .bot_observation import actors,distance,features,identity,position,enemy_buildings
from .observation_views import NativeFrame
from .cooldown_quality import feature_value

SCHEMA='native-policy-rich-v1-128'
DIM=128
SLOTS=(0,1,2,3,5,6,7)
BASE_NAMES=('hp_fraction','energy_fraction','level','gold','match_time','enemy_dx','enemy_dz',
            'enemy_count','ally_count','nearby_enemy_count','nearby_ally_count','effect_count','no_move',
            'skill_1_cd','skill_2_cd','skill_3_cd')
NAMES=BASE_NAMES+tuple(f'slot_{slot}_{name}' for slot in SLOTS
    for name in ('cooldown','level','enabled','unloaded','can_level_up'))+(
    'in_battle','own_x','own_z','enemy_hero_distance','enemy_hero_hp','ally_hero_distance','ally_hero_hp',
    'enemy_minion_distance','enemy_structure_distance','nearby_enemy_structures','neutral_distance','neutral_hp',
    'summoner_config_id')
assert len(NAMES)==64


def validate_vector(value):
    result=np.asarray(value,dtype=np.float32)
    if result.shape!=(DIM,) or not np.isfinite(result).all():raise ValueError('Invalid expanded policy features')
    masks=result[64:]
    if not np.isin(masks,[0,1]).all() or np.any(result[:64][masks==0]!=0):
        raise ValueError('Expanded feature values disagree with known-value masks')
    return result


def finite(value):return type(value) in (int,float) and math.isfinite(value)
def boolean(value):return float(value) if type(value) is bool else None
def scaled(value,scale):return value/scale if finite(value) and value>=0 else None
def health(actor):
    if not actor:return None
    hp,maximum=actor.get('hp'),actor.get('max_hp')
    return hp/maximum if finite(hp) and finite(maximum) and 0<=hp<=maximum and maximum>0 else None


def rich_features(frame,own):
    own_key=identity(own);key=(own_key,id(own))
    cached=frame._rich_vectors if isinstance(frame,NativeFrame) else None
    if cached is not None and key in cached:return cached[key].copy()
    legacy=features(frame,own);values=legacy[:16].tolist();known=legacy[16:].tolist()
    def add(value):
        valid=finite(value)
        values.append(max(-4,min(4,value)) if valid else 0.)
        known.append(float(valid))
    slots={}
    for slot in SLOTS:
        rows=[s for s in own.get('client_skills') or [] if s and s.get('core_slot')==slot]
        s=rows[0] if len(rows)==1 else {};slots[slot]=s
        for value in (scaled(feature_value(own,s),120000),scaled(s.get('level'),3),
                      boolean(s.get('is_enabled')),boolean(s.get('is_unloaded')),boolean(s.get('can_level_up'))):add(value)
    camp=own['camp'];sign=1 if camp==1 else -1;permitted=actors(frame)
    live=[e for e in permitted if finite(e.get('hp')) and e['hp']>0 and identity(e)!=own_key]
    nearest=lambda rows:min(rows,key=lambda e:distance(own,e),default=None)
    enemy=nearest([e for e in live if e['kind']=='heroes' and e['camp'] in (1,2) and e['camp']!=camp])
    ally=nearest([e for e in live if e['kind']=='heroes' and e['camp']==camp])
    minion=nearest([e for e in live if e.get('actor_type_raw')==1 and e['camp'] in (1,2) and e['camp']!=camp])
    neutral=nearest([e for e in live if e['camp']==0 and e.get('actor_type_raw')==1])
    buildings=enemy_buildings(frame,camp)
    tower=nearest(buildings)
    pos=position(own)
    extra=(boolean((own.get('client_control') or {}).get('is_in_battle')),
           sign*pos[0]/60000 if pos else None,sign*pos[2]/60000 if pos else None,
           distance(own,enemy)/60000 if enemy else None,health(enemy),
           distance(own,ally)/60000 if ally else None,health(ally),
           distance(own,minion)/60000 if minion else None,distance(own,tower)/60000 if tower else None,
           sum(distance(own,e)<25000 for e in buildings)/5,
           distance(own,neutral)/60000 if neutral else None,health(neutral),
           scaled(slots[6].get('config_id'),100000))
    for value in extra:add(value)
    result=np.asarray(values+known,dtype=np.float32)
    if cached is not None:
        cached[key]=result;return result.copy()
    return result
