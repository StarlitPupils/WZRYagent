"""Conservative match-local opponent roles inferred from observable evidence."""
from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path

from .bot_observation import actors,active,distance,identity

SCHEMA='opponent-role-evidence-v1'
SMITE_IDS=(80104,80116)
ROLES=('clash','jungle','mid','farm','roam')


@lru_cache(maxsize=1)
def support_item_ids():
    path=Path(__file__).resolve().parents[1]/'configs/official_support_items_20261020.json'
    if not path.is_file():return frozenset()
    value=json.loads(path.read_text(encoding='utf-8'))
    return frozenset(r['item_id'] for r in value['items'] if r['item_type']==7)


def support_equipment(actor):
    equipment=actor.get('client_equipment')
    if not isinstance(equipment,dict) or equipment.get('layout_checked') is not True:return None
    ids=equipment.get('ids')
    if not isinstance(ids,list) or len(ids)>6 or any(type(i) is not int or not 0<=i<=65535 for i in ids):return None
    known=support_item_ids()
    return bool(set(ids)&known) if known else None


def lane_at(actor,farm_side):
    x,_,z=actor['position_raw']
    # Exclude fountains, river gathering and interior jungle. The outer lane
    # names come from captured lane-specific neutral anchors, not hero names.
    if math.hypot(x,z)<15000 or (x*z>0 and min(abs(x),abs(z))>42000):return None
    if abs(x-z)<=6500:return 'mid'
    if max(abs(x),abs(z))<33000 or abs(x-z)<24000 or farm_side is None:return None
    return 'farm' if (1 if x-z>0 else -1)==farm_side else 'clash'


def summoner(actor):
    rows=[s for s in actor.get('client_skills') or [] if s and s.get('core_slot')==6]
    return rows[0].get('config_id') if len(rows)==1 else None


class RoleTracker:
    def __init__(self,role,settings=None):
        if role not in ROLES:raise ValueError('Unsupported opponent focus role')
        self.role=role;self.settings=dict(settings or {});self.resume=None;self.reset()

    def set_resume(self,value):
        if (not isinstance(value,dict) or value.get('role')!=self.role or
                not isinstance(value.get('scope'),list) or len(value['scope'])!=2 or
                not isinstance(value.get('identity'),list) or len(value['identity'])!=4 or
                any(type(x) is not int or x<0 for x in value['scope']+value['identity']) or
                value.get('basis') not in ('unique_observed_smite_slot_proxy','unique_observed_support_equipment_proxy','sustained_observed_lane_position_proxy')):
            raise ValueError('Invalid scoped opponent role resume')
        self.resume=dict(value)

    def reset(self):
        self.scope=None;self.tick=None;self.stats={};self.assignment=None;self.basis=None
        self.candidate=None;self.streak=0;self.samples=Counter()
        self.lane_stats={};self.farm_side=None;self.equipment_observed=0

    def lane_candidate(self,frame,heroes,dt,tick):
        for a in actors(frame):
            if a.get('config_id')==164101:
                delta=a['position_raw'][0]-a['position_raw'][2]
                if abs(delta)>10000:self.farm_side=1 if delta>0 else -1
        eligible={identity(a) for a in heroes if summoner(a) is not None and summoner(a) not in SMITE_IDS and support_equipment(a) is False}
        if self.assignment in eligible:return self.assignment
        if tick>240000:return None
        for a in heroes:
            key=identity(a)
            if summoner(a) is None or summoner(a) in SMITE_IDS or support_equipment(a) is not False or not active(a):continue
            current=lane_at(a,self.farm_side)
            if current is None:continue
            s=self.lane_stats.setdefault(key,{'lanes':Counter(),'observed_ms':0,'last_tick':tick})
            if 80<=dt<=1500:
                s['lanes'][current]+=dt;s['observed_ms']+=dt;s['last_tick']=tick
        # Role discovery uses early sustained laning, not a late teamfight.
        ranked=[]
        for key,s in self.lane_stats.items():
            if key not in eligible or tick-s['last_tick']>5000:continue
            if s['observed_ms']<15000:continue
            duration=s['lanes'][self.role];fraction=duration/s['observed_ms']
            if fraction>=.75 and duration>=15000:ranked.append((fraction,key))
        return ranked[0][1] if len(ranked)==1 else None

    def observe(self,frame):
        clock=frame.get('match_clock')
        scope=(frame['session_id'],clock['source_identity']) if clock else None
        tick=clock['logic_tick_ms'] if clock else None
        if scope!=self.scope or (tick is not None and self.tick is not None and tick<self.tick):
            self.reset();self.scope=scope
        if not clock or clock['paused'] or frame.get('self_camp') not in (1,2):
            self.assignment=None;self.candidate=None;self.streak=0;return set()
        if tick==self.tick:return {self.assignment} if self.assignment else set()
        dt=tick-self.tick if self.tick is not None else 0;self.tick=tick
        heroes=[a for a in actors(frame) if a['kind']=='heroes' and a['camp']==3-frame['self_camp']]
        present={identity(a):a for a in heroes}
        if self.resume is not None:
            r=self.resume;self.resume=None;key=tuple(r['identity']);actor=present.get(key)
            if r['scope']==list(scope) and actor is not None:
                eligible=(summoner(actor) in SMITE_IDS if self.role=='jungle' else support_equipment(actor) is True if self.role=='roam' else
                          summoner(actor) is not None and summoner(actor) not in SMITE_IDS and support_equipment(actor) is False)
                if eligible:self.assignment=key;self.candidate=key;self.streak=3;self.basis=r['basis']
        smiters=[a for a in heroes if summoner(a) in SMITE_IDS]
        if self.role=='jungle':
            chosen=identity(smiters[0]) if len(smiters)==1 else None
            basis='unique_observed_smite_slot_proxy' if chosen else None
        elif self.role=='roam' and self.settings.get('require_support_equipment'):
            equipped=[a for a in heroes if summoner(a) not in SMITE_IDS and support_equipment(a) is True]
            self.equipment_observed=sum(support_equipment(a) is not None for a in heroes)
            chosen=identity(equipped[0]) if len(equipped)==1 else None
            basis='unique_observed_support_equipment_proxy' if chosen else None
        elif self.role in ('farm','mid','clash'):
            chosen=self.lane_candidate(frame,heroes,dt,tick)
            basis='sustained_observed_lane_position_proxy' if chosen else None
        else:
            # No hero-name shortcut: sustained escort, pressure and lower income are
            # required. These are behavioral proxies, not verified room positions.
            neutrals=[a for a in actors(frame) if a['camp']==0 and a.get('actor_type_raw')==1 and (a.get('hp') or 0)>0]
            enemies=[a for a in actors(frame) if a['kind']=='heroes' and a['camp']==frame['self_camp'] and active(a)]
            for actor in heroes:
                key=identity(actor);gold=(actor.get('client_values') or {}).get('incoming_gold')
                if not active(actor) or summoner(actor) is None or summoner(actor) in SMITE_IDS:continue
                allies=[a for a in heroes if identity(a)!=key and active(a)]
                ally=min(allies,key=lambda a:distance(actor,a),default=None)
                old=self.stats.get(key)
                if not old or not 80<=dt<=1500 or gold is None or gold<old['last_gold']:
                    self.stats[key]={'observed_ms':0,'escort_ms':0,'pressure_ms':0,'neutral_ms':0,
                        'first_gold':gold,'last_gold':gold if gold is not None else 0,'partners':Counter()}
                    continue
                old['last_gold']=gold
                if old['first_gold'] is None:old['first_gold']=gold;continue
                old['observed_ms']+=dt
                if ally and distance(actor,ally)<=8500:
                    old['escort_ms']+=dt;old['partners'][identity(ally)]+=dt
                    if any(distance(ally,e)<=12000 for e in enemies):old['pressure_ms']+=dt
                if any(distance(actor,e)<5000 for e in neutrals):old['neutral_ms']+=dt
            ranked=[]
            for key,s in self.stats.items():
                if key not in present or s['observed_ms']<30000 or s['first_gold'] is None:continue
                partner=s['partners'].most_common(1)
                peer=self.stats.get(partner[0][0]) if partner else None
                # Compare equal observation windows, and require meaningful income.
                if not peer or peer['first_gold'] is None or abs(peer['observed_ms']-s['observed_ms'])>2000:continue
                income=s['last_gold']-s['first_gold'];peer_income=peer['last_gold']-peer['first_gold']
                escort=s['escort_ms']/s['observed_ms'];pressure=s['pressure_ms']/s['observed_ms']
                if peer_income<100 or income<0 or income>.75*peer_income:continue
                if escort<.8 or pressure<.2 or s['neutral_ms']/s['observed_ms']>.1:continue
                ranked.append((escort+pressure,key))
            ranked.sort(reverse=True)
            chosen=ranked[0][1] if ranked and (len(ranked)==1 or ranked[0][0]-ranked[1][0]>=.2) else None
            basis='sustained_escort_pressure_low_income_proxy' if chosen else None
        self.streak=self.streak+1 if chosen is not None and chosen==self.candidate else int(chosen is not None)
        self.candidate=chosen
        self.assignment=chosen if self.streak>=3 else None;self.basis=basis if self.assignment else None
        if self.assignment:self.samples[self.assignment]+=1
        return {self.assignment} if self.assignment else set()

    def report(self):
        return {'schema':SCHEMA,'role':self.role,'status':'identified_proxy' if self.assignment else 'unknown_record_only',
            'actor_identity':list(self.assignment) if self.assignment else None,'basis':self.basis,
            'candidate_streak':self.streak,'role_verified':False,'confidence_calibrated':False,
            'minimum_support_behavior_ms':30000,'observed_candidates':len(self.stats),
            'support_equipment_required':bool(self.settings.get('require_support_equipment')),
            'equipment_heroes_observed':self.equipment_observed,'farm_lane_anchor_side':self.farm_side,
            'lane_minimum_observed_ms':15000,
            'lane_candidates':[{'actor_identity':list(k),'observed_ms':s['observed_ms'],'lanes_ms':dict(s['lanes'])}
                for k,s in self.lane_stats.items()],
            'candidates':[{'actor_identity':list(key),'observed_ms':s['observed_ms'],
                'escort_ms':s['escort_ms'],'pressure_ms':s['pressure_ms'],'neutral_ms':s['neutral_ms'],
                'incoming_gold_delta':s['last_gold']-s['first_gold'] if s['first_gold'] is not None else None}
                for key,s in self.stats.items()]}
