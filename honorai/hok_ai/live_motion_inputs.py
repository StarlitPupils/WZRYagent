"""Bounded current-state inputs for the observer network; no Torch or device IO."""
from collections import deque
from itertools import chain
import numpy as np
from .bot_observer import DemonstrationTracker,player_context
from .bot_observation import actors,identity,active
from .bot_rich_features import rich_features
from .bot_skill_effects import SkillEffectTracker,SkillEffectIndex,enrich_samples
from .motion_protocol import PackedInput,payload_digest
from .compact_samples import compact_row,joined_features

WINDOW=16

def motion_history(rows):
    previous={};result=[]
    for row in rows:
        key=(row['match_id'],tuple(row['actor_identity']),row.get('history_segment'));old=previous.get(key);v=[0.]*8
        if old and old['to_tick_ms']==row['from_tick_ms']:
            d=old.get('direction_proxy')
            if d is not None:
                moving=d<16;v=[float(np.cos(d*2*np.pi/16)) if moving else 0.,float(np.sin(d*2*np.pi/16)) if moving else 0.,
                    float(not moving),1.,min(1.,(old['to_tick_ms']-old['from_tick_ms'])/1500),0.,0.,0.]
        previous[key]=row;result.append({**row,'motion_history':v})
    return result

def window_payload(window,events,*,effect_index=None,packed=False):
    rows=enrich_samples(motion_history(window),events,index=effect_index)
    payload=dict(features=[joined_features(r) for r in rows],
        roles=[rows[-1]['role_id'],rows[-1]['hero_id']],players=[r['players'] for r in rows],player_mask=[r['player_mask'] for r in rows])
    if packed:return PackedInput.pack(payload)
    for name in ('features','players'):
        payload[name]=[v.tolist() if isinstance(v,np.ndarray) else v for v in payload[name]]
    return payload

class ActorRows:
    """Only the 15 completed intervals required for each active enemy query."""
    def __init__(self):self.groups={}
    def append(self,row):self.groups.setdefault(tuple(row['actor_identity']),deque(maxlen=WINDOW-1)).append(row)
    def retain(self,keys):self.groups={k:v for k,v in self.groups.items() if k in keys}
    def __iter__(self):return chain.from_iterable(self.groups.values())
    def __len__(self):return sum(map(len,self.groups.values()))

class LiveMotionInputs:
    def __init__(self,binding):self.binding=binding;self.reset()
    def reset(self):
        self.scope=None;self.tick=None;self.frame=None;self.tracker=DemonstrationTracker();self.tracker_effects=SkillEffectTracker()
        self.rows=ActorRows();self.events=deque(maxlen=2048)
        self.effect_index=None
    def update(self,frame,focus=None):
        self.effect_index=None
        clock=frame.get('match_clock') or {};tick=clock.get('logic_tick_ms');scope=(frame.get('session_id'),clock.get('source_identity'))
        if type(tick) is not int or clock.get('paused'):self.reset();return
        if scope!=self.scope or self.tick is not None and (tick<self.tick or tick-self.tick>1500):self.reset()
        self.scope=scope;self.tick=tick;self.frame=frame;roles={};population=actors(frame)
        enemies={identity(a) for a in population if a.get('kind')=='heroes' and a.get('camp')==3-frame.get('self_camp',0) and active(a)}
        self.rows.retain(enemies)
        key=tuple((focus or {}).get('actor_identity') or [])
        if key and (focus or {}).get('status')=='identified_proxy' and any(identity(a)==key and a.get('camp')==3-frame.get('self_camp',0) for a in population):roles[key]=self.binding['role_id']
        self.tracker.observe(frame,roles,identities_to_track=enemies)
        match_id=str(scope[0])+':'+str(scope[1])
        for row in self.tracker.player_transitions:
            self.rows.append(compact_row({**row,'role_id':row['role_id'] if row['role_id'] is not None else 5,'match_id':match_id,'macro_proxy':None}))
        self.events.extend(self.tracker_effects.observe(frame,match_id))
    def query(self,target,*,packed=False):
        if self.frame is None or not active(target) or target.get('kind')!='heroes' or target.get('relation_to_self')=='self':return None
        key=identity(target);group=list(self.rows.groups.get(key,()))
        if not any(identity(a)==key for a in actors(self.frame)):return None
        if not group:return None
        role=group[-1]['role_id'];segment=group[-1].get('history_segment')
        group=[r for r in group if r['role_id']==role and r.get('history_segment')==segment][-(WINDOW-1):]
        if len(group)!=WINDOW-1 or group[-1]['to_tick_ms']!=self.tick or any(a['to_tick_ms']!=b['from_tick_ms'] for a,b in zip(group,group[1:])):return None
        players,mask=player_context(self.frame,target)
        query={**group[-1],'features':rich_features(self.frame,target).tolist(),'players':players,'player_mask':mask,
            'from_tick_ms':self.tick,'to_tick_ms':self.tick+132,'direction_proxy':None,'macro_proxy':None,
            'skill_transition_labels':[0]*7,'skill_transition_known':[False]*7}
        if self.effect_index is None:self.effect_index=SkillEffectIndex(self.events)
        return window_payload(group+[query],(),effect_index=self.effect_index,packed=packed)
