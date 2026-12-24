"""Both-camp utility event proxies, online learning, and guarded own utility input."""
from __future__ import annotations
from collections import Counter
import math
from pathlib import Path
import numpy as np

from .bot_observation import actors,features,identity,distance,active
from .cooldown_quality import usable as cooldown_usable,observed_skill

SCHEMA='native-utility-events-v1-40'
NAMES=('RECOVER','RECALL','SUMMONER')
SLOTS={'RECOVER':5,'RECALL':7,'SUMMONER':6}
CONFIG_IDS={'RECOVER':90003,'RECALL':90005}


def slot(actor,action):
    if not cooldown_usable(actor,SLOTS[action]):return None
    rows=[s for s in actor.get('client_skills') or [] if s and s.get('core_slot')==SLOTS[action]]
    if len(rows)!=1:return None
    value=observed_skill(actor,rows[0])
    if action in CONFIG_IDS and value.get('config_id')!=CONFIG_IDS[action]:return None
    if action=='SUMMONER' and not value.get('config_id'):return None
    return value


def ready(actor,action):
    s=slot(actor,action)
    if not s or not (s.get('is_cd_ready') is True and s.get('cooldown_ms')==0 and
                     s.get('is_enabled') is True and s.get('can_operate') is True and s.get('is_unloaded') is False):return False
    if s.get('engine_can_use_skill') is False or (s.get('cast_evidence') or {}).get('known_blocking'):return False
    native=((actor.get('native_mechanics') or {}).get('mechanics') or {}).get('skill_restrictions') or {}
    evidence=next((r for r in native.get('slots') or [] if r.get('core_slot')==SLOTS[action]),{})
    return evidence.get('engine_can_use_skill') is not False and not (evidence.get('cast_evidence') or {}).get('known_blocking')


def vector(frame,actor):
    slots=[slot(actor,a) for a in NAMES]
    cd=[s.get('cooldown_ms') if s else None for s in slots]
    values=[min(c/120000,3) if isinstance(c,(int,float)) and c>=0 else 0 for c in cd]
    known=[float(isinstance(c,(int,float)) and c>=0) for c in cd]
    battle=(actor.get('client_control') or {}).get('is_in_battle')
    return np.concatenate((features(frame,actor),np.array(values+known+[float(battle is True),float(type(battle) is bool)],np.float32)))


class UtilityLearner:
    def __init__(self):
        self.weights=np.zeros((3,40),np.float32);self.bias=np.full(3,-3.,np.float32)
        self.samples=np.zeros(3,np.int64);self.positives=np.zeros(3,np.int64)
        self.opponent_positives=np.zeros(3,np.int64)
        self.previous={};self.pending={};self.scope=None;self.events=Counter();self.cancelled=0
        self.learning_identities=None

    def reset(self):self.previous.clear();self.pending.clear();self.scope=None

    def predict(self,frame,actor):
        scores=np.clip(self.weights@vector(frame,actor)+self.bias,-20,20);prob=1/(1+np.exp(-scores))
        return {name:{'event_probability':float(prob[i]),'samples':int(self.samples[i]),'positive_events':int(self.positives[i]),
                      'opponent_positive_events':int(self.opponent_positives[i]),
                      'confidence_calibrated':False} for i,name in enumerate(NAMES)}

    def _update(self,index,x,positive):
        score=float(np.clip(self.weights[index]@x+self.bias[index],-20,20));p=1/(1+math.exp(-score))
        grad=(p-float(positive))*(5 if positive else .05)
        self.weights[index]-=.01*(grad*x+.0001*self.weights[index]);self.bias[index]-=.01*grad
        self.samples[index]+=1;self.positives[index]+=int(positive)

    def observe(self,frame):
        clock=frame.get('match_clock');scope=(frame['session_id'],clock['source_identity']) if clock else None
        if scope!=self.scope:self.reset();self.scope=scope
        if not clock or clock['paused']:
            self.reset();return []
        tick=clock['logic_tick_ms'];following={};events=[]
        for actor in actors(frame):
            if actor['kind']!='heroes' or actor['camp'] not in (1,2) or not active(actor):continue
            key=identity(actor);old=self.previous.get(key);x=vector(frame,actor)
            learn=self.learning_identities is None or key in self.learning_identities
            state={'tick':tick,'actor':{'position_raw':list(actor['position_raw']),'camp':actor['camp']},
                   'mode':(actor.get('client_control') or {}).get('behavior_mode_raw'),
                   'slots':{a:dict(slot(actor,a)) if slot(actor,a) else None for a in NAMES},'features':x}
            following[key]=state
            if not old:self.pending.pop(key,None);continue
            dt=tick-old['tick']
            if dt==0:following[key]=old;continue
            if not 80<=dt<=2000:self.pending.pop(key,None);continue
            def event(action,source,start=None):
                source_state=start or old
                s=source_state['slots'][action]
                row={'schema':SCHEMA,'action':action,'core_slot':SLOTS[action],'config_id':s['config_id'],
                     'actor_identity':list(key),'camp':actor['camp'],'relation_to_self':actor.get('relation_to_self'),
                     'from_tick_ms':source_state['tick'],'to_tick_ms':tick,'source_sequence':frame['sequence'],
                     'features':source_state['features'].tolist(),'label_source':source,
                     'actual_input_observed':False,'intent_verified':False,'completion_verified':False}
                row['used_for_learning']=learn
                events.append(row);self.events[action]+=1
                if learn:self._update(NAMES.index(action),source_state['features'],True)
                if learn and actor['camp']!=frame.get('self_camp'):self.opponent_positives[NAMES.index(action)]+=1
            for action in ('RECOVER','SUMMONER'):
                a,b=old['slots'][action],state['slots'][action]
                if not a or not b or a['config_id']!=b['config_id']:continue
                if a.get('cooldown_ms')==0 and a.get('is_cd_ready') is True:
                    if isinstance(b.get('cooldown_ms'),(int,float)) and b['cooldown_ms']>100:
                        event(action,'same_identity_ready_to_cooldown_transition')
                    elif b.get('cooldown_ms')==0 and b.get('is_cd_ready') is True:
                        if learn:self._update(NAMES.index(action),old['features'],False)
            # Mode 15 is empirically associated with recall on this game build.
            # It is only a candidate: delayed stationary-then-teleport evidence is required.
            pending=self.pending.get(key)
            if pending:
                elapsed=tick-pending['tick'];jump=distance(pending['actor'],state['actor'])
                if jump>10000 and 5500<=elapsed<=12000:
                    event('RECALL','empirical_mode15_stationary_then_alive_teleport_proxy',pending)
                    self.pending.pop(key,None)
                elif jump>1800 or elapsed>12000 or state['mode']!=15:
                    self.pending.pop(key,None);self.cancelled+=1
            if key not in self.pending and old['mode']!=15 and state['mode']==15 and old['slots']['RECALL'] and state['slots']['RECALL']:
                self.pending[key]={**old,'tick':tick,'actor':state['actor']}
            elif old['mode']!=15 and state['mode']!=15 and old['slots']['RECALL'] and state['slots']['RECALL']:
                if learn:self._update(1,old['features'],False)
        observed={identity(a) for a in actors(frame) if a['kind']=='heroes'}
        for key,old in self.previous.items():
            if key not in observed and 0<=tick-old['tick']<=1000:following[key]=old
        present=set(following)
        self.pending={k:v for k,v in self.pending.items() if k in present}
        self.previous=following
        return events

    def save(self,path):
        with Path(path).open('xb') as f:
            np.savez(f,schema=SCHEMA,weights=self.weights,bias=self.bias,samples=self.samples,positives=self.positives,opponent_positives=self.opponent_positives)

    @classmethod
    def load(cls,path):
        model=cls()
        with np.load(path,allow_pickle=False) as d:
            if str(d['schema'])!=SCHEMA:raise ValueError('Utility schema mismatch')
            for key in ('weights','bias','samples','positives'):
                value=d[key]
                if value.shape!=getattr(model,key).shape or not np.isfinite(value).all():raise ValueError('Invalid utility model')
                getattr(model,key)[:]=value
            if 'opponent_positives' in d:
                value=d['opponent_positives']
                if value.shape!=(3,) or not np.isfinite(value).all() or (value<0).any() or (value>model.positives).any():raise ValueError('Invalid opponent utility counts')
                model.opponent_positives[:]=value
            if (model.samples<0).any() or (model.positives<0).any() or (model.positives>model.samples).any():raise ValueError('Invalid utility counts')
        return model

    def report(self):
        return {'schema':SCHEMA,'samples':dict(zip(NAMES,map(int,self.samples))),
                'positive_events':dict(zip(NAMES,map(int,self.positives))),
                'opponent_positive_events':dict(zip(NAMES,map(int,self.opponent_positives))),
                'session_events':dict(self.events),'cancelled_recall_candidates':self.cancelled,
                'actual_input_observed':False,'recall_completion_labels_are_proxies':True}


class UtilityControl:
    def __init__(self,profile,learner=None):
        self.config=profile.get('utilities') or {};self.buttons=profile.get('buttons',{});self.learner=learner
        self.retry={};self.pending=None;self.last_hp=None;self.last_damage=-999999

    def after_dispatch(self,label,result):
        if label.get('action') in NAMES and not result.get('executed'):
            self.retry.pop(label['action'],None)
            if label['action']=='RECALL':self.pending=None

    def decide(self,label,frame,own,tick):
        if not self.config.get('enabled'):return None
        control=own['client_control'];hp=own['hp']/own['max_hp'] if own.get('max_hp',0)>0 else None
        if hp is None:return None
        if self.last_hp is not None and own['hp']<self.last_hp:self.last_damage=tick
        self.last_hp=own['hp']
        enemy=[e for e in actors(frame) if e['camp'] not in (0,own['camp']) and (e.get('hp') or 0)>0]
        heroes=[e for e in enemy if e['kind']=='heroes']
        danger=min((distance(own,e) for e in enemy),default=999999)
        if self.pending:
            p=self.pending;elapsed=tick-p['tick'];jump=distance(p['origin'],own)
            if jump>10000 and elapsed>=5500:p['arrived']=True
            if p.get('arrived'):
                if hp<.85 and elapsed<17000:return {**label,'reason':'wait_for_fountain_recovery'}
                self.pending=None
            elif danger<10000 or tick==self.last_damage or elapsed>9500:
                self.pending=None
            else:return {**label,'reason':'preserve_recall_channel','recall_attempt_tick':p['tick']}
        def attempt(action,reason,**extra):
            self.retry[action]=tick+(15000 if action=='RECALL' else 2000)
            result={**label,'action':action,'operation':'TAP','start':self.buttons[action.lower()],
                    'core_slot':SLOTS[action],'skill_config_id':slot(own,action)['config_id'],
                    'reason':reason,'eligibility_complete':False,**extra}
            if self.learner:result['utility_model']=self.learner.predict(frame,own)[action]
            return result
        def can(action):return action.lower() in self.buttons and self.retry.get(action,0)<=tick and ready(own,action)
        learned=self.learner.predict(frame,own) if self.learner else {}
        def learned_trigger(action):
            p=learned.get(action,{})
            return p.get('samples',0)>=100 and p.get('opponent_positive_events',0)>=5 and p.get('event_probability',0)>=.75
        recover_threshold=.8 if learned_trigger('RECOVER') else .65
        if hp<recover_threshold and can('RECOVER'):
            return attempt('RECOVER','learned_opponent_recovery_timing' if hp>=.65 else 'low_hp_and_recovery_slot_ready')
        energy=own.get('client_energy') or {};maximum,current=energy.get('maximum'),energy.get('current')
        low_energy=(energy.get('type_raw')==0 and isinstance(maximum,(int,float)) and isinstance(current,(int,float)) and
                    math.isfinite(maximum) and math.isfinite(current) and maximum>0 and 0<=current/maximum<.15)
        fountain=self.config.get('fountains',{}).get(str(own['camp']))
        away=not fountain or distance({'position_raw':fountain},own)>6500
        recall_threshold=.55 if learned_trigger('RECALL') else .35
        if (hp<recall_threshold or low_energy) and away and danger>16000 and control.get('is_in_battle') is False and tick-self.last_damage>4000 and can('RECALL'):
            self.pending={'tick':tick,'origin':{'position_raw':list(own['position_raw'])}}
            return attempt('RECALL','low_health_or_mana_and_clear_recall_area')
        summon=slot(own,'SUMMONER')
        if summon and can('SUMMONER'):
            target=None
            if summon['config_id']==80103:target=min(heroes,key=lambda e:distance(own,e),default=None)
            elif summon['config_id'] in (80104,80116):
                monsters=[e for e in actors(frame) if e['camp']==0 and e.get('actor_type_raw')==1 and (e.get('hp') or 0)>0]
                target=min(monsters,key=lambda e:distance(own,e),default=None)
            if target and distance(own,target)<2500:
                return attempt('SUMMONER','configured_summoner_near_eligible_target',target_identity=list(identity(target)),
                               target_selection_verified=False,range_verified=False)
        return None
