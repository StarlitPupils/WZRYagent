"""Versioned native state rewards, with gaps/unknowns and causal limits preserved."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math

from .bot_observation import actors,features,identity,position
from .bot_role_reward import SCHEMA as ROLE_SCHEMA,role_components

SCHEMA='native-reward-v1'
ACTIONS=('NOOP','MOVE','ATTACK','SKILL_1','SKILL_2','SKILL_3','RECOVER','RECALL','SUMMONER')


def finite(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def own_actor(frame):
    rows=[e for e in actors(frame) if e['kind']=='heroes' and e.get('relation_to_self')=='self']
    return rows[0] if len(rows)==1 else None


class NativeReward:
    def __init__(self,config):
        self.config=dict(config)
        if config.get('schema') not in (SCHEMA,ROLE_SCHEMA):raise ValueError('Unsupported reward schema')
        required=('gold_per_unit','level_gain','self_hp_loss','death','enemy_structure_hp_loss',
                  'ally_structure_hp_loss','stuck_per_second','win','loss','maximum_gap_ms',
                  'maximum_gold_per_second','maximum_level_delta')
        if any(not finite(config.get(k)) for k in required):raise ValueError('Invalid reward coefficients')
        if any(config[k]<0 for k in ('gold_per_unit','level_gain','enemy_structure_hp_loss','win')) or any(
                config[k]>0 for k in ('self_hp_loss','death','ally_structure_hp_loss','stuck_per_second','loss')):
            raise ValueError('Invalid reward sign')
        if not 80<=config['maximum_gap_ms']<=3000 or config['maximum_gold_per_second']<=0 or config['maximum_level_delta']<=0:
            raise ValueError('Invalid reward bounds')
        if config['schema']==ROLE_SCHEMA:
            if config.get('selected_jungle_goal_shaping') and (not finite(config.get('enemy_hero_progress_weight')) or
                    not 0<=config['enemy_hero_progress_weight']<=.2):raise ValueError('Invalid hero HP progress proxy weight')
            if type(config.get('role_id')) is not int or config['role_id'] not in range(5):raise ValueError('Role reward requires a valid five-role binding')
            extra=('tower_exclusion_radius_raw','tower_exposure_per_second','role_potential_weight','potential_distance_raw',
                   'shaping_gamma','neutral_progress_weight','ally_health_loss_weight','income_weight')
            if any(not finite(config.get(k)) for k in extra):raise ValueError('Invalid role reward coefficients')
            if (not 0<config['shaping_gamma']<1 or config['tower_exposure_per_second']>0 or
                    config['ally_health_loss_weight']>0 or not 6000<=config['tower_exclusion_radius_raw']<=20000 or
                    config['potential_distance_raw']<=0 or min(config[k] for k in ('role_potential_weight','neutral_progress_weight','income_weight'))<0):
                raise ValueError('Invalid role reward signs or bounds')
        canonical=json.dumps(config,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        self.config_hash=hashlib.sha256(canonical).hexdigest()
        self.transitions=0;self.total=0.;self.components=Counter();self.skips=Counter();self.terminals=set()

    def _skip(self,reason):
        self.skips[reason]+=1
        return {'schema':self.config['schema'],'config_hash':self.config_hash,'valid':False,'reason':reason,'reward':None}

    def transition(self,previous,frame,*,active=True):
        if not active or previous is None:return self._skip('no_active_previous_action')
        before=previous['frame'];a=own_actor(before);b=own_actor(frame)
        old=before.get('match_clock');new=frame.get('match_clock')
        if not a or not b:return self._skip('self_identity_unknown')
        if not old or not new or old['paused'] or new['paused']:return self._skip('clock_unknown_or_paused')
        if before['session_id']!=frame['session_id'] or old['source_identity']!=new['source_identity'] or identity(a)!=identity(b):
            return self._skip('identity_or_clock_domain_changed')
        dt=new['logic_tick_ms']-old['logic_tick_ms']
        if not 80<=dt<=self.config['maximum_gap_ms']:return self._skip('gap_or_clock_reset')
        label=previous['label'];dispatch=previous.get('dispatch',{})
        if not dispatch.get('executed') or label.get('action') not in ACTIONS or label['action']=='NOOP':
            return self._skip('no_executed_supported_attempt')
        if label.get('actor_identity') is not None and tuple(label['actor_identity'])!=identity(a):
            return self._skip('action_actor_mismatch')
        c=self.config;parts={};unknown=[];evidence={}
        av=a.get('client_values') or {};bv=b.get('client_values') or {}
        gold_a,gold_b=av.get('incoming_gold'),bv.get('incoming_gold')
        if finite(gold_a) and finite(gold_b) and gold_a>=0 and 0<=gold_b-gold_a<=c['maximum_gold_per_second']*dt/1000:
            delta=gold_b-gold_a;parts['income']=delta*c['gold_per_unit'];evidence['incoming_gold_delta']=delta
        else:unknown.append('income')
        la,lb=av.get('level'),bv.get('level')
        if finite(la) and finite(lb) and 1<=la<=lb<=15 and lb-la<=c['maximum_level_delta']:
            parts['level']=(lb-la)*c['level_gain'];evidence['level_delta']=lb-la
        else:unknown.append('level')
        controls=[e.get('client_control') or {} for e in (a,b)]
        da,db=(ctrl.get('is_dead') for ctrl in controls)
        valid_hp=all(finite(e.get('hp')) and finite(e.get('max_hp')) and 0<=e['hp']<=e['max_hp'] and e['max_hp']>0 for e in (a,b))
        if da is False and db is True and valid_hp and b['hp']==0:
            parts['death']=c['death'];evidence['self_death_transition']=True
        elif da is None or db is None:unknown.append('death')
        if valid_hp and da is False and db in (False,True) and a['max_hp']==b['max_hp']:
            loss=max(0,(a['hp']-b['hp'])/a['max_hp']);parts['self_hp_loss']=loss*c['self_hp_loss']
            evidence['self_hp_fraction_lost']=loss
        else:unknown.append('self_hp_loss')
        # Same observed structure on both frames only; disappearance is not destruction.
        structures={identity(e):e for e in actors(before) if e.get('actor_type_raw')==2 and e['camp'] in (1,2)}
        team_loss={'enemy':0.,'ally':0.};matched=0
        for e in actors(frame):
            p=structures.get(identity(e))
            if not p or e.get('actor_type_raw')!=2:continue
            if not all(finite(v) for v in (p.get('hp'),e.get('hp'),p.get('max_hp'),e.get('max_hp'))):continue
            if p['max_hp']!=e['max_hp'] or p['max_hp']<=0 or not 0<=e['hp']<=p['hp']<=p['max_hp']:continue
            side='ally' if e['camp']==a['camp'] else 'enemy'
            team_loss[side]+=(p['hp']-e['hp'])/p['max_hp'];matched+=1
        if matched:
            for side,loss in team_loss.items():parts[side+'_structure_hp_loss']=loss*c[side+'_structure_hp_loss']
            evidence['matched_structures']=matched
        else:unknown.append('structure_team_health')
        # Penalize only observed stationary movement attempts with known free movement.
        if label['action']=='MOVE' and da is False and db is False and all(
                ctrl.get('no_move') is False and ctrl.get('frozen') is False for ctrl in controls):
            movement=math.hypot(b['position_raw'][0]-a['position_raw'][0],b['position_raw'][2]-a['position_raw'][2])
            if movement<100*dt/1000:
                parts['stuck']=c['stuck_per_second']*dt/1000
            evidence['self_displacement_raw']=movement
        unknown+=['kill_credit','damage_credit','resource_ownership','assist_credit']
        if c['schema']==ROLE_SCHEMA:
            if 'income' in parts:parts['income']*=c['income_weight']
            extra,proof,missing=role_components(c,before,frame,a,b,label,dt)
            parts.update(extra);evidence.update(proof);unknown+=missing
        reward=sum(parts.values());self.transitions+=1;self.total+=reward;self.components.update(parts)
        direction=None
        if label['action']=='MOVE' and len(label.get('world_direction',[]))==2:
            dx,dz=label['world_direction'];sign=1 if a['camp']==1 else -1
            if finite(dx) and finite(dz) and math.hypot(dx,dz)>0:
                direction=round(math.atan2(sign*dz,sign*dx)/(2*math.pi)*16)%16
        return {'schema':self.config['schema'],'config_hash':self.config_hash,'valid':True,'reward':reward,
                'action_schema':'native-actions-v2-utility9',
                'components':parts,'unknown_components':unknown,'evidence':evidence,
                'session_id':frame['session_id'],'clock_source':new['source_identity'],
                'actor_identity':list(identity(a)),'from_tick_ms':old['logic_tick_ms'],'to_tick_ms':new['logic_tick_ms'],
                'from_sequence':before['sequence'],'to_sequence':frame['sequence'],
                'action':label['action'],'action_index':ACTIONS.index(label['action']),'direction_index':direction,
                'features':features(before,a).tolist(),'next_features':features(frame,b).tolist(),
                'self_dead_after':db is True,'terminal':False,'truncated':False,
                'causal_attribution_verified':False,'server_acceptance_verified':False}

    def terminal(self,episode):
        if not episode or episode.get('winner') not in (1,2) or episode.get('self_camp') not in (1,2) or not episode.get('outcome_source'):
            return self._skip('terminal_outcome_unknown')
        key=tuple(episode['scope'])+(episode['first_tick_ms'],episode['last_tick_ms'])
        if key in self.terminals:return self._skip('duplicate_terminal')
        self.terminals.add(key)
        value=self.config['win' if episode['winner']==episode['self_camp'] else 'loss']
        self.total+=value;self.components['outcome']+=value
        return {'schema':self.config['schema'],'config_hash':self.config_hash,'valid':True,'reward':value,'terminal':True,
                'components':{'outcome':value},'episode':episode,'policy_transition':False,
                'reason':'outcome_recorded_separately_no_fabricated_final_action'}

    def report(self):
        return {'schema':self.config['schema'],'config_hash':self.config_hash,'transitions':self.transitions,
                'total_reward':self.total,'components':dict(self.components),'skips':dict(self.skips),
                'terminal_outcomes':len(self.terminals),'causal_attribution_verified':False}
