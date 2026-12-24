"""Five-role intentions and team event rewards from one captured client view.

No cross-client clock/identity joins and no waits for another emulator.
"""
import math
from .bot_observation import actors,active,identity,position,distance
from .bot_roles import lane_at

ROLES=('clash','jungle','mid','farm','roam')
HEROES=(166,107,106,133,175)
SCHEMA='native-cooperative-team-v1'
MACROS=('hold','lane','farm','assist','fight','retreat')


class TeamCoordinator:
    def __init__(self,roster,settings=None):
        self.heroes={r['role_id']:r['hero_id'] for r in roster}
        if set(self.heroes)!=set(range(5)) or len(set(self.heroes.values()))!=5:raise ValueError('Five distinct role heroes required')
        self.settings=dict(settings or {});self.apply=self.settings.get('apply_rule_intents',False)
        self.duties=None
        if (self.settings.get('role_duties') or {}).get('enabled') is True:
            from .role_duties import RoleDutyPlanner
            self.duties=RoleDutyPlanner(self.settings['role_duties'])

    def plan(self,frame,towers):
        camp=frame.get('self_camp');clock=frame.get('match_clock')
        if camp not in (1,2) or not clock or clock['paused']:return {}
        view=actors(frame);heroes=[e for e in view if e['kind']=='heroes' and e['camp']==camp]
        owned={}
        for role,hero in self.heroes.items():
            matches=[e for e in heroes if e.get('presentation_config_id')==hero]
            if len(matches)==1:owned[role]=matches[0]
        if self.duties:return self.duties.plan(frame,towers,owned)
        enemies=[e for e in view if e['kind']=='heroes' and e['camp']==3-camp and active(e) and not towers.contains(e['position_raw'])]
        anchor=[e for e in view if e.get('presentation_config_id')==164101 and e.get('camp')==0]
        sides={1 if e['position_raw'][0]-e['position_raw'][2]>0 else -1 for e in anchor}
        farm_side=next(iter(sides)) if len(sides)==1 else None
        result={}
        for role,own in owned.items():
            if not active(own):continue
            target=None;macro='hold';basis='no_safe_role_objective'
            allies=[a for a in heroes if active(a) and identity(a)!=identity(own)]
            if own.get('max_hp',0)>0 and own['hp']/own['max_hp']<.25:
                macro='retreat';basis='low_health_existing_policy_guard'
            elif role==1:
                macro='farm';basis='jungle_tactics_keeps_final_fight_and_tower_gates'
            else:
                focus=[e for e in enemies if distance(own,e)<7000 and
                    sum(distance(a,e)<10000 for a in heroes if active(a))>=2 and
                    towers.segment_safe(own['position_raw'],e['position_raw'])]
                if focus:
                    target=min(focus,key=lambda e:((e['hp']/e['max_hp']) if e.get('max_hp',0)>0 else 1,distance(own,e),identity(e)))
                    macro='fight';basis='nearby_team_focus_proxy'
                elif role==4:
                    threatened=[a for a in allies if any(distance(a,e)<10000 for e in enemies)]
                    carry=owned.get(3)
                    options=threatened or ([carry] if carry and active(carry) else allies)
                    target=min(options,key=lambda a:distance(own,a),default=None)
                    if target:macro='assist';basis='protect_threatened_ally_or_farm_role'
                elif role in (0,2,3):
                    lane=ROLES[role]
                    units=[e for e in view if e['camp']==3-camp and e.get('actor_type_raw')==1 and active(e) and
                        lane_at(e,farm_side)==lane and not towers.contains(e['position_raw']) and
                        towers.segment_safe(own['position_raw'],e['position_raw'])]
                    target=min(units,key=lambda e:distance(own,e),default=None)
                    if target:macro='lane';basis='observed_lane_position_proxy'
            result[role]={'schema':SCHEMA,'role':ROLES[role],'macro':macro,'basis':basis,
                'target_identity':list(identity(target)) if target else None,
                'source_sequence':frame['sequence'],'game_tick_ms':clock['logic_tick_ms'],
                'coordination_scope':'single_fresh_client_snapshot','cross_client_match_verified':False,
                'learned_policy_controls_device':False}
        return result


def team_reward(before,after):
    a,b=before.get('match_clock'),after.get('match_clock')
    camp=before.get('self_camp')
    if not a or not b or a['paused'] or b['paused'] or camp not in (1,2) or after.get('self_camp')!=camp:
        return {'valid':False,'reason':'unknown_or_paused_clock_or_camp'}
    dt=b['logic_tick_ms']-a['logic_tick_ms']
    if before['session_id']!=after['session_id'] or a['source_identity']!=b['source_identity'] or not 80<=dt<=2000:
        return {'valid':False,'reason':'scope_change_or_capture_gap'}
    old={identity(e):e for e in actors(before) if e['kind']=='heroes'}
    new={identity(e):e for e in actors(after) if e['kind']=='heroes'}
    parts={};known={'ally_income':0,'ally_health':0,'enemy_health':0,'ally_death_state':0,'enemy_death_state':0}
    for key,first in old.items():
        second=new.get(key)
        if second is None or first['camp'] not in (1,2):continue
        side='ally' if first['camp']==camp else 'enemy'
        av,bv=first.get('client_values') or {},second.get('client_values') or {}
        gold_a,gold_b=av.get('incoming_gold'),bv.get('incoming_gold')
        if side=='ally' and type(gold_a) is int and type(gold_b) is int and gold_a>=0 and 0<=gold_b-gold_a<=3000*dt/1000:
            parts['team_income']=parts.get('team_income',0)+.0002*(gold_b-gold_a);known['ally_income']+=1
        hp_a,hp_b,maximum=first.get('hp'),second.get('hp'),first.get('max_hp')
        if all(type(v) in (int,float) and math.isfinite(v) for v in (hp_a,hp_b,maximum)) and maximum>0 and maximum==second.get('max_hp') and 0<=hp_b<=hp_a<=maximum:
            name=side+'_hp_loss_proxy';parts[name]=parts.get(name,0)+(hp_a-hp_b)/maximum*(.05 if side=='enemy' else -.05)
            known[side+'_health']+=1
        dead_a=(first.get('client_control') or {}).get('is_dead');dead_b=(second.get('client_control') or {}).get('is_dead')
        if type(dead_a) is bool and type(dead_b) is bool:
            known[side+'_death_state']+=1
            if not dead_a and dead_b:
                name=side+'_death_transition';parts[name]=parts.get(name,0)+(1 if side=='enemy' else -1)
    def structures(frame):
        result={}
        for e in frame['entities']:
            p=position(e)
            if e.get('actor_type_raw')==2 and e.get('camp') in (1,2) and p is not None:
                result.setdefault((e['camp'],e.get('config_id'),p[0],p[2]),e)
        return result
    previous=structures(before)
    for key,e in structures(after).items():
        first=previous.get(key)
        if not first:continue
        hp_a,hp_b,maximum=first.get('hp'),e.get('hp'),first.get('max_hp')
        if all(type(v) in (int,float) and math.isfinite(v) for v in (hp_a,hp_b,maximum)) and maximum>0 and e.get('max_hp')==maximum and 0<=hp_b<=hp_a<=maximum:
            name='ally_structure_progress' if key[0]==camp else 'enemy_structure_progress'
            parts[name]=parts.get(name,0)+(hp_a-hp_b)/maximum*(-.5 if key[0]==camp else .5)
    if not any(known.values()) and not parts:return {'valid':False,'reason':'no_comparable_team_values'}
    return {'valid':True,'schema':SCHEMA,'reward':sum(parts.values()),'components':parts,'coverage':known,
        'dt_ms':dt,'partial_observation':any(v<5 for v in known.values()),'causal_credit_verified':False,
        'event_duplicate_views_not_summed':True,'terminal':False,'winner_verified':False}
