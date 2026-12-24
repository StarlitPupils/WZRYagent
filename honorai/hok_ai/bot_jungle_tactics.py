"""Observable jungle combat opportunities; priorities are bootstrap rules, not game facts."""
import math
from .bot_observation import actors,active,distance,identity

SCHEMA='native-jungle-engagement-teacher-v1'


def hp_fraction(actor):
    hp,maximum=actor.get('hp'),actor.get('max_hp')
    return hp/maximum if type(hp) in (int,float) and type(maximum) in (int,float) and math.isfinite(hp) and math.isfinite(maximum) and 0<=hp<=maximum and maximum>0 else None


def combat_opportunity(frame,own,towers,config=None):
    config=config or {};radius=config.get('gank_radius_raw',14000);close=config.get('react_radius_raw',6500)
    hp=hp_fraction(own);all_actors=actors(frame)
    enemies=[e for e in all_actors if e['kind']=='heroes' and e['camp']==3-own['camp'] and active(e)]
    allies=[e for e in all_actors if e['kind']=='heroes' and e['camp']==own['camp'] and identity(e)!=identity(own) and active(e)]
    group=next((g for g in frame.get('groups',[]) if g.get('kind')=='heroes'),None)
    complete=group is not None and group.get('status')=='read' and group.get('issues')==0 and group.get('rows')==sum(e['kind']=='heroes' for e in all_actors)
    clock=frame.get('match_clock')
    known=hp is not None and complete and active(own) and clock is not None and clock.get('paused') is False
    nearest=min(enemies,key=lambda e:distance(own,e),default=None)
    near_enemy_count=sum(distance(own,e)<10000 for e in enemies)
    near_ally_count=1+sum(distance(own,a)<10000 for a in allies)
    retreat=bool(nearest and distance(own,nearest)<8000 and (hp is not None and hp<.35 or near_enemy_count>near_ally_count))
    eligible=[];rejected=[];level=(own.get('client_values') or {}).get('level')
    for enemy in enemies:
        gap=distance(own,enemy);enemy_hp=hp_fraction(enemy)
        helpers=[a for a in allies if distance(enemy,a)<8500]
        local_enemies=sum(distance(enemy,e)<10000 for e in enemies)
        local_allies=1+len(helpers)
        reason=None
        if not known:reason='state_unknown'
        elif hp<.40 or retreat:reason='self_risk'
        elif gap>radius:reason='outside_bounded_gank_radius'
        elif towers.contains(enemy['position_raw']) or not towers.segment_safe(own['position_raw'],enemy['position_raw']):reason='tower_route_unsafe'
        elif local_enemies>local_allies:reason='locally_outnumbered'
        elif gap>close and not (helpers or enemy_hp is not None and enemy_hp<=.45 or level is not None and level>=4):reason='early_distant_gank_without_support'
        if reason:rejected.append({'target_identity':list(identity(enemy)),'reason':reason});continue
        score=4*(1-gap/radius)+2*(1-enemy_hp if enemy_hp is not None else 0)+1.5*bool(helpers)+.3*(local_allies-local_enemies)
        eligible.append({'actor':enemy,'score':score,'distance_raw':gap,'allies_including_self':local_allies,
            'enemy_count':local_enemies,'basis':'nearby_fight' if gap<=close else 'ally_supported_gank' if helpers else 'bounded_gank_opportunity'})
    eligible.sort(key=lambda row:(-row['score'],row['distance_raw'],identity(row['actor'])))
    return {'known':known,'eligible':eligible,'rejected':rejected,'retreat':retreat,'nearest_threat':nearest,
        'teacher':{'schema':SCHEMA,'known':known,'label':int(bool(eligible) and not retreat) if known else None,
            'label_source':'same_frame_safety_and_opportunity_rules','actual_fight_outcome_observed':False}}


class JungleTactics:
    def __init__(self,config=None):
        self.config=config or {}
        for key,low,high,default in (('gank_radius_raw',8000,20000,14000),('react_radius_raw',3000,10000,6500),
                ('maximum_chase_ms',2000,12000,6000),('chase_cooldown_ms',3000,20000,8000)):
            value=self.config.get(key,default)
            if not isinstance(value,(int,float)) or not math.isfinite(value) or not low<=value<=high:raise ValueError('Invalid jungle tactic budget')
        self.reset()

    def reset(self):self.target=None;self.started=None;self.cooldowns={}

    def choose(self,frame,own,towers,tick):
        result=combat_opportunity(frame,own,towers,self.config)
        if result['retreat']:return result['nearest_threat'],{**result['teacher'],'macro':'retreat','reason':'jungle_local_danger_retreat','retreat':True}
        eligible=[]
        for item in result['eligible']:
            key=identity(item['actor']);far=item['distance_raw']>self.config.get('react_radius_raw',6500)
            if key==self.target and far and self.started is not None and tick-self.started>=self.config.get('maximum_chase_ms',6000):
                self.cooldowns[key]=tick+self.config.get('chase_cooldown_ms',8000)
            if far and self.cooldowns.get(key,0)>tick:continue
            eligible.append(item)
        if not eligible:
            self.target=None;self.started=None
            return None,{**result['teacher'],'macro':'farm_jungle','reason':'no_safe_bounded_hero_opportunity',
                'retreat':False,'rejected':result['rejected']}
        best=eligible[0]
        incumbent=next((item for item in eligible if identity(item['actor'])==self.target),None)
        if incumbent and incumbent['score']>=best['score']-.4:best=incumbent
        if self.target!=identity(best['actor']):self.target=identity(best['actor']);self.started=tick
        return best['actor'],{**result['teacher'],'macro':'fight_hero' if best['distance_raw']<=6500 else 'gank_hero',
            'reason':best['basis'],'score':best['score'],'distance_raw':best['distance_raw'],
            'allies_including_self':best['allies_including_self'],'enemy_count':best['enemy_count'],
            'retreat':False,'tower_route_verified_safe_by_exclusion_proxy':True,'actual_attack_range_verified':False}
