"""Observable role shaping and conservative tower exposure; no invented credit."""
from .bot_observation import actors,active,distance,identity,position
from .bot_tower_guard import TowerGuard

SCHEMA='native-reward-v2-role'


def role_components(config,before,frame,own,after,label,dt):
    parts={};evidence={};unknown=[];role=config['role_id']
    towers=TowerGuard({'exclusion_radius_raw':config['tower_exclusion_radius_raw'],'exit_margin_raw':0})
    towers.observe(before,own);towers.observe(frame,after)
    # Only time spent inside the same conservative exclusion zone is penalized;
    # leaving a zone never incurs this additional term.
    if active(own) and active(after) and towers.contains(own['position_raw']) and towers.contains(after['position_raw']):
        parts['enemy_tower_exposure_proxy']=config['tower_exposure_per_second']*dt/1000
        evidence['tower_exposure_proxy']={'radius_raw':config['tower_exclusion_radius_raw'],
            'attack_range_verified':False,'aggro_known':False}
    prior=actors(before);following={identity(e):e for e in actors(frame)}
    candidates=[]
    engagement_goal=False
    if role==1:
        selected=next((e for e in prior if identity(e)==tuple(label.get('target_identity') or ())),None)
        engagement_goal=bool(config.get('selected_jungle_goal_shaping') and selected and selected['kind']=='heroes' and
            selected['camp']==3-own['camp'] and active(selected) and label.get('macro') in ('fight_hero','gank_hero') and
            not towers.contains(selected['position_raw']) and towers.segment_safe(own['position_raw'],selected['position_raw']))
        if engagement_goal:candidates=[selected]
        elif config.get('selected_jungle_goal_shaping') and label.get('macro')=='retreat':candidates=[]
        else:candidates=[e for e in prior if e['camp']==0 and e.get('actor_type_raw')==1 and (e.get('hp') or 0)>0]
    elif role==4:
        enemies=[e for e in prior if e['kind']=='heroes' and e['camp'] not in (0,own['camp']) and active(e)]
        candidates=[e for e in prior if e['kind']=='heroes' and e['camp']==own['camp'] and
            identity(e)!=identity(own) and active(e) and any(distance(e,x)<12000 for x in enemies)]
    elif role in (0,2,3):
        candidates=[e for e in prior if e['camp']==3-own['camp'] and e.get('actor_type_raw')==1 and
            active(e) and not towers.contains(e['position_raw']) and towers.segment_safe(own['position_raw'],e['position_raw'])]
    target=min(candidates,key=lambda e:distance(own,e),default=None)
    updated=following.get(identity(target)) if target else None
    if target and updated and (updated.get('hp') or 0)>0 and active(own):
        scale=config['potential_distance_raw'];weight=config['role_potential_weight']
        phi_a=max(0,1-distance(own,target)/scale)
        phi_b=max(0,1-distance(after,updated)/scale) if active(after) else 0.
        discount=config['shaping_gamma']**(dt/500)
        name='jungle_engagement_potential' if engagement_goal else 'jungle_objective_potential' if role==1 else 'roam_assistance_potential' if role==4 else 'lane_objective_potential'
        parts[name]=weight*(discount*phi_b-phi_a)
        evidence[name]={'target_identity':list(identity(target)),'before':phi_a,'after':phi_b,
            'discount':discount,'actual_resource_or_assist_credit':False}
    else:unknown.append('role_objective_potential')
    if role==1 and label.get('action') in ('ATTACK','SKILL_1','SKILL_2','SKILL_3','SUMMONER'):
        attempted=following.get(tuple(label.get('target_identity') or ()))
        old=next((e for e in prior if attempted and identity(e)==identity(attempted)),None)
        if (old and old['camp']==0 and old.get('actor_type_raw')==1 and distance(own,old)<8000 and
                old.get('max_hp')==attempted.get('max_hp') and (old.get('max_hp') or 0)>0 and
                isinstance(old.get('hp'),(int,float)) and isinstance(attempted.get('hp'),(int,float)) and
                0<=attempted['hp']<=old['hp']<=old['max_hp']):
            loss=(old['hp']-attempted['hp'])/old['max_hp']
            parts['near_attempted_neutral_hp_progress_proxy']=loss*config['neutral_progress_weight']
            evidence['neutral_progress_causally_attributed']=False
        if (config.get('selected_jungle_goal_shaping') and old and old['kind']=='heroes' and old['camp']==3-own['camp'] and
                distance(own,old)<8000 and not towers.contains(old['position_raw']) and
                old.get('max_hp')==attempted.get('max_hp') and (old.get('max_hp') or 0)>0 and
                isinstance(old.get('hp'),(int,float)) and isinstance(attempted.get('hp'),(int,float)) and
                0<=attempted['hp']<=old['hp']<=old['max_hp']):
            loss=(old['hp']-attempted['hp'])/old['max_hp']
            parts['near_attempted_enemy_hero_hp_progress_proxy']=loss*config['enemy_hero_progress_weight']
            evidence['enemy_hero_damage_causally_attributed']=False
    if role==4:
        for ally in candidates:
            new=following.get(identity(ally))
            if not new or distance(own,ally)>12000:continue
            if (isinstance(ally.get('hp'),(int,float)) and isinstance(new.get('hp'),(int,float)) and
                    ally.get('max_hp')==new.get('max_hp') and (ally.get('max_hp') or 0)>0 and
                    0<=new['hp']<=ally['hp']<=ally['max_hp']):
                loss=(ally['hp']-new['hp'])/ally['max_hp']
                parts['nearby_ally_hp_loss_proxy']=parts.get('nearby_ally_hp_loss_proxy',0)+loss*config['ally_health_loss_weight']
    # Raw buildings lack the complete managed identity required by actors().
    def raw_structures(f):
        result={}
        managed={(e['camp'],e.get('config_id'),e['position_raw'][0],e['position_raw'][2])
            for e in actors(f) if e.get('actor_type_raw')==2}
        for e in f['entities']:
            p=position(e)
            if (e.get('actor_type_raw')==2 and e.get('camp') in (1,2) and p is not None and
                    None in identity(e) and e.get('config_id') is not None):
                key=(e['camp'],e['config_id'],p[0],p[2])
                if key not in managed:result.setdefault(key,e)
        return result
    old_raw=raw_structures(before)
    for key,e in raw_structures(frame).items():
        old=old_raw.get(key)
        if not old or old.get('max_hp')!=e.get('max_hp') or not (e.get('max_hp') or 0)>0:continue
        if not all(isinstance(v,(int,float)) for v in (old.get('hp'),e.get('hp'))):continue
        if not 0<=e['hp']<=old['hp']<=e['max_hp']:continue
        side='ally' if e['camp']==own['camp'] else 'enemy'
        name='raw_'+side+'_structure_hp_loss'
        parts[name]=parts.get(name,0)+(old['hp']-e['hp'])/e['max_hp']*config[side+'_structure_hp_loss']
    return parts,evidence,unknown
