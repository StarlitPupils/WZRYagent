"""Explicit role objectives before combat micro; bounded, observable rule baseline.

This is not a learned macro policy. No synthetic enemy or tower targets are made.
Unknown lane orientation disables cross-lane guesses rather than nearest-target fallback.
"""
import math
from .bot_observation import actors,active,identity,distance,position
from .bot_roles import lane_at

ROLES=('clash','jungle','mid','farm','roam')
SCHEMA='native-role-duty-v1'

def lane_of(actor,farm_side):
    x,_,z=actor['position_raw']
    # Opponent hero-role discovery intentionally excludes the central river.
    # Lane minions still belong to mid while crossing that region.
    if (actor.get('actor_type_raw')==1 and actor.get('camp') in (1,2) and actor.get('kind')!='heroes' and
            abs(x-z)<=6500 and not (x*z>0 and min(abs(x),abs(z))>42000)):return 'mid'
    lane=lane_at(actor,farm_side)
    if lane is not None:return lane
    delta=x-z
    # Opening waves still travel on the observed outer approach before reaching
    # the stricter opponent role-discovery region (24,000 lateral separation).
    if farm_side is not None and max(abs(x),abs(z))>=33000 and abs(delta)>=10000:
        return 'farm' if (1 if delta>0 else -1)==farm_side else 'clash'
    return None

class RoleDutyPlanner:
    def __init__(self,settings):
        self.settings=dict(settings);self.scope=None;self.tick=None;self.farm_side=None;self.side_basis=None
        self.lane_frontiers={};self.sessions={}
        hint=self.settings.get('farm_side_hint')
        if hint is not None and (type(hint) is not int or hint not in (-1,1) or not self.settings.get('orientation_evidence') or not self.settings.get('map_key')):
            raise ValueError('Lane orientation hint requires signed side, map key and evidence')
    def _reset(self,scope):
        self.scope=scope;self.farm_side=self.settings.get('farm_side_hint');self.side_basis='historical_map_hint_pending_live_confirmation' if self.farm_side else None
        self.lane_frontiers.clear();self.sessions.clear()
    def plan(self,frame,towers,owned):
        clock=frame.get('match_clock');camp=frame.get('self_camp')
        if not clock or clock.get('paused') or camp not in (1,2):return {}
        tick=clock['logic_tick_ms'];scope=(frame['session_id'],clock['source_identity'],camp)
        if self.scope!=scope or self.tick is not None and tick<self.tick:self._reset(scope)
        self.tick=tick;view=actors(frame)
        anchors=[a for a in view if (a.get('presentation_config_id')==164101 or a.get('config_id')==164101) and a['camp']==0 and abs(a['position_raw'][0]-a['position_raw'][2])>10000]
        sides={1 if a['position_raw'][0]>a['position_raw'][2] else -1 for a in anchors}
        if self.settings.get('fixed_mirrored_lane'):
            self.farm_side=self.settings['farm_side_hint'];self.side_basis='native_camp_mirror'
        elif len(sides)==1:self.farm_side=sides.pop();self.side_basis='current_observed_lane_anchor'
        elif len(sides)>1:self.farm_side=None;self.side_basis='conflicting_lane_anchors'
        heroes=[a for a in view if a['kind']=='heroes' and a['camp'] in (1,2) and active(a)]
        enemies=[a for a in heroes if a['camp']==3-camp]
        allies=[a for a in heroes if a['camp']==camp]
        units=[a for a in view if a.get('actor_type_raw')==1 and a['camp'] in (1,2) and active(a)]
        towers_own=[a for a in frame['entities'] if a.get('actor_type_raw')==2 and a.get('camp')==camp and position(a) is not None and
                    (a.get('hp') is None or a['hp']>0)]
        sign=1 if camp==1 else -1;result={}
        for role,own in owned.items():
            if not active(own):continue
            lane=ROLES[role] if role in (0,2,3) else None
            base=dict(schema=SCHEMA,role=ROLES[role],lane=lane,phase='opening' if tick<90000 else 'laning' if tick<480000 else 'team_phase',
                task='hold',macro='hold',basis='no_verified_role_objective',target_identity=None,waypoint=None,
                source_sequence=frame['sequence'],game_tick_ms=tick,enforced=True,lane_orientation=self.farm_side,
                lane_orientation_basis=self.side_basis,orientation_map_key=self.settings.get('map_key'),
                decision_type='rule_role_baseline',cross_client_match_verified=False,learned_policy_controls_device=False,
                bypass_generic_fallback=True)
            def safe(a):return not towers.contains(a['position_raw'])
            nearby=[a for a in enemies if distance(own,a)<8000]
            helpers=[a for a in allies if distance(own,a)<10000]
            hp=own['hp']/own['max_hp'] if own.get('max_hp',0)>0 else None
            if hp is None:
                base.update(task='wait_health',basis='self_health_fraction_unknown');result[role]=base;continue
            retreat_hp = .43 if role==1 and self.settings.get('fixed_mirrored_lane') else .3
            if hp<retreat_hp or nearby and len(nearby)>len(helpers):
                home=min(towers_own,key=lambda a:distance(own,a),default=None)
                base.update(task='disengage',macro='retreat',basis='low_health_or_observed_local_disadvantage',
                    waypoint=list(home['position_raw']) if home else None)
                if home is None and nearby:
                    nearest=min(nearby,key=lambda a:distance(own,a));dx=own['position_raw'][0]-nearest['position_raw'][0];dz=own['position_raw'][2]-nearest['position_raw'][2];length=math.hypot(dx,dz)
                    if length:base['waypoint']=[own['position_raw'][0]+6000*dx/length,own['position_raw'][1],own['position_raw'][2]+6000*dz/length]
                if home is None and base['waypoint'] is None and self.settings.get('fixed_mirrored_lane'):
                    base['waypoint']=[-54000*sign,own['position_raw'][1],-54000*sign]
                result[role]=base;continue
            if role==1:
                # Combat choice remains subject to JungleTactics' existing
                # identity, health, local numbers, tower and chase-time gates.
                monsters=[a for a in view if a['camp']==0 and a.get('actor_type_raw')==1 and a['kind'] in ('resources','minions') and
                    a.get('config_id')!=164101 and a.get('presentation_config_id')!=164101 and
                    active(a) and safe(a) and sign*(a['position_raw'][0]+a['position_raw'][2])<-5000 and
                    abs(a['position_raw'][0]-a['position_raw'][2])<75000]
                if monsters:
                    target=min(monsters,key=lambda a:distance(own,a));base.update(task='farm_own_jungle',macro='farm',basis='observed_own_half_neutral_only',target_identity=list(identity(target)))
                else:base.update(task='wait_jungle_spawn',macro='farm',basis='no_readable_own_jungle_resource')
                result[role]=base;continue
            if role==4:
                carry=owned.get(3);carry=carry if carry is not None and active(carry) else None
                # The fixed farming role is the escort, never whichever ally
                # currently has the greatest income or happens to be closest.
                if carry is None:
                    base.update(task='wait_carry_identity',basis='farming_role_missing_or_ambiguous');result[role]=base;continue
                threats=[a for a in enemies if distance(carry,a)<=6500 and distance(own,a)<=8000 and safe(a) and
                    sum(distance(peer,a)<10000 for peer in allies)>=sum(distance(peer,a)<10000 for peer in enemies)]
                if threats:
                    target=min(threats,key=lambda a:(distance(carry,a),distance(own,a),identity(a)))
                    base.update(task='peel_for_carry',macro='fight',basis='enemy_threatens_fixed_farming_role',target_identity=list(identity(target)))
                elif safe(carry):base.update(task='escort_carry',macro='assist',basis='follow_fixed_farming_role_without_taking_neutrals',target_identity=list(identity(carry)))
                else:base.update(task='hold_carry_tower_boundary',basis='carry_inside_enemy_tower_exclusion')
                result[role]=base;continue
            lane_units=[a for a in units if lane_of(a,self.farm_side)==lane]
            enemy_wave=[a for a in lane_units if a['camp']==3-camp and safe(a)]
            friendly_wave=[a for a in lane_units if a['camp']==camp and safe(a)]
            local_range,lane_range = (4500,8000) if self.settings.get('fixed_mirrored_lane') else (3500,6000)
            lane_threats=[a for a in nearby if safe(a) and (distance(own,a)<=local_range or lane_of(a,self.farm_side)==lane and distance(own,a)<=lane_range)]
            supported=[a for a in lane_threats if sum(distance(peer,a)<10000 for peer in allies)>=sum(distance(peer,a)<10000 for peer in enemies)]
            if supported:
                target=min(supported,key=lambda a:distance(own,a));base.update(task='defend_lane',macro='fight',basis='nearby_lane_threat_not_global_chase',target_identity=list(identity(target)))
            elif enemy_wave:
                # Friendly-side defensive waves take precedence over distant
                # advanced waves; otherwise minimize travel on the correct lane.
                target=min(enemy_wave,key=lambda a:(0 if sign*(a['position_raw'][0]+a['position_raw'][2])<-10000 else 1,distance(own,a),identity(a)))
                base.update(task='clear_assigned_lane',macro='lane',basis='enemy_wave_in_assigned_lane',target_identity=list(identity(target)))
            else:
                # Support is bounded to cleared-lane opportunities, not a replacement
                # for minions in another lane or an unconstrained global target.
                support_radius=12000 if role==2 else 8000 if role==0 else 0
                opportunities=[a for a in enemies if distance(own,a)<=support_radius and safe(a) and
                    sum(distance(peer,a)<8500 for peer in allies)>=2 and
                    sum(distance(peer,a)<10000 for peer in allies)>=sum(distance(peer,a)<10000 for peer in enemies)] if support_radius else []
                if opportunities:
                    state=self.sessions.setdefault(role,dict(target=None,until=0,cooldown_until=0))
                    if tick>=state['cooldown_until']:
                        target=min(opportunities,key=lambda a:distance(own,a));key=tuple(identity(target))
                        if state['target'] is None:state.update(target=key,until=tick+6000)
                        if tick>=state['until']:state.update(target=None,cooldown_until=tick+10000)
                        elif key==state['target']:base.update(task='bounded_support_after_clear',macro='fight',basis='lane_clear_nearby_ally_supported_opportunity',target_identity=list(key))
                if base['target_identity'] is None:
                    if friendly_wave:
                        target=max(friendly_wave,key=lambda a:sign*(a['position_raw'][0]+a['position_raw'][2]))
                        point=list(target['position_raw']);self.lane_frontiers[role]=(tick,point)
                        base.update(task='follow_assigned_wave',macro='lane',basis='observed_friendly_wave_on_assigned_lane',waypoint=point)
                    elif role in self.lane_frontiers and tick-self.lane_frontiers[role][0]<=15000:
                        base.update(task='hold_lane_frontier',macro='lane',basis='recent_same_match_observed_wave_position',waypoint=list(self.lane_frontiers[role][1]))
                    else:
                        buildings=[a for a in towers_own if lane_of(a,self.farm_side)==lane and safe(a)]
                        if buildings:
                            target=max(buildings,key=lambda a:sign*(a['position_raw'][0]+a['position_raw'][2]))
                            base.update(task='stage_assigned_lane',macro='lane',basis='observed_allied_lane_structure',waypoint=list(target['position_raw']))
                        else:base.update(task='wait_assigned_lane_evidence',basis='no_observed_lane_wave_or_allied_structure')
            result[role]=base
        return result
