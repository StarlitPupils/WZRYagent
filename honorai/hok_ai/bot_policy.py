"""Conservative rule bootstrap plus learned opponent movement suggestions."""
from __future__ import annotations

import math
import time
from collections import deque

from .bot_observation import active, actors, context, distance, features, identity, position
from .game_stream import project_position
from .bot_utility import UtilityControl
from .bot_tower_guard import TowerGuard
from .bot_jungle_tactics import JungleTactics
from .bot_aim import target_projection, verify_skill_label
from .cooldown_quality import usable as cooldown_usable
from .position_health import assess_positions


def skill_target_allowed(own,target,slot):
    # Arthur's targeted ultimate selects an enemy hero. This is a known
    # target-type restriction, not a claim that other cast conditions passed.
    # https://pvp.qq.com/web201605/herodetail/166.shtml
    if own.get('presentation_config_id')==166 and slot==3:
        return own.get('camp') in (1,2) and target.get('kind')=='heroes' and target.get('camp')==3-own['camp']
    return True


class BotPolicy:
    def __init__(self, binding, touch_profile, learner, navigation=None,utility_learner=None,team_coordinator=None,position_settings=None):
        self.binding, self.profile, self.learner = binding, touch_profile, learner
        self.team_coordinator=team_coordinator
        self.enemy_motion_advice=None
        self.position_settings=position_settings
        self.scope = None
        self.last_tick = None
        self.skill_cursor = 0
        self.last_move_position = None
        self.last_move_target = None
        self.stuck_count = 0
        self.navigation = navigation
        self.progress = deque(maxlen=32)
        self.locked_target = None
        self.lock_until = 0
        self.blacklisted = {}
        self.recoveries = {}
        self.recovery_until = 0
        self.channel_until = 0
        self.hold_count = 0
        self.utility=UtilityControl(touch_profile,utility_learner)
        self.towers=TowerGuard(binding.get('tower_guard'))
        self.jungle=JungleTactics(binding.get('jungle_tactics')) if binding['role_id']==1 and (binding.get('jungle_tactics') or {}).get('enabled') is True else None

    def movement(self,label,frame,own,dx,dz,reason):
        direction=self.screen_direction(frame,own,dx,dz)
        if direction is None:return {**label,'reason':'camera_projection_not_calibrated'}
        width,height=self.profile['resolution'];center=self.profile['joystick_center'];radius=self.profile['joystick_radius_px']
        length=math.hypot(dx,dz)
        return {**label,'action':'MOVE','operation':'JOYSTICK','start':center,
                'end':[center[0]+radius*direction[0]/(width-1),center[1]+radius*direction[1]/(height-1)],
                'continuous_hold':True,'world_direction':[dx/length,dz/length],'reason':reason}

    def screen_direction(self,frame,own,dx,dz):
        length=math.hypot(dx,dz)
        if length<1e-6 or not self.profile.get('projection_calibrated'):return None
        xyz=own['position_raw'];matrix=frame.get('camera_matrix_raw');width,height=self.profile['resolution']
        first=project_position(xyz,matrix,width,height)
        second=project_position([xyz[0]+3000*dx/length,xyz[1],xyz[2]+3000*dz/length],matrix,width,height)
        if not first or not second:return None
        sx,sy=second['x']-first['x'],second['y']-first['y'];size=math.hypot(sx,sy)
        return (sx/size,sy/size) if size>=1 else None

    def skill_gesture(self,label,frame,own,target,slot,tick):
        if not skill_target_allowed(own,target,slot):
            return {**label,'action':'NOOP','operation':'NOOP','reason':'skill_target_type_not_supported'}
        specification=self.binding.get('skill_gestures',{}).get(str(slot),{'mode':'tap'})
        button=self.profile['buttons']['skill_'+str(slot)]
        result={**label,'action':'SKILL_'+str(slot),'operation':'TAP','start':button,
                'reason':'exploratory_attempt_after_client_checks','eligibility_complete':False,
                'aim_profile':specification['mode']}
        checks=self.binding.get('aim_checks',{})
        projection=None
        if checks.get('enabled'):
            projection,problem=target_projection(frame,own,target,self.profile,
                require_visible=checks.get('require_target_in_viewport',True))
            if problem:
                return {**label,'action':'NOOP','operation':'NOOP','reason':'skill_aim_guard_'+problem,
                        'aim_check':{'status':'blocked','reason':problem}}
        if specification['mode']!='tap':
            dx,dz=target['position_raw'][0]-own['position_raw'][0],target['position_raw'][2]-own['position_raw'][2]
            direction=projection['direction'] if projection else self.screen_direction(frame,own,dx,dz)
            if direction is None:
                return {**label,'reason':'skill_aim_projection_unknown'}
            strength=min(1,math.hypot(dx,dz)/specification.get('nominal_range_raw',8000)) if specification['mode']=='area_drag' else 1
            width,height=self.profile['resolution'];radius=specification.get('radius_px',70)
            result.update(operation='DRAG',end=[button[0]+direction[0]*radius*strength/(width-1),
                                               button[1]+direction[1]*radius*strength/(height-1)],
                          duration_ms=specification.get('duration_ms',250),
                          aim_semantics_complete=False)
        if checks.get('enabled'):
            result['aim_check']=verify_skill_label(result,frame,own,target,self.profile,
                require_visible=checks.get('require_target_in_viewport',True))
            if result['aim_check']['status'] in ('error','blocked'):
                return {**label,'action':'NOOP','operation':'NOOP','reason':'skill_aim_guard_rejected',
                        'aim_check':result['aim_check']}
        if specification.get('channel_wait_ms'):
            self.channel_until=tick+specification['channel_wait_ms']
        return result

    def role_waypoint(self,label,frame,own,intent):
        """Move to an observed role waypoint without pretending it is attackable."""
        label={**label,'role_duty':intent,'decision_source':'rule_role_duty','macro':intent['macro'],
               'role_task':intent['task'],'target_kind':'role_waypoint','target_position_raw':intent['waypoint']}
        point=intent['waypoint'];xyz=own['position_raw'];gap=math.hypot(point[0]-xyz[0],point[2]-xyz[2])
        if gap<=1800:return {**label,'reason':'role_waypoint_reached_wait_for_next_observation'}
        if own['client_control'].get('no_move') is not False:return {**label,'reason':'role_waypoint_movement_blocked_or_unknown'}
        dx,dz=point[0]-xyz[0],point[2]-xyz[2]
        route=self.navigation.route(xyz,point) if self.navigation and intent['macro']!='retreat' else None
        if route and route['goal_frontier_gap_raw']<.85*gap:
            dx,dz=route['waypoint'][0]-xyz[0],route['waypoint'][2]-xyz[2];label['navigation']=route
        safe=self.towers.direction(xyz,(dx,dz))
        if safe is None:return {**label,'reason':'role_waypoint_enemy_tower_blocks_route'}
        return self.movement(label,frame,own,*safe,'follow_observed_role_waypoint')

    def decide(self, frame):
        received = frame['host_receive_perf_ns']
        label = {'schema':'native-touch-label-v1','agent':self.binding['slot_id'],
                 'session_id':frame['session_id'],'source_sequence':frame['sequence'],
                 'source_tick':frame.get('source_tick'),'deadline_host_ns':received+750_000_000,
                 'action':'NOOP','operation':'NOOP','reason':None,'castable':None,
                 'information_scope':'all_collected_information', 'game_acceptance_verified':False}
        health=assess_positions(frame,self.position_settings)
        if health['enabled']:
            label['position_health']=health
            if health['blocked']:
                self.last_tick=None;self.locked_target=None;self.last_move_position=None;self.last_move_target=None
                self.progress.clear();self.channel_until=0
                if self.jungle:self.jungle.reset()
                return {**label,'reason':'global_hero_positions_unavailable','decision_source':'position_completeness_guard'}
        own, problem = context(frame, self.binding['hero_id'])
        if problem:
            label['reason'] = problem
            return label
        label['actor_identity'] = list(identity(own))
        clock = frame['match_clock']
        scope = (frame['session_id'],clock['source_identity'],identity(own))
        if self.scope != scope:
            self.utility=UtilityControl(self.profile,self.utility.learner)
            self.last_tick = None
            self.scope = scope
            self.last_move_position = None
            self.last_move_target = None
            self.stuck_count = 0
            self.progress.clear();self.locked_target=None;self.blacklisted.clear();self.recoveries.clear()
            self.recovery_until=0;self.channel_until=0
            if self.jungle:self.jungle.reset()
        tick = clock['logic_tick_ms']
        self.towers.observe(frame,own)
        team_intent=(self.team_coordinator.plan(frame,self.towers).get(self.binding['role_id']) if self.team_coordinator else None)
        if team_intent:label['team_intent']=team_intent
        if self.team_coordinator and self.team_coordinator.apply and getattr(self.team_coordinator,'duties',None) is not None and team_intent is None:
            return {**label,'reason':'role_duty_own_role_identity_missing_or_ambiguous','decision_source':'rule_role_duty'}
        previous, self.last_tick = self.last_tick, tick
        if previous is not None and tick<previous:
            self.utility=UtilityControl(self.profile,self.utility.learner)
            self.progress.clear();self.locked_target=None;self.blacklisted.clear();self.recoveries.clear()
            self.recovery_until=0;self.channel_until=0;self.stuck_count=0
            self.last_move_position=None;self.last_move_target=None
            if self.jungle:self.jungle.reset()
        if previous is None or tick <= previous:
            label['reason'] = 'need_two_advancing_match_ticks'
            return label
        if time.monotonic_ns() > label['deadline_host_ns']:
            label['reason'] = 'stale_observation'
            return label
        control = own['client_control']
        if control.get('frozen') or control.get('is_dying'):
            label['reason'] = 'self_frozen_or_dying'
            return label
        if self.towers.structures:label['tower_guard']=self.towers.evidence(own['position_raw'])
        if self.towers.contains(own['position_raw']):
            self.channel_until=0
            self.utility=UtilityControl(self.profile,self.utility.learner)
            if control.get('no_move') is not False:return {**label,'reason':'tower_escape_movement_blocked_or_unknown'}
            escape=self.towers.direction(own['position_raw'])
            if escape is None:return {**label,'reason':'tower_escape_direction_unresolved'}
            return self.movement({**label,'decision_source':'tower_guard','macro':'retreat'},frame,own,*escape,'leave_enemy_structure_exclusion_zone')
        if tick<self.channel_until:
            return {**label,'reason':'allow_provisional_channel_to_finish'}
        utility=self.utility.decide(label,frame,own,tick)
        if utility is not None:return utility
        buttons = self.profile['buttons']
        skills = {s['core_slot']:s for s in own.get('client_skills') or [] if s}
        for slot in (3,1,2):
            if skills.get(slot,{}).get('can_level_up') is True and 'upgrade_'+str(slot) in buttons:
                return {**label,'action':'UPGRADE_SKILL_'+str(slot),'operation':'TAP',
                        'start':buttons['upgrade_'+str(slot)],'reason':'client_can_level_up'}
        role_enforced=bool(self.team_coordinator and self.team_coordinator.apply and team_intent and team_intent.get('bypass_generic_fallback'))
        if role_enforced:
            label.update(role_duty=team_intent,role_task=team_intent['task'],decision_source='rule_role_duty')
            if team_intent.get('waypoint') is not None:return self.role_waypoint(label,frame,own,team_intent)
            if team_intent.get('target_identity') is None and not self.jungle:
                return {**label,'macro':team_intent['macro'],'reason':'role_duty_'+team_intent['basis']}
        candidates = [e for e in actors(frame) if identity(e) != identity(own) and
                      e.get('hp') is not None and e['hp'] > 0 and e['camp'] != own['camp'] and
                      not self.towers.contains(e['position_raw'])]
        if not candidates and not role_enforced:
            label['reason'] = 'no_readable_objective'
            return label
        learned = self.learner.predict_frame(frame,own)
        label['opponent_model'] = learned
        tactical_target,tactical=(self.jungle.choose(frame,own,self.towers,tick) if self.jungle else (None,None))
        if tactical:label['jungle_tactics']=tactical
        # Jungle favours neutral monsters; lanes favour enemy minions then structures.
        if self.binding['role_id'] == 1:
            preferred = [e for e in candidates if e['camp'] == 0 and e.get('actor_type_raw') == 1]
        else:
            preferred = [e for e in candidates if e['camp'] in (1,2) and e.get('actor_type_raw') in (1,2)]
        support=self.binding.get('opponent_focus_role')=='roam'
        if support:
            allies=[e for e in actors(frame) if e['kind']=='heroes' and e['camp']==own['camp'] and
                    identity(e)!=identity(own) and active(e) and not self.towers.contains(e['position_raw'])]
            threats=[e for e in candidates if e['kind']=='heroes' and e['camp'] not in (0,own['camp']) and
                     any(distance(e,a)<12000 for a in allies)]
            if threats:preferred=threats
            elif allies:
                ally=max(allies,key=lambda e:((e.get('client_values') or {}).get('incoming_gold') or 0,-distance(own,e)))
                preferred=[ally];candidates+=allies
        learned_macro = None
        if not role_enforced and learned['samples']>=200 and learned['macro_class_samples']>=30 and learned['macro_confidence']>=.65:
            learned_macro = learned['macro']
            if learned_macro=='hold' and tactical_target is None:
                self.hold_count+=1
                if self.hold_count<=2:
                    return {**label,'reason':'opponent_model_hold_proxy','decision_source':'opponent_goal_imitation'}
            else:self.hold_count=0
            selector={'approach_hero':lambda e:e['kind']=='heroes' and e['camp'] not in (0,own['camp']),
                      'approach_lane_unit':lambda e:e.get('actor_type_raw')==1 and e['camp'] in (1,2),
                      'approach_structure':lambda e:e.get('actor_type_raw')==2,
                      'approach_neutral':lambda e:e['camp']==0,
                      'assist_ally':lambda e:e['kind']=='heroes' and e['camp']==own['camp']}
            if learned_macro in selector and not (support and learned_macro in ('approach_neutral','approach_lane_unit')):
                preferred=[e for e in candidates if selector[learned_macro](e)] or preferred
        if tactical_target is not None:
            preferred=[tactical_target]
            if tactical_target not in candidates:candidates.append(tactical_target)
            if learned_macro=='hold':learned_macro=None
        elif self.jungle:
            # An unconstrained opponent proxy must not bypass the explicit fight safety gate.
            preferred=[e for e in preferred if e.get('kind')!='heroes' or e['camp']==own['camp']]
            candidates=[e for e in candidates if e.get('kind')!='heroes' or e['camp']==own['camp']]
        coordinated=False
        if self.team_coordinator and self.team_coordinator.apply and team_intent and not self.jungle:
            chosen=next((e for e in actors(frame) if list(identity(e))==team_intent.get('target_identity') and active(e) and
                not self.towers.contains(e['position_raw']) and self.towers.segment_safe(own['position_raw'],e['position_raw'])),None)
            if chosen and self.blacklisted.get(identity(chosen),0)<=tick:
                preferred=[chosen];coordinated=True
        if role_enforced:
            chosen=tactical_target if self.jungle and tactical_target is not None else next((e for e in actors(frame) if
                list(identity(e))==team_intent.get('target_identity') and active(e) and not self.towers.contains(e['position_raw'])),None)
            available=[chosen] if chosen is not None and self.blacklisted.get(identity(chosen),0)<=tick else []
            coordinated=bool(available);learned_macro=None
        else:available=[e for e in preferred or candidates if self.blacklisted.get(identity(e),0)<=tick]
        if not available and not role_enforced:
            available=[e for e in candidates if self.blacklisted.get(identity(e),0)<=tick]
        if not available:return {**label,'reason':'role_duty_no_safe_assigned_target' if role_enforced else 'objectives_temporarily_unreachable'}
        locked=next((e for e in available if identity(e)==self.locked_target),None)
        target=locked if locked and tick<self.lock_until else min(available,key=lambda e:distance(own,e))
        if identity(target)!=self.locked_target:
            self.locked_target=identity(target);self.lock_until=tick+8000;self.progress.clear()
        separation = distance(own,target)
        hp = own['hp']/own['max_hp'] if own.get('max_hp',0) > 0 else 0
        retreat = hp < .25 or learned_macro=='retreat' or bool(tactical and tactical.get('retreat'))
        ally_target=target['camp']==own['camp']
        label.update(target_identity=list(identity(target)),target_distance_raw=separation,
                     macro='retreat' if retreat else 'assist_ally' if ally_target else 'protect_ally' if support else tactical['macro'] if self.jungle and tactical_target is not None else 'farm_jungle' if self.binding['role_id']==1 else 'advance_lane',
                     decision_source='team_role_assignment' if coordinated else 'jungle_safety_and_engagement_rules' if tactical_target is not None else 'opponent_goal_imitation' if learned_macro else 'bootstrap_rules',
                     target_kind=target['kind'],target_camp=target['camp'])
        if role_enforced:
            label['decision_source']='rule_role_duty'
            if self.jungle and tactical_target is not None:
                label['role_task']='jungle_disengage' if retreat else 'bounded_jungle_engagement'
            if not retreat:
                label['macro']='assist_ally' if ally_target else tactical['macro'] if self.jungle and tactical_target is not None else 'fight_hero' if target['kind']=='heroes' else 'farm_jungle' if self.binding['role_id']==1 else 'advance_lane'
        if ally_target and not retreat and separation<=4500:
            return {**label,'reason':'support_position_near_ally_without_attacking_ally'}
        if not ally_target and not retreat and separation < self.binding.get('engage_distance_raw',6500) and self.towers.segment_safe(own['position_raw'],target['position_raw']):
            for index in range(3):
                slot = (self.skill_cursor+index)%3+1
                skill = skills.get(slot)
                if not skill_target_allowed(own,target,slot):continue
                if not cooldown_usable(own,slot):continue
                if separation>self.binding.get('skill_attempt_ranges_raw',{}).get(str(slot),self.binding.get('engage_distance_raw',6500)):
                    continue
                if not self.binding.get('exploratory_skill_attempts',False) or not skill:
                    continue
                if not (skill.get('is_cd_ready') is True and skill.get('is_enabled') is True and
                        skill.get('is_unloaded') is False and (skill.get('level',0)>0 or skill.get('usable_at_zero_level'))):
                    continue
                native = own.get('native_mechanics') or {}
                restrictions = (native.get('mechanics') or {}).get('skill_restrictions') or {}
                evidence = next((s for s in restrictions.get('slots') or [] if s['core_slot']==slot),{})
                if (evidence.get('cast_evidence') or {}).get('known_blocking') is True or evidence.get('engine_can_use_skill') is False:
                    continue
                self.skill_cursor = slot%3
                return self.skill_gesture(label,frame,own,target,slot,tick)
            if separation<=self.binding.get('basic_attack_distance_raw',self.binding.get('engage_distance_raw',6500)):
                return {**label,'action':'ATTACK','operation':'HOLD','start':buttons['attack'],
                        'duration_ms':200,'reason':'exploratory_basic_attack_in_configured_distance',
                        'eligibility_complete':False}
        if control.get('no_move') is not False:
            label['reason'] = 'movement_blocked_or_unknown'
            return label
        dx = target['position_raw'][0]-own['position_raw'][0]
        dz = target['position_raw'][2]-own['position_raw'][2]
        if retreat:
            dx,dz = -dx,-dz
        xyz = own['position_raw']
        if self.last_move_position is not None and self.last_move_target==identity(target):
            progress = distance({'position_raw':self.last_move_position},target)-separation
            self.stuck_count = self.stuck_count+1 if progress<100 else 0
        else:
            self.stuck_count = 0
        self.last_move_position = list(xyz)
        self.last_move_target = identity(target)
        self.progress.append((tick,separation,list(xyz)))
        while len(self.progress)>2 and tick-self.progress[1][0]>=2500:self.progress.popleft()
        route=self.navigation.route(xyz,target['position_raw']) if self.navigation and not retreat else None
        if route and route['goal_frontier_gap_raw']<.85*separation:
            dx,dz=route['waypoint'][0]-xyz[0],route['waypoint'][2]-xyz[2]
            label['navigation']=route
        if (len(self.progress)>=2 and tick-self.progress[0][0]>=2500 and
                self.progress[0][1]-separation<1200 and
                math.dist((xyz[0],xyz[2]),(self.progress[0][2][0],self.progress[0][2][2]))<2500):
            self.recovery_until=tick+3000
            count=self.recoveries.get(identity(target),0)+1;self.recoveries[identity(target)]=count
            self.progress.clear()
            if route:self.navigation.penalize(route['first_edge'])
            label['stuck_window_detected']=True
            if count>=2:
                self.blacklisted[identity(target)]=tick+25000
                label['target_temporarily_blacklisted']=True
        if tick<self.recovery_until or self.stuck_count>=3:
            dx,dz = (-dz,dx) if self.recoveries.get(identity(target),0)%2 else (dz,-dx)
            label['obstacle_escape_heuristic'] = True
        if not role_enforced and tactical_target is None and not retreat and 'navigation' not in label and tick>=self.recovery_until and self.stuck_count<3 and learned['samples']>=200 and learned['class_samples']>=30 and learned['confidence']>=.65:
            if learned['direction_class']==16:
                self.hold_count+=1
                if self.hold_count<=2:return {**label,'reason':'opponent_model_stationary','decision_source':'opponent_imitation'}
            else:
                self.hold_count=0
                angle = learned['direction_class']*2*math.pi/16
                sign = 1 if own['camp']==1 else -1
                lx,lz=sign*math.cos(angle),sign*math.sin(angle)
                if lx*dx+lz*dz>.25*math.hypot(dx,dz):
                    dx,dz=lx,lz
                    label['decision_source'] = 'opponent_movement_imitation'
        if (not retreat and self.enemy_motion_advice and
                ('navigation' not in label or getattr(self.enemy_motion_advice,'supports_navigation_steering',False) is True) and
                not label.get('obstacle_escape_heuristic')):
            dx,dz,advice=self.enemy_motion_advice.adjust(frame,own,target,dx,dz,self.towers)
            label['neural_motion_advice']=advice
            if advice.get('applied'):label['decision_source']='rules_with_bounded_neural_enemy_motion_advice'
        length = math.hypot(dx,dz)
        if length<1e-6:
            label['reason'] = 'zero_movement_vector'
            return label
        safe=self.towers.direction(xyz,(dx,dz))
        if safe is None:return {**label,'reason':'enemy_structure_blocks_movement'}
        changed=math.hypot(safe[0]/math.hypot(*safe)-dx/length,safe[1]/math.hypot(*safe)-dz/length)>.001
        if changed:label['tower_route_adjusted']=True
        return self.movement(label,frame,own,*safe,'avoid_enemy_structure_on_route' if changed else 'joystick_toward_projected_world_direction')
