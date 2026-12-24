"""Read-only spectator views and evidence gates; wire snapshots stay intact."""
from collections import Counter
from .bot_observation import actors,identity,position
from .bot_learning import OpponentLearner
from .bot_roles import ROLES
from .capture_stagnation import EnemyStagnationGuard
from .observation_views import NativeFrame

SCHEMA='native-spectator-observation-v1'
WIRE_KEYS=('self_id','self_camp','match_clock','match_clock_seconds')

def native_clock(frame):
    """Observation time belongs to the received spectator timeline, not live wall time."""
    clocks=[]
    for name in ('native_core_observation','native_vision_observation','native_mechanics_observation'):
        channel=frame.get(name) or {};value=channel.get('core_logic_tick_ms')
        if type(value) is not int or value<0 or channel.get('session_id')!=frame.get('session_id'):return None
        clocks.append(value)
    if max(clocks)-min(clocks)>250:return None
    return {'logic_tick_ms':clocks[-1],'last_logic_tick_ms':clocks[-1],
        'source_identity':frame['session_id']^0x535045435441544f,'paused':False,
        'clock_domain':'spectator_received_logic_ms','source':'three_checked_native_channel_clocks',
        'live_server_delay_ms':None}

def analysis_view(frame):
    context=frame.get('spectator_observation')
    if not context:return frame
    view=NativeFrame(frame)
    view['self_id']=None;view['self_camp']=None
    view['match_clock']=context.get('analysis_clock')
    view['match_clock_seconds']=view['match_clock']['logic_tick_ms']/1000 if view['match_clock'] else None
    view['entities']=[{**a,'relation_to_self':'spectator_observed'} if a.get('kind')=='heroes' else a for a in frame['entities']]
    return view

def camp_view(frame,camp):
    # An explicit analysis perspective for role evidence; it is never archived as
    # the observer's account/camp and never reaches a game input controller.
    view=NativeFrame(frame);view['self_camp']=3-camp
    if isinstance(frame,NativeFrame):
        # These caches depend on the same immutable actors, clock and each
        # actor's camp, rather than the analysis perspective's self_camp.
        view._actor_view=tuple(actors(frame));view._sorted_heroes=frame._sorted_heroes
        view._rich_vectors=frame._rich_vectors;view._enemy_buildings=frame._enemy_buildings
    return view

class SpectatorObservation:
    def __init__(self,group,*,user_confirmed_pause=None,partition=None):
        self.user_confirmed_pause=dict(user_confirmed_pause) if user_confirmed_pause else None
        if not isinstance(group,str) or not group:raise ValueError('Spectator split group required')
        if partition is not None and partition not in ('train','validation','test'):raise ValueError('Unknown spectator partition')
        self.group=group;self.partition=partition;self.last=None;self.advances=0
        self.learners={(camp,role):OpponentLearner(focus_role=role,allow_human_observation=True)
                       for camp in (1,2) for role in ROLES}
        for learner in self.learners.values():learner.focus.settings={'require_support_equipment':True}
        self.guards={camp:EnemyStagnationGuard() for camp in (1,2)}
        self.integrity_alert_active=False

    def annotate(self,frame):
        reasons=[];native=native_clock(frame);clock=frame.get('match_clock') or native
        pause=self.user_confirmed_pause
        if pause and clock:
            scope=[frame['session_id'],clock['source_identity']]
            if scope==pause.get('scope') and clock['logic_tick_ms']==pause.get('tick_ms'):
                clock={**clock,'paused':True,'pause_source':'user_confirmed_replay_pause'}
            else:self.user_confirmed_pause=None
        if native is None:reasons.append('three_native_channel_clocks_unavailable_or_incoherent')
        elif clock and abs(clock['logic_tick_ms']-native['logic_tick_ms'])>250:
            reasons.append('native_and_managed_received_clocks_disagree')
        heroes=[a for a in actors(frame) if a.get('kind')=='heroes' and a.get('camp') in (1,2)]
        if any(a.get('kind')=='heroes' and a.get('position_read_status')=='backend_unverified_or_changed'
               for a in frame.get('entities',())):
            reasons.append('position_backend_unverified_or_changed')
        keys=[identity(a) for a in heroes]
        if len(heroes)!=10 or len(set(keys))!=10 or Counter(a['camp'] for a in heroes)!={1:5,2:5}:
            reasons.append('ten_distinct_players_five_per_camp_unavailable')
        missing=[]
        for a in heroes:
            skills={s['core_slot']:s for s in a.get('client_skills') or [] if s}
            if (position(a) is None or a.get('client_control') is None or a.get('hp') is None or
                    a.get('client_skill_array_read') is not True or not {0,1,2,3}.issubset(skills)):
                missing.append(list(identity(a)))
        if missing:reasons.append('player_position_health_or_skill_fields_unavailable')
        current=(frame['session_id'],clock['source_identity'],clock['logic_tick_ms']) if clock else None
        if not clock or clock.get('paused'):
            reasons.append('advancing_spectator_clock_unavailable');self.advances=0
        elif self.last and current[:2]==self.last[:2] and 0<current[2]-self.last[2]<=2000:
            self.advances+=1
        elif self.last is None or current[:2]!=self.last[:2] or current[2]!=self.last[2]:self.advances=0
        self.last=current
        if reasons:self.advances=0;self.last=None
        if self.advances<2:reasons.append('waiting_for_three_advancing_observations')
        if len(heroes)!=10:clock=None
        context={'schema':SCHEMA,'mode':'spectator','game_input_enabled':False,'observer_is_player':False,
            'wire_state':{k:frame.get(k) for k in WIRE_KEYS},'analysis_clock':clock,
            'learning_ready':not reasons,'blocking_reasons':reasons,'hero_count':len(heroes),
            'heroes_by_camp':{str(c):[{'actor_identity':list(identity(a)),'hero_id':a['presentation_config_id']}
                for a in heroes if a['camp']==c] for c in (1,2)},
            'players_with_missing_fields':missing,'training_split_group':self.group,
            'actual_input_observed':False,'live_server_delay_ms':None,
            'full_game_truth_verified':False}
        frame['spectator_observation']=context
        if self.partition is not None:context['prospective_training_partition']=self.partition
        return frame

    def integrity(self,frame,*,active=True):
        reports={c:self.guards[c].check(camp_view(frame,c),active=active) for c in (1,2)}
        blocked=[r for r in reports.values() if r['learning_blocked']]
        previous=self.integrity_alert_active;self.integrity_alert_active=bool(blocked)
        monitoring=any(r['monitoring_active'] for r in reports.values())
        return {'schema':'native-spectator-stagnation-v1','status':'error' if blocked else 'watching' if monitoring else 'unavailable',
            'new_alert':bool(blocked) and not previous,
            'alert_resolved':previous and not blocked,'monitoring_active':monitoring,
            'monitoring_suppressed_reason':None if monitoring else 'match_inactive_or_clock_unavailable',
            'learning_blocked':bool(blocked),'from_tick_ms':min(r['from_tick_ms'] for r in blocked) if blocked else None,
            'to_tick_ms':(frame.get('match_clock') or {}).get('logic_tick_ms'),
            'by_observed_camp':{str(c):r for c,r in reports.items()},'threshold_seconds':20,'minimum_players_per_camp':3}

    def roles_and_labels(self,frame):
        labels=[];candidates=[];reports={};views={c:camp_view(frame,c) for c in (1,2)}
        for (camp,role),learner in self.learners.items():
            rows=learner.observe(views[camp])
            selected=learner.focus.assignment
            if selected:candidates.append((selected,ROLES.index(role)))
            reports[f'{camp}:{role}']=learner.focus.report();labels.extend(rows)
        counts=Counter(key for key,role in candidates)
        roles={key:role for key,role in candidates if counts[key]==1}
        labels=[r for r in labels if tuple(r['actor_identity']) in roles]
        return roles,reports,labels

    def reset_transitions(self):
        for learner in self.learners.values():learner.previous.clear()

    def save_models(self,folder):
        for (camp,role),learner in self.learners.items():
            temporary=folder/f'camp-{camp}-{role}-model.tmp.npz';learner.save(temporary)
            temporary.replace(folder/f'camp-{camp}-{role}-latest-model.npz')
