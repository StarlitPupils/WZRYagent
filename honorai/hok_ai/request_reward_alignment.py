"""Read-only scheduled-request/state/reward ledger, with no execution inference.

Team reward here means comparable state changes inside the bounding interval.
It is not causal credit for the request, an execution acknowledgement or a hit.
"""
from collections import Counter
import copy
import hashlib
import json

from .shared_command_alignment import SharedCommandStateIndex
from .bot_team import team_reward
from .operation_alignment import IDENTITY_KEYS, NATIVE_CHANNELS

SCHEMA='native-request-state-reward-ledger-v1'
ENTITY_FIELDS=(*IDENTITY_KEYS,'kind','id','config_id','actor_type_raw','position_raw',
               'placement_hint','hp','max_hp','client_values','client_control','relation_to_self')


def project_reward_state(envelope):
    """Retain join fields and original reward inputs; don't invent absent values."""
    result={k:copy.deepcopy(v) for k,v in envelope.items() if k!='frame'}
    frame=envelope.get('frame') or {}
    result['frame']={k:copy.deepcopy(frame[k]) for k in
        ('session_id','sequence','self_id','self_camp','match_clock','derived_frame_schema',
         'player_binding_observation',*NATIVE_CHANNELS) if k in frame}
    result['frame']['entities']=[{k:copy.deepcopy(e[k]) for k in ENTITY_FIELDS if k in e}
                                 for e in frame.get('entities') or []]
    return result


class RequestRewardLedger:
    def __init__(self,states):
        self.states=[project_reward_state(s) for s in states]
        self.index=SharedCommandStateIndex(self.states)
        self.rewards={};self.heroes={};self.counts=Counter();self.reasons=Counter()

    def observe(self,command):
        alignment=self.index.align(command)
        actor=alignment.get('actor_identity');camp=actor[3] if actor and len(actor)==4 else None
        provenance={k:command.get(k) for k in ('source_snapshot_sha256','source_command_index',
            'command_context','observed_clock_scope','frame_number_raw','class_name')}
        request_id=hashlib.sha256(json.dumps(provenance,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        reason=[];reward_ref=None
        linked=alignment['per_command_state_frame_aligned']
        if linked and camp in (1,2):
            bounds=alignment['state_indices']
            token=(alignment['match_id'],camp,*bounds)
            reward_ref=hashlib.sha256(json.dumps(token,separators=(',',':')).encode()).hexdigest()
            if reward_ref not in self.rewards:
                a,b=(self.states[i]['frame'] for i in bounds)
                # Declare an analysis perspective explicitly. Never mutate the
                # recorded observer camp, or archive a fictitious own player.
                if any(type((f.get('match_clock') or {}).get('paused')) is not bool for f in (a,b)):
                    observed=dict(valid=False,reason='pause_state_unknown')
                else:observed=team_reward(dict(a,self_camp=camp),dict(b,self_camp=camp))
                self.rewards[reward_ref]=dict(schema='native-bracket-team-reward-observation-v1',
                    reward_observation_id=reward_ref,match_id=alignment['match_id'],perspective_camp=camp,
                    state_indices=bounds,game_tick_interval_ms=alignment['game_tick_interval_ms'],
                    game_frame_interval=alignment['game_frame_interval'],observation=observed,
                    causal_credit_verified=False,execution_verified=False,training_enabled=False,
                    contains_multiple_possible_causes=True,duplicate_request_views_not_summed=True)
            reward=self.rewards[reward_ref]['observation']
            if not reward['valid']:reason.append('reward_unavailable:'+reward['reason'])
            elif reward['partial_observation']:reason.append('reward_coverage_partial')
        else:reason.append('state_alignment:'+str(alignment.get('reason') or 'actor_camp_unknown'))
        # No current queue format provides an executed-command receipt. A
        # caller setting command.execution_verified=True is not such evidence.
        reason.extend(('engine_execution_receipt_unavailable','coordinate_phase_unverified',
                       'verified_role_assignment_unavailable'))
        kind=command.get('kind','unknown')
        if kind in ('move_request','directional_skill_request','position_skill_request',
                    'move_direction','rotate_direction','directional_skill','position_skill'):
            reason.append('world_action_geometry_uncalibrated')
        row=dict(schema=SCHEMA,request_id=request_id,request_provenance=provenance,
            request_kind=kind,request_fields_raw=copy.deepcopy(command.get('fields') or {}),
            actor_identity=actor,hero_id=actor[2] if actor else None,
            match_id=alignment.get('match_id'),alignment=alignment,reward_observation_ref=reward_ref,
            state_link_verified=linked,request_execution_verified=False,
            causal_reward_verified=False,offline_rl_training_enabled=False,
            imitation_training_enabled=False,absence_is_noop=False,unknown_reasons=reason)
        self.counts['requests']+=1;self.counts['state_linked_requests']+=int(linked)
        self.counts['offline_rl_eligible_requests']+=0
        self.reasons.update(reason)
        if actor:
            stats=self.heroes.setdefault(tuple(actor),Counter())
            stats['requests']+=1;stats['state_linked']+=int(linked);stats[kind]+=1
            if reward_ref and self.rewards[reward_ref]['observation']['valid']:stats['requests_with_observed_team_reward']+=1
        return row

    def summary(self):
        valid=[r for r in self.rewards.values() if r['observation']['valid']]
        return dict(schema='native-request-state-reward-audit-v1',counts=dict(self.counts),
            unique_reward_windows=len(self.rewards),valid_observed_reward_windows=len(valid),
            complete_coverage_reward_windows=sum(not r['observation']['partial_observation'] for r in valid),
            unknown_reasons=dict(self.reasons),heroes=[dict(actor_identity=list(k),hero_id=k[2],counts=dict(v))
                for k,v in sorted(self.heroes.items())],training_enabled=False,absence_is_noop=False,
            causal_credit_verified=False,queue_request_is_execution=False,
            rewards_are_state_bracket_proxies=True,duplicate_request_reward_views_not_summed=True)
