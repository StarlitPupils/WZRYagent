"""Field-level request evidence. These masks never authorize a policy consumer."""
from collections import Counter,defaultdict

KNOWN_KINDS={'move_direction','rotate_direction','stop_move','basic_attack','target_skill','directional_skill','position_skill'}


class RequestLabelAudit:
    def __init__(self):
        self.counts=Counter();self.heroes=defaultdict(Counter);self.reasons=Counter()

    def observe(self,command,ledger):
        provenance=ledger.get('request_provenance') or {}
        for key in ('source_snapshot_sha256','source_command_index','class_name','frame_number_raw','command_context','observed_clock_scope'):
            if key not in provenance or provenance[key]!=command.get(key):raise ValueError('Request/ledger provenance mismatch')
        alignment=ledger.get('alignment') or {};fields=command.get('fields') or {};kind=command.get('kind')
        stable=command.get('read_stability_verified') is True and command.get('code_fingerprints_verified') is True
        linked=ledger.get('state_link_verified') is True and alignment.get('per_command_state_frame_aligned') is True
        observed=alignment.get('controlled_actor_observed_in_command_frame') is True
        identity=alignment.get('actor_identity') if linked and observed else None
        identity_ok=isinstance(identity,list) and len(identity)==4 and all(type(x) is int for x in identity)
        decoded=command.get('decode_status')=='decoded_declared_fields' and kind in KNOWN_KINDS
        kind_mask=stable and linked and identity_ok and decoded
        degree=fields.get('degree_raw');raw_direction=type(degree) is int and -32768<=degree<=32767
        position=fields.get('position_raw');raw_position=isinstance(position,list) and len(position)==2 and all(type(v) is int and -(2**31)<=v<2**31 for v in position)
        target=alignment.get('target_identity');target_ok=(alignment.get('target_status')=='stable_identity_in_bounding_states' and
            isinstance(target,list) and len(target)==4 and all(type(x) is int for x in target))
        masks=dict(request_kind=kind_mask,actor_identity=stable and linked and identity_ok,
            scheduled_frame_interval=stable and linked,direction_raw=kind_mask and raw_direction,
            cast_position_raw=kind_mask and raw_position,target_identity=kind_mask and target_ok,
            world_direction=False,world_cast_position=False,engine_execution=False,actual_hit=False,
            negative_or_noop=False)
        reasons=[]
        if not stable:reasons.append('read_or_code_evidence_unverified')
        if not linked:reasons.append('state_alignment:'+str(alignment.get('reason') or 'unavailable'))
        if not identity_ok:reasons.append('same_frame_controlled_actor_observation_unavailable')
        if not decoded:reasons.append('request_kind_unknown_or_undecoded')
        if kind in ('move_direction','rotate_direction','directional_skill'):reasons.append('world_direction_calibration_unavailable')
        if kind=='position_skill':reasons.append('world_cast_position_calibration_unavailable')
        self.counts['observed_requests']+=1
        self.counts['requests_with_exact_actor_and_frame']+=int(masks['actor_identity'])
        self.counts['requests_with_kind_evidence']+=int(kind_mask)
        for key,value in masks.items():self.counts['evidence_mask:'+key]+=int(value)
        bucket=str(identity[2]) if identity_ok else 'owner_unknown'
        stats=self.heroes[bucket];stats['observed_requests']+=1;stats['request_kind_evidence']+=int(kind_mask)
        stats['state_linked']+=int(linked);stats['kind:'+str(kind)]+=1
        for key,value in masks.items():stats['mask:'+key]+=int(value)
        self.reasons.update(reasons)
        return dict(schema='request-supervision-evidence-v1',request_id=ledger['request_id'],
            match_id=alignment.get('match_id') if linked else None,actor_identity=identity if identity_ok else None,
            request_kind=kind if decoded else None,game_tick_interval_ms=alignment.get('game_tick_interval_ms') if linked else None,
            evidence_masks=masks,unknown_reasons=reasons,training_enabled=False,
            policy_action_label_eligible=False,imitation_target_semantics='observed_scheduled_request_not_executed_action',
            request_presence_is_not_a_negative_example=True,absence_is_noop=False)

    def summary(self):
        return dict(schema='request-supervision-audit-v1',counts=dict(self.counts),
            by_hero={k:dict(v) for k,v in sorted(self.heroes.items())},unknown_reasons=dict(self.reasons),
            positive_request_evidence_does_not_verify_occurrence_detector_negatives=True,
            training_enabled=False,policy_action_labels_enabled=False,absence_is_noop=False,
            complete_match_or_ten_player_operation_coverage_verified=False)
