"""Evidence-only challenger evaluation. No model loading, promotion or game inputs."""
import math


def wilson_lower(wins,total,z=1.96):
    if not total:return None
    p=wins/total;den=1+z*z/total
    return (p+z*z/(2*total)-z*math.sqrt(p*(1-p)/total+z*z/(4*total*total)))/den


def evaluate_challenger(records,*,candidate_sha,champion_sha,training_groups,minimum_pairs=100):
    """Count complete side-swapped pairs as one unit, never correlated game frames.

    Evidence must come from a verified rollout/outcome assembler. This gate
    evaluates candidate vs this champion only, and makes no professional claim.
    """
    if candidate_sha==champion_sha or minimum_pairs<20:raise ValueError('Distinct candidates and >=20 independent pairs required')
    groups=set(training_groups);pairs={};rejected=[];seen=set()
    for row in records:
        reasons=[]
        match=row.get('match_id');pair=row.get('evaluation_pair_id')
        if not isinstance(match,str) or not match or match in seen:reasons.append('duplicate_or_missing_match')
        else:seen.add(match)
        if not isinstance(pair,str) or not pair:reasons.append('missing_pair')
        if not row.get('capture_group') or row['capture_group'] in groups:reasons.append('training_session_overlap_or_unknown')
        if row.get('candidate_sha256')!=candidate_sha or row.get('champion_sha256')!=champion_sha:reasons.append('checkpoint_mismatch')
        if row.get('candidate_camp') not in (1,2) or row.get('winner_camp') not in (1,2):reasons.append('unknown_outcome')
        if not all(row.get(k) is True for k in ('full_match','identity_time_verified','coordinates_verified',
                'five_role_policy_control_verified','no_safety_override','reward_outcome_verified')):reasons.append('incomplete_control_or_data_evidence')
        metrics=row.get('metrics',{})
        for name,maximum in (('input_start_latency_p95_ms',150.),('tower_deaths',0.),('invalid_target_casts',0.)):
            value=metrics.get(name)
            if type(value) not in (int,float) or not math.isfinite(value) or value<0 or value>maximum:
                reasons.append('safety_or_latency:'+name)
        if reasons:rejected.append(dict(match_id=match,reasons=reasons));continue
        pairs.setdefault(pair,[]).append(row)
    complete=[];incomplete=[]
    for key,rows in pairs.items():
        if len(rows)!=2 or {r['candidate_camp'] for r in rows}!={1,2}:
            incomplete.append(key);continue
        wins=sum(r['winner_camp']==r['candidate_camp'] for r in rows)
        complete.append(1. if wins==2 else .5 if wins==1 else 0.)
    decisive=[score for score in complete if score!=.5]
    lower=wilson_lower(sum(decisive),len(decisive))
    reasons=[]
    if rejected:reasons.append('invalid_evaluation_records')
    if incomplete:reasons.append('unpaired_side_swaps')
    if len(complete)<minimum_pairs:reasons.append('insufficient_independent_match_pairs')
    if len(decisive)<20:reasons.append('insufficient_decisive_match_pairs')
    if lower is None or lower<=.5:reasons.append('win_score_confidence_lower_bound_not_above_champion')
    return dict(schema='policy-challenger-evaluation-v1',eligible_for_review=not reasons,
        complete_pairs=len(complete),pair_score=sum(complete)/len(complete) if complete else None,
        decisive_pairs=len(decisive),decisive_pair_win_wilson_lower_95=lower,
        rejected_records=rejected,incomplete_pairs=incomplete,
        rejection_reasons=reasons,automatic_promotion=False,controls_device=False,
        professional_strength_verified=False,comparison_scope='specified_frozen_champion_only')
