"""Explicit evidence gates for gradual neural adoption; never deploys a model."""


def assess(report,own_hero=175,shadow=None):
    parts=[report.get(k,{}) for k in ('validation','test')]
    paired=[p.get('paired_previous_direction_comparison',{}) for p in parts]
    calibrated=[p.get('direction_ece_10_bins') for p in parts]
    trained=report.get('trained_role_hero_pairs',[])
    checks={
        'whole_match_holdout':report.get('whole_match_partitioning') is True and all(p.get('samples',0)>=1000 for p in parts),
        'paired_direction_gain_at_least_2pp':all(p.get('samples',0)>=1000 and p.get('model_minus_baseline') is not None and p['model_minus_baseline']>=.02 for p in paired),
        'calibration_ece_at_most_0_10':all(v is not None and v<=.10 for v in calibrated),
        'all_five_roles_without_paired_regression':all(all(p.get('paired_comparison_by_role',{}).get(str(r),{}).get('samples',0)>=500 and
            p.get('paired_comparison_by_role',{}).get(str(r),{}).get('model_minus_baseline') is not None and
            p['paired_comparison_by_role'][str(r)]['model_minus_baseline']>=0 for r in range(5)) for p in parts),
        'own_hero_training_embedding_supported':any(hero==own_hero for role,hero in trained),
        'capture_integrity_clear':not report.get('capture_integrity',{}).get('active',True),
        'evaluated_checkpoint_matches_live_shadow':bool(report.get('checkpoint_sha256') and shadow and
            report['checkpoint_sha256']==shadow.get('checkpoint_sha256')),
        'live_shadow_latency_and_freshness':bool(shadow and shadow.get('status')=='forecast_only' and
            shadow.get('latency_samples',0)>=100 and shadow.get('frame_age_ms',1e10)<=350 and
            shadow.get('forecast_frame_age_p95_ms',1e10)<=350 and shadow.get('inference_p95_ms',1e10)<=50),
        'controlled_neural_policy_outcome_verified':report.get('controlled_policy_outcome_verified') is True,
    }
    advice_keys=['whole_match_holdout','paired_direction_gain_at_least_2pp','calibration_ece_at_most_0_10',
        'all_five_roles_without_paired_regression','capture_integrity_clear','live_shadow_latency_and_freshness',
        'evaluated_checkpoint_matches_live_shadow']
    advice_ready=all(checks[k] for k in advice_keys)
    return {'schema':'native-neural-readiness-v1','stage':'shadow_evaluation',
        'checks':checks,'blocked_by':[k for k,v in checks.items() if not v],
        'stage_readiness':{'shadow_evaluation':True,'limited_enemy_motion_advice':advice_ready,
            'own_actor_embedding_supported':checks['own_hero_training_embedding_supported'],
            'broad_policy_release':all(checks.values())},
        'limited_advice_blocked_by':[k for k in advice_keys if not checks[k]],
        'controlled_outcomes_required_for_broad_release_not_for_initial_advice':True,
        'automatic_promotion_enabled':False,'controls_device':False,
        'stages':['shadow_evaluation','limited_neural_advice_with_fallback','restricted_action_policy','coordinated_on_policy_training'],
        'thresholds_are_engineering_requirements_not_proof_of_win_rate':True}
