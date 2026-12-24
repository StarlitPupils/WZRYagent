"""Train-only experience weighting with explicit provenance and unchanged labels."""
from collections import Counter,defaultdict
import math
import numpy as np
from .bot_observer import SLOTS

TIERS=('professional','historical')


def replay_policy(config):
    policy=config.get('experience_replay')
    if policy is None:return None
    if (policy.get('schema')!='observer-experience-replay-v1' or
            set(policy.get('target_training_mass',{}))!=set(TIERS)):
        raise ValueError('Invalid experience replay policy')
    weights=policy['target_training_mass']
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in weights.values()):
        raise ValueError('Positive finite replay weights required')
    if not math.isclose(sum(weights.values()),1.) or weights['professional']<=weights['historical']:
        raise ValueError('Professional replay must dominate a normalized mixture')
    return policy


def tag_rows(rows,tier):
    if tier not in TIERS:raise ValueError('Explicit source experience tier required')
    for row in rows:row['training_experience_tier']=tier


def compatibility_audit(rows):
    """Validate actual model inputs; unknown supervision remains unknown."""
    tiers=Counter();pairs=defaultdict(Counter);known=Counter();unknown=Counter()
    for r in rows:
        tier=r.get('training_experience_tier')
        if tier not in TIERS:raise ValueError('Missing replay provenance')
        features=np.asarray(r['features']);players=np.asarray(r['players'])
        if features.shape!=(128,) or players.shape!=(10,16) or not np.isfinite(features).all() or not np.isfinite(players).all():
            raise ValueError('Incompatible replay input shape or nonfinite values')
        actor=r.get('actor_identity',[]);hero=r.get('hero_id');role=r.get('role_id')
        if (len(actor)!=4 or type(hero) is not int or not 0<hero<1024 or actor[2]!=hero or
                actor[3] not in (1,2) or type(role) is not int or not 0<=role<=5):
            raise ValueError('Incompatible replay actor identity')
        if (r.get('slot_order')!=list(SLOTS) or len(r.get('skill_transition_known',[]))!=len(SLOTS) or
                len(r.get('skill_transition_labels',[]))!=len(SLOTS) or
                any(type(k) is not bool for k in r['skill_transition_known']) or
                any(type(y) is not int or y not in (0,1) for y in r['skill_transition_labels'])):
            raise ValueError('Incompatible replay skill slots or unknown masks')
        if (len(r.get('player_mask',[]))!=10 or any(type(x) is not bool for x in r['player_mask']) or
                not np.isin(players[:,8:],[0,1]).all()):raise ValueError('Incompatible replay player masks')
        d=r.get('direction_proxy')
        if d is not None and (type(d) is not int or not 0<=d<=16):raise ValueError('Incompatible replay direction')
        if not 80<=r['to_tick_ms']-r['from_tick_ms']<=1500:raise ValueError('Incompatible replay interval')
        if not isinstance(r.get('match_id'),str) or not r['match_id']:raise ValueError('Replay match identity required')
        if r.get('observation_mode')=='spectator' and not r.get('training_split_group'):
            raise ValueError('Replay spectator group required')
        tiers[tier]+=1;pairs[tier][f'{role}:{hero}']+=1
        known[tier]+=sum(r['skill_transition_known']);unknown[tier]+=sum(not x for x in r['skill_transition_known'])
    return dict(schema='observer-replay-compatibility-v1',compatible=True,rows_by_tier=dict(tiers),
        role_hero_rows_by_tier={k:dict(v) for k,v in pairs.items()},known_skill_labels=dict(known),
        unknown_skill_labels=dict(unknown),unknown_labels_imputed=False,hero_id_remapping=False,
        features_or_labels_rewritten=False,weights_migrated_from_legacy_network=False)


def experience_weights(rows,windows,indices,role_weights,policy):
    """Normalize train-window mass after role balance; never inspect held-out rows."""
    counts=Counter();mass=Counter()
    for i in indices:
        r=rows[windows[i][-1]];tier=r['training_experience_tier']
        if tier not in TIERS:raise ValueError('Unknown window experience tier')
        counts[tier]+=1;mass[tier]+=role_weights[r['role_id']]
    if any(not mass[t] for t in TIERS):raise ValueError('Both replay tiers need eligible training windows')
    targets=policy['target_training_mass']
    factors={t:len(indices)*targets[t]/mass[t] for t in TIERS}
    return factors,dict(target_training_mass=targets,eligible_train_windows=dict(counts),
        train_only_tier_multipliers=factors,
        effective_mass_after_role_balance={t:mass[t]*factors[t]/len(indices) for t in TIERS},
        normalization_uses_train_only=True,heldout_metrics_weighted=False,
        per_head_mass_may_differ_due_to_unknown_masks_and_turn_weights=True)


def merge_registry(target,addition):
    for key,value in addition.items():
        if key in target and target[key]!=value:raise ValueError('Replay source partition conflict')
        target[key]=value
