"""Disjoint motion scenes and exact paired error accounting; no device controls."""
from collections import Counter,defaultdict
import math
import numpy as np
from .effect_journal import read_effect_events


def previous_direction(row):
    motion=row.get('motion_history',[0.]*8)
    if not motion[3]:return None
    return 16 if motion[2] else round(math.atan2(motion[1],motion[0])*16/math.tau)%16


def motion_scene(row):
    truth=row.get('direction_proxy');previous=previous_direction(row)
    if truth is None:return 'direction_unknown'
    if previous is None:return 'history_unknown'
    if previous==truth:return 'remain_stopped' if truth==16 else 'straight'
    if previous==16:return 'start_moving'
    if truth==16:return 'stop_moving'
    steps=min(abs(truth-previous),16-abs(truth-previous))
    return 'turn_small_22_5_to_45_degrees' if steps<=2 else 'turn_large_over_45_degrees'


class MotionMetrics:
    def __init__(self):
        self.groups=defaultdict(Counter)

    def observe(self,row,probabilities):
        p=np.asarray(probabilities,dtype=float)
        if p.shape!=(17,) or not np.isfinite(p).all() or (p<0).any() or not np.isclose(p.sum(),1.,atol=1e-5):
            raise ValueError('Valid 17-class probabilities required')
        truth=row.get('direction_proxy');previous=previous_direction(row);pred=int(p.argmax())
        scene=motion_scene(row)
        scopes=('all',f'hero:{row["hero_id"]}',f'role:{row["role_id"]}',
            f'hero_role:{row["hero_id"]}:{row["role_id"]}',f'scene:{scene}',
            f'hero_role_scene:{row["hero_id"]}:{row["role_id"]}:{scene}',
            f'experience:{row.get("training_experience_tier","unspecified")}')
        for scope in scopes:
            c=self.groups[scope];c['observations']+=1
            if truth is None:c['unknown_direction']+=1;continue
            c['labeled']+=1;c['model_correct']+=int(pred==truth)
            c['negative_log_likelihood']-=math.log(max(1e-12,p[truth]))
            if truth<16:
                c['moving']+=1;steps=min(abs(pred-truth),16-abs(pred-truth))
                c['moving_angle_sum']+=180 if pred==16 else steps*22.5
            if previous is None:c['unknown_previous_direction']+=1;continue
            c['paired']+=1;c['paired_model_correct']+=int(pred==truth)
            c['baseline_correct']+=int(previous==truth)
            c['baseline_correct_model_wrong']+=int(previous==truth and pred!=truth)
            c['baseline_wrong_model_correct']+=int(previous!=truth and pred==truth)
            c['both_wrong']+=int(previous!=truth and pred!=truth)
            if previous!=truth:c['changed']+=1;c['change_correct']+=int(pred==truth)
        return dict(scene=scene,previous_direction=previous,predicted_direction=pred,
            truth_direction=truth,probabilities=p.tolist())

    def report(self):
        result={}
        for scope,c in sorted(self.groups.items()):
            n=c['paired'];labeled=c['labeled']
            result[scope]=dict(counts=dict(c),model_accuracy=c['model_correct']/labeled if labeled else None,
                paired_model_accuracy=c['paired_model_correct']/n if n else None,
                baseline_accuracy=c['baseline_correct']/n if n else None,
                model_minus_baseline=(c['paired_model_correct']-c['baseline_correct'])/n if n else None,
                direction_change_accuracy=c['change_correct']/c['changed'] if c['changed'] else None,
                moving_mean_angle_error_degrees=c['moving_angle_sum']/c['moving'] if c['moving'] else None)
        return result


def forecast_margin_grid(records,margins=(0.,.05,.1,.2,.3,.4,.5,.6,.8,1.)):
    """Diagnostic Pareto table, not a tuned/deployed controller or test selector."""
    result=[]
    for margin in margins:
        counts=Counter()
        for r in records:
            previous=r['previous_direction'];truth=r['truth_direction'];p=r['probabilities']
            if previous is None or truth is None:continue
            pred=r['predicted_direction'];use=pred!=previous and p[pred]-p[previous]>margin
            chosen=pred if use else previous;counts['paired']+=1;counts['correct']+=int(chosen==truth)
            counts['model_deviations_used']+=int(use)
            if previous!=truth:counts['changed']+=1;counts['change_correct']+=int(chosen==truth)
        result.append(dict(margin=margin,counts=dict(counts),
            paired_accuracy=counts['correct']/counts['paired'] if counts['paired'] else None,
            direction_change_accuracy=counts['change_correct']/counts['changed'] if counts['changed'] else None))
    return dict(status='diagnostic_grid_only_no_candidate_selected',training_or_test_selection_performed=False,
        controls_device=False,rows=result)
