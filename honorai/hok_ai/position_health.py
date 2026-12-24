"""Assess raw hero coverage before coordinate-filtered decision views hide gaps.

This checks completeness, not absolute accuracy, decryption, or screen agreement.
No game process is read and no last-known coordinate is substituted.
"""
import math
from .bot_observation import identity, position


def assess_positions(frame, settings=None):
    enabled=(settings or {}).get('enabled') is True
    result={'schema':'hero-position-health-v1','enabled':enabled,'status':'disabled',
            'blocked':False,'source_sequence':frame.get('sequence'),
            'game_time_s':frame.get('match_clock_seconds'),'camps':{},'issues':[],
            'absolute_accuracy_verified':False,'screen_ground_truth_verified':False}
    if not enabled:return result
    clock=frame.get('match_clock')
    if not clock:
        result['status']='waiting_for_match_clock';result['blocked']=True;return result
    if clock.get('paused'):
        result['status']='paused';result['blocked']=True;return result
    groups={1:{},2:{}}
    for actor in frame.get('entities',()):
        if actor.get('kind')!='heroes' or actor.get('camp') not in groups:continue
        key=identity(actor)
        if any(v is None for v in key):
            result['issues'].append({'reason':'hero_identity_incomplete','camp':actor['camp']});continue
        group=groups[actor['camp']]
        # Repeated identical records are harmless; conflicting records are not.
        if key in group:
            old=group[key]
            if any(old.get(k)!=actor.get(k) for k in ('position_raw','placement_hint','position_read_status','hp','client_control')):
                result['issues'].append({'reason':'conflicting_hero_records','identity':list(key)})
        else:group[key]=actor
    for camp,group in groups.items():
        row={'observed':len(group),'expected':5,'readable':0,'confirmed_dead_without_position':0,'unavailable':[]}
        if len(group)!=5:result['issues'].append({'reason':'hero_roster_incomplete_or_ambiguous','camp':camp,'observed':len(group),'expected':5})
        for key,actor in group.items():
            p=actor.get('position_raw');numeric=(isinstance(p,(list,tuple)) and len(p)==3 and all(type(v) in (int,float) and math.isfinite(v) for v in p))
            if actor.get('position_read_status') is None and numeric and position(actor) is not None:
                row['readable']+=1;continue
            # Dead heroes can legitimately lack a position; unknown is not dead.
            if (actor.get('client_control') or {}).get('is_dead') is True and actor.get('hp')==0:
                row['confirmed_dead_without_position']+=1;continue
            item={'identity':list(key),'hero_id':actor.get('presentation_config_id'),
                  'reason':actor.get('position_read_status') or 'position_missing_or_invalid'}
            row['unavailable'].append(item)
        if row['unavailable']:result['issues'].append({'reason':'living_or_unknown_hero_position_unavailable','camp':camp,'count':len(row['unavailable'])})
        result['camps'][str(camp)]=row
    result['blocked']=bool(result['issues']);result['status']='blocked_incomplete_positions' if result['blocked'] else 'complete_not_accuracy_verified'
    return result
