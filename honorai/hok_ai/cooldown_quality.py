"""Keep disputed source values intact while marking them unusable for inference."""
import math

SCHEMA='native-cooldown-source-quality-v1'
NATIVE_SCHEMA='native-cooldown-source-quality-v2'

def finite(value):return type(value) in (int,float) and math.isfinite(value)

def has_conflict(actor):
    return any(q.get('status') in ('independent_source_conflict','independent_native_sample_conflict',
                                  'native_skill_identity_mismatch')
               for q in (actor.get('cooldown_source_quality') or {}).values())

def usable(actor,slot):
    quality=actor.get('cooldown_source_quality') or {}
    return (quality.get(str(slot)) or {}).get('usable_for_decision_and_learning',True) is not False

def feature_value(actor,skill):
    if not skill or not usable(actor,skill.get('core_slot')):return None
    q=(actor.get('cooldown_source_quality') or {}).get(str(skill.get('core_slot'))) or {}
    return q.get('effective_cooldown_ms',skill.get('cooldown_ms'))

def observed_skill(actor,skill):
    """Derived decision/learning view; the original client row stays unchanged."""
    if not skill or not usable(actor,skill.get('core_slot')):return None
    q=(actor.get('cooldown_source_quality') or {}).get(str(skill.get('core_slot'))) or {}
    if 'effective_cooldown_ms' not in q:return skill
    value=q['effective_cooldown_ms']
    return {**skill,'cooldown_ms':value,'is_cd_ready':value==0,
            'cooldown_observation_source':q['selected_source'],
            'client_presentation_cooldown_ms':skill.get('cooldown_ms'),
            'client_presentation_is_cd_ready':skill.get('is_cd_ready')}

def native_quality(actor,*,frame_speed=1):
    """Compare two native samples, never equate a presentation cache to a clock.

    Both native reads use the documented fixed-point field. Agreement validates
    the sampling/transport interval, not independent game truth or castability.
    """
    quality={};native=actor.get('native_mechanics') or {}
    observation=(native.get('mechanics') or {}).get('native_skill_cooldowns') or {}
    expected=(actor.get('game_object_id'),actor.get('managed_core_sequence'),actor.get('presentation_config_id'),actor.get('camp'))
    actual=tuple(native.get(k) for k in ('game_object_id','core_sequence','config_id','camp'))
    available=(native.get('status')=='read' and actual==expected and observation.get('status')=='read')
    seconds={};originals={}
    for s in observation.get('slots') or []:seconds.setdefault(s.get('core_slot'),[]).append(s)
    for s in (actor.get('cooldowns') or [])+(actor.get('auxiliary_skills') or []):
        originals.setdefault(s.get('core_slot'),[]).append(s)
    for client in actor.get('client_skills') or []:
        if client is None:continue
        slot=client.get('core_slot');a=originals.get(slot,[]);b=seconds.get(slot,[])
        q={'status':'native_cooldown_unavailable','usable_for_decision_and_learning':False,
           'selected_source':None,'authoritative_source_resolved':False,'game_castability_verified':False,
           'client_presentation_cooldown_ms':client.get('cooldown_ms')}
        quality[str(slot)]=q
        if not available or len(a)!=1 or len(b)!=1 or b[0].get('status')!='read':continue
        a,b=a[0],b[0]
        if not a.get('config_id') or a['config_id']!=b.get('config_id') or b['config_id']!=client.get('config_id'):
            q['status']='native_skill_identity_mismatch';continue
        raw=a.get('raw_fixed');value=b.get('remaining_ms')
        if not finite(raw) or raw<0 or not finite(value) or value<0:continue
        first=raw/8192;skew=abs((b.get('observed_guest_ns') or 0)-(actor.get('observed_guest_ns') or 0))/1e6
        speed=frame_speed if finite(frame_speed) and 0<frame_speed<=128 else 1
        q.update(original_ms=first,second_native_ms=value,sample_skew_ms=skew,
            observed_frame_speed=speed,tolerance_ms=max(150,skew*speed+100))
        if skew>750:q['status']='native_sample_interval_exceeded';continue
        if abs(first-value)>q['tolerance_ms']:
            q['status']='independent_native_sample_conflict';continue
        presentation=client.get('cooldown_ms')
        q.update(status='native_samples_consistent',usable_for_decision_and_learning=True,
            effective_cooldown_ms=value,selected_source='HKM5_independently_timed_native_fixed',
            presentation_value_differs=finite(presentation) and abs(presentation-value)>q['tolerance_ms'],
            same_underlying_native_field=True)
    return quality

def annotate(frame):
    """Call before constructing cached feature views; never replace raw fields."""
    if getattr(frame,'_rich_vectors',None):raise ValueError('Annotate cooldown quality before computing features')
    if (frame.get('native_mechanics_observation') or {}).get('protocol')=='HKM5':
        for actor in frame.get('entities',[]):
            actor['cooldown_source_quality']=native_quality(actor,frame_speed=(frame.get('match_clock') or {}).get('frame_speed',1)) if actor.get('kind')=='heroes' else {}
        frame['cooldown_source_quality_schema']=NATIVE_SCHEMA
        return frame
    for actor in frame.get('entities',[]):
        quality={};clients={}
        for skill in actor.get('client_skills') or []:
            if skill is not None:clients.setdefault(skill.get('core_slot'),[]).append(skill)
        skew=abs((actor.get('managed_observed_guest_ns') or 0)-(actor.get('observed_guest_ns') or 0))/1e6
        for original in actor.get('cooldowns') or []:
            slot=original.get('core_slot');rows=clients.get(slot,[])
            old=original.get('remaining_ms')
            if not original.get('confirmed') or len(rows)!=1 or not finite(old) or old<0:continue
            new=rows[0].get('cooldown_ms');tolerance=max(150,skew+100)
            if finite(new) and new>=0 and abs(old-new)>tolerance:
                quality[str(slot)]={'status':'independent_source_conflict','original_ms':old,'client_ms':new,
                    'tolerance_ms':tolerance,'usable_for_decision_and_learning':False,
                    'authoritative_source_resolved':False,'game_castability_verified':False}
        actor['cooldown_source_quality']=quality
    frame['cooldown_source_quality_schema']=SCHEMA
    return frame
