"""Offline eligibility check on pre-recorded input evidence."""
def control_input_candidate(entity,slot,native):
    if not entity or not slot:return False
    if entity.get('relation_to_self')!='self':return False
    if not (native.get('success') is True and native.get('value') is False and
            native.get('predicate')=='CanUseSkill' and native.get('core_slot')==slot.get('core_slot')):return False
    pairs=(('game_object_id','game_object_id'),('managed_core_sequence','core_sequence'),
           ('camp','camp'),('presentation_config_id','config_id'))
    if any(entity.get(a) is None or entity.get(a)!=native.get(b) for a,b in pairs):return False
    if slot.get('is_cd_ready') is not True or slot.get('is_unloaded') is not False or (slot.get('level') or 0)<=0:
        return False
    control=entity.get('core_control_buffs') or {};controller=entity.get('native_controller') or {}
    return (control.get('has_hard_control_buff') is True or controller.get('is_repressed') is True or
            controller.get('out_of_control_type') in ('taunt','chaos','terror'))
