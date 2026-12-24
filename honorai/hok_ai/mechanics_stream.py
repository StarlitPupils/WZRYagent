"""Strict HKM1/HKM2 native control/immune-context records (64 bytes each)."""
import struct
from functools import lru_cache

IMMUNITY_TYPES={
    1:('CustomUseRule','自定义免疫规则',168),2:('Negative','负面效果免疫上下文',64),
    3:('Control','控制免疫上下文',24),4:('HardControl','硬控免疫上下文',24),
    5:('EffectSubType','效果子类型免疫上下文',32),6:('Immobilize','禁锢免疫上下文',24),
    7:('DeMoveSpeed','减速免疫上下文',24),8:('Silent','沉默免疫上下文',24),
    9:('SkillFuncType','技能功能类型免疫上下文',32),12:('SingleSkillAllBuff','单技能全部效果免疫上下文',128),
    13:('DeadHurtDamage','致命伤害免疫上下文',64),14:('DeadHurtDamageAndLockHp','致命伤害免疫与锁血上下文',56),
    15:('SkillSeqSubsequentDamage','同技能序列后续伤害免疫上下文',64)}


ABILITY_NAMES={
    1:('forbidMove','禁止常规移动'),5:('forbidMoveRotate','禁止移动旋转'),
    9:('forbidEnergyRecover','禁止能量恢复'),12:('forbidCollisionDetection','禁止碰撞检测'),
    14:('abortMove','中断移动'),18:('forbidMoveButCanRotate','禁止移动但允许旋转'),
    21:('beRepressed','被压制'),25:('delayChangeAnim','延迟切换动画'),
    27:('abortSkillMove','中断技能移动'),32:('forbidBTMoveOnly','仅禁止行为树移动'),
    34:('abortSkillMoveForSelf','仅中断自身技能移动'),39:('forbidContinueCommonAttack','禁止连续普攻'),
    58:('forbidCacheSkillAbort','禁止缓存技能中断'),60:('forbidHpRecover','禁止生命恢复'),
    65:('forbidClickPathFindingMove','禁止点击寻路移动')}


FORCE_ABILITY_NAMES={1:('forceSelect','选择目标强制规则'),2:('forceNegative','负面效果强制规则'),
                     3:('forceControl','控制强制规则'),4:('forceCollisionDetection','碰撞检测强制规则')}


def native_forbid_predicate(forbid_count,force_forbid_count,ignored,override_gate=None):
    """Partial evaluation of native +0x274 predicates; None is unevaluated.

    Both native predicates first suppress an ordinary prohibition when the
    upstream helper is true and the force count is exactly zero. The force
    count alone never creates an ordinary prohibition. This evaluates only
    this predicate, not whether a skill may be cast.
    """
    if forbid_count<=0 or ignored is True or override_gate is True and force_forbid_count==0:return False
    if ignored is None:return None
    if force_forbid_count!=0 or override_gate is False:return True
    if override_gate is True:return False
    return None


def _slot_cast_evidence(forbid_count,force_forbid_count,ignore_forbid_flag,
                        secondary_forbid_count,unresolved_counter_334_raw,
                        *,native_ignore_forbid_effective=None):
    """Expose the finite native predicates without assuming the override gate."""
    blockers=[];unknown=[]
    ignored=ignore_forbid_flag if native_ignore_forbid_effective is None else native_ignore_forbid_effective
    predicate=native_forbid_predicate(forbid_count,force_forbid_count,ignored)
    if predicate is True:blockers.append('native_forbid_predicate_true')
    elif predicate is None:
        unknown.append('native_forbid_ignore_effect_unknown' if ignored is None else
                       'native_forbid_override_gate_not_evaluated')
    if secondary_forbid_count!=0:
        # ForbidSkillSlotPassive feeds this bank. Its exact-zero getter is
        # proven, but this is not proof of an active-cast rejection.
        unknown.append('native_passive_forbid_cast_effect_not_evaluated')
    if unresolved_counter_334_raw!=0:
        unknown.append('native_ui_disable_cast_effect_not_evaluated')
    known=None if blockers else (None if unknown else False)
    if blockers:known=True
    return {'known_blocking':known,'known_blockers':blockers,'unknown_conditions':unknown,
            'ordinary_forbid_positive':forbid_count>0,
            'force_forbid_positive':force_forbid_count>0,
            'ordinary_forbid_ignored':ignore_forbid_flag,
            'native_ignore_forbid_effective':ignored,
            'native_forbid_predicate':predicate,
            'native_forbid_predicate_without_ignore_mask':native_forbid_predicate(
                forbid_count,force_forbid_count,False),
            'native_forbid_override_gate':None,
            'native_forbid_override_gate_evaluated':False,
            'force_count_alone_is_blocker':False,
            'ui_disabled_by_duration':unresolved_counter_334_raw>0,
            'secondary_forbid_getter_not_forbidden':secondary_forbid_count==0,
            'passive_not_forbidden_by_counter':secondary_forbid_count==0,
            'secondary_forbid_getter_checks_ignore_mask':False,
            'scope':'native_SkillComponent_forbid_banks_only',
            'castable':None,'all_cast_priority_conditions_evaluated':False}


@lru_cache(maxsize=512)
def _readonly_slot_cast_evidence(forbid,force,ignored,secondary,ui_disabled,native_ignored):
    # Cache only this pure derivation, keyed by every input counter and flag.
    # No actor identity, timestamp, live counter bank or mutable slot is shared.
    try:
        from .frozen_json import freeze
    except ImportError:
        from frozen_json import freeze
    return freeze(_slot_cast_evidence(forbid,force,ignored,secondary,ui_disabled,
        native_ignore_forbid_effective=native_ignored))


def decode_records(raw,start,end,counter_count=21,include_force=False,include_skills=False,include_cooldowns=False,*,readonly_evidence=False):
    if counter_count not in (21,66):raise ValueError('Unsupported mechanics counter prefix')
    if include_force and counter_count!=66:raise ValueError('Force counters require the extended mechanics prefix')
    if include_skills and not include_force:raise ValueError('Skill counters require force-counter framing')
    if include_cooldowns and not include_skills:raise ValueError('Native cooldowns require skill-counter framing')
    if len(raw)%64:raise ValueError('Invalid mechanics record width')
    offset=0;counts=[];lists=[]
    def record():
        nonlocal offset
        if offset+64>len(raw):raise ValueError('Missing mechanics record')
        r=raw[offset:offset+64];offset+=64;return r
    def stamp(value):
        if not start<=value<=end:raise ValueError('Invalid mechanics observation time')
    for first in range(0,counter_count,12):
        length=min(12,counter_count-first)
        r=record();kind,index,n,when=struct.unpack_from('<IHHQ',r)
        if kind!=1 or index!=first or n!=length or any(r[16+4*n:]):
            raise ValueError('Invalid native ability counter prefix')
        stamp(when);counts.extend(struct.unpack_from('<'+'i'*n,r,16))
    force_counts=None
    if include_force:
        r=record();kind,index,n,when=struct.unpack_from('<IHHQ',r)
        if kind!=4 or index!=1 or n!=4 or any(r[32:]):raise ValueError('Invalid native force ability counters')
        stamp(when);force_counts=list(struct.unpack_from('<4i',r,16))
    skills=None
    if include_skills:
        r=record();kind,status,n,when=struct.unpack_from('<IHHQ',r)
        component,sequence=struct.unpack_from('<QI',r,16);ignore_mask=r[28]
        if (kind!=9 or (status,n) not in ((0,1),(1,0)) or any(r[29:]) or
                status==0 and not component or status==1 and any(r[16:])):
            raise ValueError('Invalid native skill restriction identity')
        stamp(when)
        skills={'status':'unavailable' if status else 'read','component_id':component if not status else None,
            'component_sequence':sequence if not status else None,'observed_guest_ns':when,
            'ignore_forbid_mask_raw':ignore_mask if not status else None,
            'counter_banks':None,'slots':None,'all_skill_cast_conditions_evaluated':False}
        if not status:
            banks=[]
            for bank in range(4):
                values=[]
                for first,length in ((0,12),(12,4)):
                    r=record();kind,index,n,observed=struct.unpack_from('<IHHQ',r)
                    if kind!=5+bank or index!=first or n!=length or observed!=when or any(r[16+4*n:]):
                        raise ValueError('Invalid native skill restriction bank')
                    values.extend(struct.unpack_from('<'+'i'*n,r,16))
                banks.append(dict(native_offset=0x274+bank*64,
                    name=('forbid_count','force_forbid_count','passive_forbid_count','ui_disable_count')[bank],
                    name_source=('native_forbid_counter_consumer','native_force_counter_consumer',
                                 'native_ForbidSkillSlotPassive','native_AddUIDisableFlagDuration')[bank],
                    consumer_rva=('0x3e47c08','0x3e47c08','0x36aa600','0x332073c')[bank],
                    semantics_verified=True,raw_counts=values))
            banks[2].update(getter_true_condition='selected_slot_count==0',
                checks_ignore_mask=False,
                compatibility_name='secondary_forbid_count',
                source_native_class='AGE::ForbidSkillSlotPassive',
                source_enter_rva='0x34f9090',source_leave_rva='0x34f9318',
                complete_cast_effect_evaluated=False,
                getter_meaning='true iff the selected +0x2f4 count is zero; no +0x408 read')
            banks[3].update(consumer_rva='0x332073c',
                consumer_kind='actor_skill_selection_state_bit',
                consumer_meaning='positive selected +0x334 count sets bit 0 of an aggregated selection/button state mask',
                source_native_class='AGE::AddUIDisableFlagDuration',
                source_enter_rva='0x35b435c',source_leave_rva='0x35b45b8',
                complete_cast_effect_evaluated=False,
                consumer_is_complete_cast_predicate=False)
            skills['counter_banks']=banks
            skills['slots']=[]
            for i in range(16):
                forbid=banks[0]['raw_counts'][i];force=banks[1]['raw_counts'][i]
                secondary=banks[2]['raw_counts'][i];unresolved_334=banks[3]['raw_counts'][i]
                ignored=bool(ignore_mask&(1<<i)) if i<8 else None
                # The native predicate uses ldrsb, then lsr wN,wN,wSlot.
                # Preserve the old low-eight-bit observation separately.
                signed_mask=ignore_mask if ignore_mask<128 else ignore_mask-256
                native_ignored=bool(((signed_mask&0xffffffff)>>i)&1)
                skills['slots'].append(dict(core_slot=i,forbid_count=forbid,force_forbid_count=force,
                    has_forbid_source=forbid>0,has_force_forbid_source=force>0,
                    secondary_forbid_count=secondary,unresolved_counter_2f4_raw=secondary,
                    passive_forbid_count=secondary,passive_not_forbidden_by_counter=secondary==0,
                    has_secondary_forbid_source=secondary>0,
                    has_secondary_forbid_state=secondary!=0,
                    unresolved_counter_334_raw=unresolved_334,
                    ui_disable_count=unresolved_334,ui_disabled_by_duration=unresolved_334>0,
                    selection_state_counter_334_positive=unresolved_334>0,
                    native_ignore_forbid_effective=native_ignored,
                    native_ignore_mask_load='signed_int8_then_logical_shift_32',
                    ignore_forbid_flag=ignored,client_slot_observation=None,castable=None,
                    cast_evidence=(dict(_readonly_slot_cast_evidence(forbid,force,ignored,secondary,unresolved_334,native_ignored))
                        if readonly_evidence else _slot_cast_evidence(forbid,force,ignored,secondary,unresolved_334,
                            native_ignore_forbid_effective=native_ignored))))
            skills['cast_evidence_scope']='native_forbid_banks_plus_optional_client_ready_flags'
            skills['cast_evidence_complete']=False
            skills['client_observation_atomic']=False
    cooldowns=None
    if include_cooldowns:
        r=record();kind,status,n,when=struct.unpack_from('<IHHQ',r)
        if kind!=10 or (status,n) not in ((0,8),(1,0),(2,0)) or any(r[16:]):
            raise ValueError('Invalid native cooldown header')
        stamp(when)
        cooldowns={'status':('read','unavailable','not_applicable')[status],
            'source':'independently_sampled_native_skill_cooldown_fixed','observed_guest_ns':when,
            'client_presentation_cache':False,'slots':[],'complete_castability_verified':False}
        for core_slot in (1,2,3,4,6,0,5,7) if not status else ():
            r=record();kind,slot,slot_status,observed,skill,cd,config,value,seconds=struct.unpack_from('<IHHQQQIii',r)
            if (kind!=11 or slot!=core_slot or slot_status not in (0,1) or any(r[44:]) or
                    not slot_status and (not skill or not cd or not 0<config<=9999999 or value<0 or
                                         value//8192000!=seconds or seconds>3600) or
                    slot_status and any(r[16:])):
                raise ValueError('Invalid native cooldown slot')
            stamp(observed)
            cooldowns['slots'].append({'core_slot':slot,'status':'unavailable' if slot_status else 'read',
                'observed_guest_ns':observed,'skill_id':skill if not slot_status else None,
                'cooldown_object_id':cd if not slot_status else None,'config_id':config if not slot_status else None,
                'raw_fixed':value if not slot_status else None,'remaining_ms':value/8192 if not slot_status else None,
                'seconds':seconds if not slot_status else None,'castable':None})
    for category in range(16):
        r=record();kind,index,size,n,capacity,when,flags,present=struct.unpack_from('<IHHIIQII',r)
        definition=IMMUNITY_TYPES.get(category);expected_size=definition[2] if definition else 0
        if (kind!=2 or index!=category or size!=expected_size or n>128 or n>capacity or capacity>4096 or
            flags!=(3 if definition else 1) or present!=int(n!=0) or not definition and n or any(r[32:])):
            raise ValueError('Invalid native immunity list')
        stamp(when);contexts=[]
        for _ in range(n):
            payload=bytearray();identity=None
            for position in range(16,size,32):
                r=record();kind,index,position_read,serial,size_read,length,token,observed=struct.unpack_from('<IHHIHHQQ',r)
                if (kind!=3 or index!=category or position_read!=position or size_read!=size or
                    length!=min(32,size-position) or not token or any(r[32+length:])):
                    raise ValueError('Invalid native immunity context fragment')
                stamp(observed)
                if identity is not None and identity!=(token,serial,observed):
                    raise ValueError('Mixed native immunity context fragments')
                identity=(token,serial,observed);payload.extend(r[32:32+length])
            contexts.append({'id':identity[0],'native_sequence':identity[1],'observed_guest_ns':identity[2],
                'native_bytes':size,'source_key_opaque_hex':payload[:8].hex(),'payload_hex':payload.hex(),
                'payload_semantics_complete':False})
        lists.append({'category_index':category,'native_class_name':'SGCore::ImmuneContext_'+definition[0] if definition else None,
            'name':definition[1] if definition else None,'native_list_count':n,'has_registered_context':bool(present),
            'contexts':contexts,'observed_guest_ns':when,'effective_immunity_for_incoming_effect':None})
    if offset!=len(raw):raise ValueError('Unreferenced mechanics records')
    flags=[dict(index=i,raw_count=v,active=v>0,native_name=ABILITY_NAMES[i][0] if i in ABILITY_NAMES else None,
        name=ABILITY_NAMES[i][1] if i in ABILITY_NAMES else None,
        name_source='native_template_and_counter_consumer' if i in ABILITY_NAMES else None,
        all_gameplay_conditions_evaluated=False) for i,v in enumerate(counts)]
    return {'ability_flag_counts_0_to_20':counts[:21],'ability_flags_positive_0_to_20':[v>0 for v in counts[:21]],
        'ability_flag_counts':counts,'ability_flags':flags,'ability_counter_prefix_count':counter_count,
        'force_ability_counts_1_to_4':force_counts,
        'skill_restrictions':skills,
        **({'native_skill_cooldowns':cooldowns} if include_cooldowns else {}),
        'force_abilities':[dict(index=i,raw_count=v,has_positive_count=v>0,
            native_source_field=FORCE_ABILITY_NAMES[i][0],name=FORCE_ABILITY_NAMES[i][1],
            name_source='native_force_duration_template_and_counter_consumer',
            all_override_conditions_evaluated=False) for i,v in enumerate(force_counts,1)] if force_counts is not None else None,
        'all_ability_indices_complete':False,
        'ability_flag_names_complete':False,'ability_flag_source':'native_HasAbilityFlagNode_count_gt_zero',
        'immunity_context_lists':lists,'all_16_immunity_context_lists_complete':True,
        'all_immunity_conditions_evaluated':False,'all_mechanical_control_states_complete':False}
