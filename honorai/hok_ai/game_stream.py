"""HKS2/HKS3/HKS4/HKS5 typed snapshots with attributed game semantics.

This is an experimental plaintext subset of the original game reads, not a
claim that all encrypted backends or all original observations are implemented.
Only Python's standard library is required; this file also runs standalone.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
import socket
import struct
import time
import zlib

HEADER_SIZE, GLOBAL_SIZE, GROUP_SIZE, ROW_SIZE, MAX_ROWS, GROUP_COUNT = 96, 96, 32, 160, 512, 6
ROW_SIZE_V3 = 224
ROW_SIZE_V4, MAX_DETAILS, BUFF_BYTES = 512, 2*1024*1024, 48
ROW_SIZE_V5, GLOBAL_SIZE_V5 = 1536,160
MAX_FRAME = HEADER_SIZE + GLOBAL_SIZE_V5 + GROUP_COUNT*GROUP_SIZE + MAX_ROWS*ROW_SIZE_V5 + MAX_DETAILS
KNOWN_VALID = 15 | (31 << 8) | (15 << 16)
GROUP_NAMES = {1: 'heroes', 2: 'resources', 3: 'minions', 4: 'other_actor_candidates',
               5: 'match_camera_map', 6: 'encrypted_backends'}
GROUP_STATUSES = {0: 'read', 1: 'read_failed', 2: 'changed_during_read',
                  3: 'not_implemented', 4: 'bounds_rejected', 5: 'empty', 6: 'partial_global_read'}


def _u16(data, offset):
    return struct.unpack_from('<H', data, offset)[0]


def _u32(data, offset):
    return struct.unpack_from('<I', data, offset)[0]


def _u64(data, offset):
    return struct.unpack_from('<Q', data, offset)[0]


CLIENT_SLOT_OBSERVATION_KEYS=(
    'config_id','canonical_skill','label','level','cooldown_ms','cooldown_max_ms',
    'disabled_flags_raw','is_cd_ready','is_unloaded','usable_at_zero_level',
    'is_enabled','can_operate','in_limited_operate_status','energy_cost_raw')


def attach_client_slot_observation(slot, source, observed_guest_ns=None):
    """Merge a client skill observation without asserting complete castability.

    Client cooldown/unload/level evidence can conservatively prove a blocker.
    Raw disable bits and resource cost stay explicit unknowns.  The native and
    client samples are distinct observations, so no atomic-snapshot claim is
    made.
    """
    if source is None:
        return slot
    observation={key:source.get(key) for key in CLIENT_SLOT_OBSERVATION_KEYS}
    observation['observed_guest_ns']=observed_guest_ns
    slot['client_slot_observation']=observation
    evidence=slot.get('cast_evidence')
    if not isinstance(evidence,dict):
        return slot
    blockers=[];unknown=[]
    if source.get('is_unloaded') is True:
        blockers.append('client_skill_unloaded')
    if source.get('is_cd_ready') is False:
        blockers.append('client_cooldown_not_ready')
    level=source.get('level')
    if level is not None and level<=0 and not source.get('usable_at_zero_level'):
        blockers.append('client_zero_level_without_zero_level_use')
    if source.get('disabled_flags_raw') not in (None,0):
        unknown.append('client_disabled_flags_raw_nonzero')
    if source.get('energy_cost_raw') not in (None,0):
        unknown.append('client_resource_cost_not_compared')
    observation['known_blockers']=blockers
    observation['unknown_conditions']=unknown
    evidence['client']=observation
    evidence['client_known_blockers']=blockers
    evidence['client_unknown_conditions']=unknown
    if unknown:
        evidence['unknown_conditions']=sorted(set(evidence.get('unknown_conditions') or []).union(unknown))
    if blockers:
        evidence['known_blocking']=True
        evidence['known_blockers']=sorted(set(evidence.get('known_blockers') or []).union(blockers))
    elif unknown and evidence.get('known_blocking') is False:
        evidence['known_blocking']=None
    evidence['observed_scope']='native_forbid_banks_and_client_ready_flags'
    evidence['client_observation_atomic']=False
    return slot


def attach_engine_skill_observations(entity,observations):
    """Attach independent native CanUseSkill observations by full identity.

    A native eligibility result has no target, direction or input command.
    Keep it separate from the historical full-command ``castable`` field.
    """
    observations=list(observations)
    by_slot={};duplicates=set()
    for row in observations:
        slot=row.get('core_slot')
        if not isinstance(slot,int) or isinstance(slot,bool) or not 0<=slot<16:continue
        if slot in by_slot:duplicates.add(slot)
        by_slot[slot]=row
    accepted={}
    for slot,row in by_slot.items():
        pairs=(('game_object_id','game_object_id'),('managed_core_sequence','core_sequence'),
               ('camp','camp'),('presentation_config_id','config_id'))
        identity=all(entity.get(a) is not None and entity[a]==row.get(b) for a,b in pairs)
        if (slot not in duplicates and identity and row.get('predicate')=='CanUseSkill' and
                row.get('success') is True and type(row.get('value')) is bool):accepted[slot]=row
    entity['native_skill_observations']=list(observations)
    collections=[entity.get('client_skills') or [],entity.get('cooldowns') or [],entity.get('auxiliary_skills') or []]
    native=entity.get('native_mechanics');state=native.get('mechanics') if native else None
    skills=state.get('skill_restrictions') if state else None
    if skills:collections.append(skills.get('slots') or [])
    for slots in collections:
        for slot in slots:
            if slot is None:continue
            row=accepted.get(slot.get('core_slot'))
            slot['engine_can_use_skill']=row['value'] if row else None
            slot['engine_skill_observation']=row
            slot['engine_can_use_skill_scope']='ActorControler_CanUseSkill_without_target_or_input'
            evidence=slot.get('cast_evidence')
            if evidence is not None:
                evidence['engine_can_use_skill']=row['value'] if row else None
                evidence['engine_predicate_evaluated']=row is not None
    return entity


def attach_core_buff_timers(entity,native):
    """Prefer a uniquely matched active Core instance over a UI estimate.

    Identity must match in all channels. Pending/removed lists and duplicate
    active instances are not substituted for an active countdown. Each timer
    keeps its original clock and observation time; it is not extrapolated.
    """
    buffs=entity.get('client_buffs')
    if buffs is None:return
    identity_matches=(native is not None and all(entity.get(key) is not None for key in
        ('game_object_id','managed_core_sequence','camp','presentation_config_id')) and
        native.get('game_object_id')==entity.get('game_object_id') and
        native.get('core_sequence')==entity.get('managed_core_sequence') and
        native.get('camp')==entity.get('camp') and
        native.get('config_id')==entity.get('presentation_config_id'))
    active={}
    if identity_matches:
        for effect in native.get('effects') or []:
            if effect.get('source_list')!='holder_list_48':continue
            active.setdefault((effect['config_id'],effect['instance_id']),[]).append(effect)
    for buff in buffs:
        if 'client_config_remaining_ms' not in buff:
            buff['client_config_remaining_ms']=buff.get('remaining_ms')
            buff['client_config_remaining_time_basis']=buff.get('remaining_time_basis')
            buff['client_config_remaining_time_scope']=buff.get('remaining_time_scope')
        # Re-applying to a recycled or missing native actor must not retain
        # the earlier Core result as the current timer.
        buff['remaining_ms']=buff['client_config_remaining_ms']
        if buff['client_config_remaining_time_basis'] is None:buff.pop('remaining_time_basis',None)
        else:buff['remaining_time_basis']=buff['client_config_remaining_time_basis']
        if buff.get('client_config_remaining_time_scope') is None:buff.pop('remaining_time_scope',None)
        else:buff['remaining_time_scope']=buff['client_config_remaining_time_scope']
        buff['core_remaining_ms']=None;buff['core_countdown_ms']=None
        buff['core_countdown_kind']=None;buff['core_timer_observation']=None
        candidates=active.get((buff['config_id'],buff['instance_id']),[])
        status=('identity_unmatched' if not identity_matches else
                'active_instance_missing' if not candidates else
                'ambiguous_active_instance' if len(candidates)!=1 else 'timer_unavailable')
        if len(candidates)==1:
            effect=candidates[0]
            if (effect.get('remaining_ms') is not None and effect.get('actual_action_duration_ms') is not None
                    and effect.get('timer_source')=='BuffSkill_GetRemainingDuration'):
                status='read'
                buff['core_remaining_ms']=effect['remaining_ms']
                finite=0<=effect['actual_action_duration_ms']<0x3fffffff
                buff['core_countdown_kind']='finite' if finite else 'sentinel_or_long_duration'
                buff['core_timer_observation']={key:effect.get(key) for key in
                    ('start_tick_ms','actual_action_duration_ms','timer_read_tick_ms',
                     'observed_guest_ns','action_sequence','source_list')}
                if finite:
                    buff['core_countdown_ms']=effect['remaining_ms']
                    buff['remaining_ms']=effect['remaining_ms']
                    buff['remaining_time_basis']='matched_active_Core_BuffSkill_GetRemainingDuration'
                    buff['remaining_time_scope']='native_Core_active_instance_countdown'
        buff['core_timer_status']=status
        buff['timer_observation_atomic']=False


def frame_size(header: bytes) -> int:
    if len(header) != HEADER_SIZE or header[:6] not in (b'HKS2\x02\x01',b'HKS3\x03\x01',b'HKS4\x04\x01',b'HKS5\x05\x01'):
        raise ValueError('Unsupported game header or source kind')
    count, groups, row_size = struct.unpack_from('<IHH', header, 56)
    size = _u32(header, 8)
    details = _u32(header,88) if header[4]>=4 else 0
    global_size=GLOBAL_SIZE_V5 if header[4]>=5 else GLOBAL_SIZE
    if (_u16(header, 6) != HEADER_SIZE or count > MAX_ROWS or groups != GROUP_COUNT or details>MAX_DETAILS or
            row_size != {2:ROW_SIZE,3:ROW_SIZE_V3,4:ROW_SIZE_V4,5:ROW_SIZE_V5}[header[4]] or _u16(header, 80) != GROUP_SIZE or
            _u16(header, 82) != global_size or
            size != HEADER_SIZE+global_size+groups*GROUP_SIZE+count*row_size+details or size > MAX_FRAME):
        raise ValueError('Invalid HKS2 bounds')
    if (header[4]<4 and header[88:92] != b'\0'*4) or _u32(header, 12) != 3:
        raise ValueError('Unsupported HKS2 flags or reserved header fields')
    return size


def decode_frame(data: bytes,*,configuration_cache=None) -> dict:
    if len(data) < HEADER_SIZE or len(data) != frame_size(data[:HEADER_SIZE]):
        raise ValueError('Incomplete HKS2 frame')
    expected = _u32(data, 92)
    actual = zlib.crc32(data[:92])
    actual = zlib.crc32(b'\0'*4, actual)
    actual = zlib.crc32(memoryview(data)[96:], actual) & 0xffffffff
    if expected != actual:
        raise ValueError('HKS2 checksum mismatch')
    start, end = _u64(data, 32), _u64(data, 40)
    if end < start:
        raise ValueError('Reversed collection timestamps')
    total = _u32(data, 56)
    row_size = _u16(data, 62)
    version = data[4]
    global_size=_u16(data,82)
    global_data = data[HEADER_SIZE:HEADER_SIZE+global_size]
    global_fields = _u32(global_data, 0)
    managed_status = _u32(global_data,76) if version>=4 else 3
    if (global_fields & ~3 or _u32(global_data, 4) != 1 or
            (version<4 and (global_data[76:80] != b'\0'*4 or global_data[88:] != b'\0'*8)) or
            (version>=4 and (managed_status>4 or not start<=_u64(global_data,88)<=end)) or
            not start <= _u64(global_data, 80) <= end):
        raise ValueError('Invalid global observation block')
    matrix = struct.unpack_from('<16f', global_data, 8) if global_fields & 1 else None
    if matrix is not None and (not all(math.isfinite(x) and abs(x) <= 1e9 for x in matrix) or not any(matrix)):
        raise ValueError('Invalid matrix')
    groups, expected_first = [], 0
    for index in range(GROUP_COUNT):
        offset = HEADER_SIZE+global_size+index*GROUP_SIZE
        kind, status, count, capacity, first, rows, issues = struct.unpack_from('<HH5I', data, offset)
        if (kind != index+1 or status not in GROUP_STATUSES or first != expected_first or
                first+rows > total or rows > count or data[offset+24:offset+32] != b'\0'*8):
            raise ValueError('Invalid group descriptor')
        if status in (0, 5) and (count > capacity or capacity > 4096):
            raise ValueError('Invalid live vector bounds')
        if status in (1, 3, 4, 5) and rows:
            raise ValueError('Unexpected records in unavailable group')
        groups.append({'kind': GROUP_NAMES[kind], 'status': GROUP_STATUSES[status],
                       'list_count': count, 'list_capacity': capacity, 'first_row': first,
                       'rows': rows, 'issues': issues})
        expected_first += rows
    if expected_first != total:
        raise ValueError('Group/row count mismatch')
    entities = []
    details_start = HEADER_SIZE+global_size+GROUP_COUNT*GROUP_SIZE+total*row_size
    details_used = 0
    for group_index, group in enumerate(groups):
        for row_index in range(group['first_row'], group['first_row']+group['rows']):
            offset = HEADER_SIZE+global_size+GROUP_COUNT*GROUP_SIZE+row_index*row_size
            row = data[offset:offset+row_size]
            kind, slot = struct.unpack_from('<HH', row, 8)
            config_id, camp, valid, issues, placement = struct.unpack_from('<IiIII', row, 12)
            known_valid = KNOWN_VALID | ((1<<20) if version>=3 else 0)
            reserved_ok = row[144:] == b'\0'*16 if version==2 else row[148:152]+row[156:160]+row[220:224] == b'\0'*12
            if (kind != group_index+1 or kind > 4 or slot >= 256 or valid & ~known_valid or
                    placement not in (0, 1, 2) or not reserved_ok):
                raise ValueError('Unsupported entity layout')
            actor_type = struct.unpack_from('<i',row,144)[0] if version>=3 and valid&(1<<20) else None
            if actor_type is not None and not 0 <= actor_type <= 11:
                raise ValueError('Invalid native actor type')
            skill_mask = _u32(row,152) if version>=3 else 0
            config_ids = struct.unpack_from('<8I',row,160) if version>=3 else (0,)*8
            auxiliary_mask = _u32(row,204) if version>=3 else 0
            auxiliary_seconds = struct.unpack_from('<3i',row,192) if version>=3 else (-1,)*3
            auxiliary_raw = struct.unpack_from('<3i',row,208) if version>=3 else (-1,)*3
            if auxiliary_mask&~7 or (auxiliary_mask and kind!=1):
                raise ValueError('Invalid auxiliary cooldown mask')
            auxiliary=[]
            for index,name in enumerate(('basic_attack','slot_5','slot_7')):
                confirmed=bool(auxiliary_mask&(1<<index))
                if confirmed and (not 0<=auxiliary_seconds[index]<=3600 or auxiliary_raw[index]<0 or
                                  auxiliary_raw[index]//8192000!=auxiliary_seconds[index]):
                    raise ValueError('Invalid auxiliary cooldown')
                auxiliary.append({'role':name,'core_slot':(0,5,7)[index],
                    'config_id':config_ids[index+5] if skill_mask&(1<<(index+5)) else None,
                    'seconds':auxiliary_seconds[index] if confirmed else None,
                    'remaining_ms':auxiliary_raw[index]/8192 if confirmed else None,
                    'raw_fixed':auxiliary_raw[index] if auxiliary_raw[index]>=0 else None,'confirmed':confirmed,'castable':None})
            if skill_mask & ~255 or (skill_mask and kind!=1):
                raise ValueError('Invalid skill configuration mask')
            if any(skill_mask&(1<<index) and not 1 <= value <= 9999999 for index,value in enumerate(config_ids)):
                raise ValueError('Invalid skill configuration ID')
            if valid & 1 and not 1 <= config_id <= (649 if kind == 1 else 9999999):
                raise ValueError('Invalid configuration ID')
            if valid & 2 and camp not in (0, 1, 2):
                raise ValueError('Invalid camp')
            hp, maximum = struct.unpack_from('<II', row, 52)
            if valid & 8 and (not maximum or hp > maximum):
                raise ValueError('Invalid health')
            pos_backend, hp_backend = struct.unpack_from('<HH', row, 60)
            if valid & 4 and pos_backend != (1 if kind == 1 else 2):
                raise ValueError('Unsupported position backend')
            if valid & 8 and hp_backend != 1:
                raise ValueError('Unsupported health backend')
            cd = struct.unpack_from('<5i', row, 64)
            raw_cd = struct.unpack_from('<5i', row, 84)
            cooldowns = []
            for index in range(5):
                confirmed = bool(valid & (1 << (8+index)))
                if confirmed and (kind != 1 or not 0 <= cd[index] <= 3600 or
                                  raw_cd[index] < 0 or raw_cd[index]//8192000 != cd[index]):
                    raise ValueError('Invalid cooldown observation')
                cooldowns.append({'slot': index, 'seconds': cd[index] if confirmed else None,
                                  'raw_fixed': raw_cd[index] if raw_cd[index] >= 0 else None,
                                  'confirmed': confirmed, 'canonical_skill': None,
                                  'config_id': config_ids[index] if skill_mask&(1<<index) else None})
            observed = _u64(row, 128)
            if not start <= observed <= end:
                raise ValueError('Entity timestamp outside snapshot interval')
            managed = {'managed_validity':0,'game_object_id':None,'presentation_config_id':None,
                       'managed_core_sequence':None,'runtime_name':None,'runtime_asset_path':None,
                       'actor_subtype_raw':None,'extra_subtype_raw':None,'secondary_subtype_raw':None,
                       'client_visibility':None,'managed_observed_guest_ns':None,'managed_identity_hint':None,'client_buffs':None,
                       'client_buff_total':None,'client_buffs_complete':None}
            active=False
            if version>=4:
                mask,object_id,presentation = struct.unpack_from('<3I',row,224)
                visibility = _u32(row,248)
                buff_count,buff_total = struct.unpack_from('<2H',row,252)
                buff_at,buff_bytes = struct.unpack_from('<2I',row,256)
                when = _u64(row,504)
                if (mask & ~127 or mask and not mask&1 or visibility&~63 or buff_count>128 or
                        buff_total>4096 or buff_count>buff_total or buff_bytes!=buff_count*BUFF_BYTES or
                        (buff_count and buff_at!=details_used) or details_start+buff_at+buff_bytes>len(data) or
                        mask&96==96 or mask and (not object_id or not 1<=presentation<=9999999 or not start<=when<=end) or
                        mask&32 and buff_count!=buff_total or mask&64 and buff_count>=buff_total):
                    raise ValueError('Invalid managed observation bounds or masks')
                if buff_count:details_used+=buff_bytes
                def text_value(block):
                    value,sep,padding=block.partition(b'\0')
                    if not sep or any(padding):raise ValueError('Invalid padded UTF8 field')
                    return value.decode('utf-8')
                runtime_name=text_value(row[264:360])
                runtime_asset=text_value(row[360:500])
                buffs=[]
                for index in range(buff_count):
                    at=details_start+buff_at+index*BUFF_BYTES
                    ident,instance,layers,began,delay,duration,action,skill,originator,instigator,buff_slot,flags=struct.unpack_from('<iIiIiiiiIIiI',data,at)
                    if not 1<=ident<=9999999 or not 0<=layers<=1000000 or flags&252:
                        raise ValueError('Invalid buff observation')
                    buffs.append({'config_id':ident,'instance_id':instance,'layers':layers,
                        'ui_start_time_raw':began,'delay_raw':delay,'duration_raw':duration,
                        'duration_ms':duration if 0<=duration<0x3fffffff else None,
                        'duration_mode':'finite' if 0<=duration<0x3fffffff else 'sentinel_or_long_duration',
                        'action_length_raw':action,'source_skill_id':skill,'originator_object_id':originator,
                        'instigator_object_id':instigator,'skill_slot_raw':buff_slot,'show_buff_flag':bool(flags&1),
                        'duration_growth':bool(flags&2),'remaining_ms':None,
                        'effect_type_raw':(flags>>8)&255,'effect_subtype_raw':(flags>>16)&255,
                        'control_type_raw':(flags>>24)&255,
                        'scope':'client_spawned_buff_linker','name':None})
                active=bool(mask&1) and managed_status==0 and not issues&2
                hint=None
                if (version>=4 and not active and mask==0 and object_id and
                        presentation==config_id and start<=when<=end):
                    sequence=_u32(row,500)
                    if sequence:
                        hint={'game_object_id':object_id,'presentation_config_id':presentation,
                              'core_sequence':sequence,'observed_guest_ns':when,
                              'verified':False,'reason':'managed_mask_zero'}
                managed.update(managed_validity=mask,game_object_id=object_id if active else None,
                    presentation_config_id=presentation if active else None,
                    managed_core_sequence=_u32(row,500) if active else None,
                    managed_identity_hint=hint,
                    runtime_name=runtime_name if active and mask&2 else None,
                    runtime_asset_path=runtime_asset if active and mask&4 else None,
                    managed_observed_guest_ns=when if active else None,
                    actor_subtype_raw=struct.unpack_from('<i',row,236)[0] if active and mask&8 else None,
                    extra_subtype_raw=struct.unpack_from('<i',row,240)[0] if active and mask&8 else None,
                    secondary_subtype_raw=struct.unpack_from('<i',row,244)[0] if active and mask&8 else None,
                    client_buffs=buffs if active and mask&96 else None,
                    client_buff_total=buff_total if active and mask&96 else None,
                    client_buffs_complete=bool(mask&32) if active and mask&96 else None)
                if active and mask&16:
                    managed['client_visibility']={'logic_visible':bool(visibility&1),
                        'mesh_visible_override':bool(visibility&2),'in_camera':bool(visibility&4),
                        'renderer_in_camera':bool(visibility&8),'age_visible':bool(visibility&16),
                        'position_in_camera':bool(visibility&32),
                        'real_mesh_visible':bool(visibility&3) and bool(visibility&16),
                        'scope':'current_client','source':'ActorLinker_get_Visible_0x505'}
            extended = decode_actor_details(row,active) if version>=5 else {
                'client_detail_validity':0,'client_values':None,'client_energy':None,
                'client_control':None,'client_skills':None,'client_skill_array_read':None}
            entities.append({
                'id': _u64(row, 0), 'kind': GROUP_NAMES[kind], 'slot': slot,
                'source_path': {1: 'manager_250', 2: 'resource_parent_140', 3: 'manager_2f8', 4: 'manager_298'}[kind],
                'config_id': config_id if valid & 1 else None, 'camp': camp if valid & 2 else None,
                'validity': valid, 'issues': issues,
                'placement_hint': ('unknown', 'world_coordinate_candidate', 'off_map_sentinel')[placement],
                'related_actor_id': _u64(row, 32) or None,
                'position_raw': list(struct.unpack_from('<3i', row, 40)) if valid & 4 else None,
                'position_backend': pos_backend or None,
                **({'position_read_status':'backend_unverified_or_changed'} if issues&64 else {}),
                'hp': hp if valid & 8 else None, 'max_hp': maximum if valid & 8 else None,
                'health_backend': hp_backend or None, 'cooldowns': cooldowns,
                'resource_counter_240_raw': struct.unpack_from('<i', row, 104)[0] if valid & (1 << 16) else None,
                'resource_counter_1e4_raw': struct.unpack_from('<i', row, 108)[0] if valid & (1 << 17) else None,
                'skill_slot_150_id_raw': _u32(row, 116) if valid & (1 << 18) else None,
                'position_component_ac_raw': _u32(row, 120) if valid & (1 << 19) else None,
                'respawn_seconds': None, 'alive': None, 'visibility': None, 'buffs': None,
                'summoner_skill_id': None, 'control_effects': None,
                'identity_raw': _u32(row, 124), 'observed_guest_ns': observed,
                'local_slot_generation': _u64(row, 136), 'source_age_ns': None,
                'actor_type_raw': actor_type,
                'auxiliary_skill_ids': {name:config_ids[index] if skill_mask&(1<<index) else None
                                        for index,name in [(5,'basic_attack'),(6,'slot_5'),(7,'slot_7')]},
                'auxiliary_skills':auxiliary, **managed, **extended,
            })
    if version>=4 and details_used!=_u32(data,88):
        raise ValueError('Unreferenced or incomplete buff payload')
    global_valid = _u32(data, 76)
    if global_valid & ~3:
        raise ValueError('Unknown global validity bits')
    frame = {'protocol': 'HKS'+str(version), 'session_id': _u64(data, 16), 'sequence': _u64(data, 24),
            'source': _u32(data, 84), 'collector_start_guest_ns': start, 'collector_end_guest_ns': end,
            'collector_ms': (end-start)/1e6, 'source_tick': _u64(data, 48) or None,
            'source_age_ns': None, 'clock_domain': 'android_CLOCK_MONOTONIC',
            'partial_original_coverage': True, 'layout_experimental': True,
            'self_id': _u64(data, 64) if global_valid & 1 else None,
            'self_camp': struct.unpack_from('<i', data, 72)[0] if global_valid & 2 else None,
            'camera_matrix_raw': list(matrix) if matrix is not None else None,
            'match_state_2f54_raw': struct.unpack_from('<i', global_data, 72)[0] if global_fields & 2 else None,
            'match_clock_seconds': None, 'projection_verified': False,
            'managed_backend_status':GROUP_STATUSES[managed_status],
            'groups': groups, 'entities': entities}
    frame.update(decode_match_clock(global_data,start,end,_u64(data,48)) if version>=5 else {
        'match_clock':None,'match_clock_status':'not_implemented'})
    return interpret_frame(frame,configuration_cache=configuration_cache)


def decode_match_clock(block,start,end,source_tick):
    mask,delta=struct.unpack_from('<2I',block,96)
    tick,previous=struct.unpack_from('<2q',block,104)
    frame,flags,speed,status,observed,identity=struct.unpack_from('<IIfIQQ',block,120)
    retry=block[152:156];retry_count=_u32(block,156)
    if (mask&~1 or flags&~15 or status not in (0,1,2,3,4,5) or
            not ((retry==b'\0'*4 and retry_count==0) or (retry==b'RTY1' and retry_count==1)) or
            not start<=observed<=end or bool(mask)!=bool(status==0)):
        raise ValueError('Invalid HKS5 clock status or observation')
    result={'match_clock':None,'match_clock_status':GROUP_STATUSES[status],
            'capture_retry':{'discarded_registry_samples':retry_count,'maximum_retries':1,
                             'previous_frame_reused':False} if retry_count else None}
    if mask:
        if (not 0<=previous<=tick<=604800000 or not 1<=delta<=1000 or not math.isfinite(speed) or
                not 0<=speed<=128 or not flags&2 or not flags&4 or flags&8 or not identity or source_tick!=frame):
            raise ValueError('Invalid HKS5 logic clock')
        result.update(match_clock={'logic_tick_ms':tick,'last_logic_tick_ms':previous,'frame_number':frame,
            'frame_delta_ms':delta,'frame_speed':speed,'paused':bool(flags&1),'source_identity':identity,
            'observed_guest_ns':observed,'clock_domain':'FrameSynchr.LogicFrameTick',
            'source':'checked_Singleton_FrameSynchr_GetInstance'},match_clock_seconds=tick/1000,source_tick=frame)
    return result


def decode_actor_details(row, active):
    """HKS5 checked client fields; no synthetic castability or clock."""
    mask,control,skills=_u32(row,512),_u32(row,580),_u32(row,596)
    skill_objects=_u32(row,600)
    equipment_count=struct.unpack_from('<H',row,1516)[0]
    if (mask&~31 or control&~((1<<19)-1) or skills&~65535 or skill_objects&~skills or
            row[604:608]!=b'\0'*4 or row[1518:1536]!=b'\0'*18 or
            (not mask&16 and any(row[1504:1518])) or equipment_count>6 or
            (mask&16 and any(row[1504+equipment_count*2:1516]))):
        raise ValueError('Invalid HKS5 detail flags or reserved fields')
    result={'client_detail_validity':mask,'client_values':None,'client_energy':None,
            'client_control':None,'client_skills':None,'client_skill_array_read':None,'client_equipment':None}
    if active and mask&16:
        result['client_equipment']={'ids':list(struct.unpack_from('<6H',row,1504)[:equipment_count]),
            'scope':'client_EquipLinkerComponent_common_six_slots','layout_checked':True,
            'complete_inventory':False}
    if active and mask&1:
        keys=('experience','experience_max','gold','incoming_gold','hp','max_hp','shield_max','shield',
              'charge_max','charge','level','grow_value_raw')
        result['client_values']=dict(zip(keys,struct.unpack_from('<12i',row,516)),scope='client_ValueLinkerComponent')
    if active and mask&2:
        result['client_energy']=dict(zip(('type_raw','current','maximum','extra_maximum'),struct.unpack_from('<4i',row,564)),
                                     scope='client_EnergyLogic')
    if active and mask&4:
        keys=('is_in_battle','is_in_battle_with_hero','is_auto_ai','is_called_monster','is_called_actor','is_dead',
              'is_dying','has_called_monster','do_not_copy_host_info','forbid_select','forbid_select_friend_camp',
              'no_move','forbid_select_by_skill_organ','in_grass','frozen','in_room','ignore_base_attribute_dead_control',
              'in_fantasy','forbid_select_by_head_button')
        result['client_control']={k:bool(control&(1<<i)) for i,k in enumerate(keys)}
        result['client_control'].update(behavior_mode_raw=struct.unpack_from('<i',row,584)[0],
            dead_mode_raw=struct.unpack_from('<i',row,588)[0],revive_cooldown_raw=struct.unpack_from('<i',row,592)[0],
            scope='client_ObjLinkerWrapper',complete_mechanical_state=False)
    decoded=[]
    for slot in range(16):
        data=row[608+slot*48:656+slot*48]
        if not skills&(1<<slot):
            if any(data):raise ValueError('Data in invalid HKS5 skill slot')
            decoded.append(None);continue
        core,level,cd,maximum,base,beans,bean_cd,bean_max,disabled,flags,target,overlay=struct.unpack('<IiiiiiIIIIIi',data)
        if core!=slot or flags&~63:
            raise ValueError('Invalid HKS5 skill slot or flags')
        decoded.append({'core_slot':core,'level':level,'cooldown_ms':cd,'cooldown_max_ms':maximum,
            'configured_cooldown_ms':base,'bean_amount':beans,'bean_cooldown_raw':bean_cd,'bean_max_cooldown_raw':bean_max,
            'disabled_flags_raw':disabled,'is_cd_ready':bool(flags&1),'is_unloaded':bool(flags&2),
            'usable_at_zero_level':bool(flags&4),'consumes_bean':bool(flags&8),'ignore_disable':bool(flags&16),
            'can_level_up':bool(flags&32),'target_object_id':target,'buff_overlay':overlay,
            'is_enabled':disabled==0,
            'can_operate':disabled==0 or ((disabled&0xffffffef)-(1<<32) if disabled&0x80000000 else disabled&0xffffffef)<1,
            'in_limited_operate_status':disabled!=0 and disabled&0xffffffe6==0,
            'castable':None,'scope':'client_SkillSlotLinker'})
        ident,cost=struct.unpack_from('<Ii',row,1376+slot*8)
        if skill_objects&(1<<slot) and not 1<=ident<=9999999:
            raise ValueError('Invalid HKS5 SkillLinker ID')
        decoded[-1].update(config_id=ident if skill_objects&(1<<slot) else None,
                           energy_cost_raw=cost if skill_objects&(1<<slot) else None,
                           cost_source='client_SkillLinker.SkillCost' if skill_objects&(1<<slot) else None)
    if active and mask&8:
        result['client_skills']=decoded
        result['client_skill_array_read']=True
    return result


@lru_cache(maxsize=1)
def semantic_catalog():
    paths = [Path(__file__).with_name('game_semantics.json'),Path(__file__).resolve().parents[1]/'configs/game_semantics.json',
             Path(__file__).resolve().parents[1]/'game_semantics.json']
    for path in paths:
        if path.exists():
            return json.loads(path.read_text(encoding='utf-8'))
    return {}


def native_buff_configuration(buff,cache=None):
    try:
        from .buff_catalog import native_effect_configuration
    except ImportError:
        from buff_catalog import native_effect_configuration
    return native_effect_configuration(buff['config_id'],buff['effect_type_raw'],buff['effect_subtype_raw'],buff['control_type_raw'],cache=cache)


def project_position(position_raw, matrix, width, height):
    """Original xyz/1000, column-major camera convention; no visibility inference."""
    if position_raw is None or matrix is None or width<=0 or height<=0:
        return None
    xyz=[value/1000 for value in position_raw]+[1]
    clip=[sum(matrix[r+4*k]*v for k,v in enumerate(xyz)) for r in range(4)]
    if not all(math.isfinite(v) for v in clip) or clip[3] <= 1e-6:
        return None
    x,y=width/2*(1+clip[0]/clip[3]),height/2*(1-clip[1]/clip[3])
    return {'x':x,'y':y,'inside_viewport':0<=x<width and 0<=y<height,'clip_w':clip[3],
            'visibility':None,'convention':'xyz/1000_column_major'}


def interpret_frame(frame, catalog=None,*,configuration_cache=None):
    catalog = semantic_catalog() if catalog is None else catalog
    sources = catalog.get('sources',{})
    for entity in frame['entities']:
        ident=str(entity['config_id'])
        camp=entity['camp']
        entity['camp_name']={0:'中立',1:'阵营1',2:'阵营2'}.get(camp)
        entity['relation_to_self']=(None if camp is None else 'neutral' if camp==0 else
                                    'self' if entity['id']==frame['self_id'] else
                                    None if frame['self_camp'] is None else 'ally' if camp==frame['self_camp'] else 'enemy')
        actor_type=catalog.get('actor_types',{}).get(str(entity['actor_type_raw']))
        entity['actor_type_name']=actor_type['name'] if actor_type else None
        entity['actor_type_enum']=actor_type['enum'] if actor_type else None
        if entity['kind']=='heroes':
            hero=catalog.get('heroes',{}).get(ident,{})
            training=catalog.get('training_actor_ids',{}).get(ident,{})
            entity['display_name']=hero.get('name') or training.get('name') or ('英雄配置'+ident if entity['config_id'] else None)
            entity['name_source']=hero.get('source') or ('training_observation' if training else None)
            entity['unit_kind']='hero' if hero else 'training_unit' if training else 'hero_list_actor'
        elif entity['actor_type_raw']==2:
            entity['display_name']='机关/建筑 '+ident;entity['unit_kind']='structure';entity['name_source']='CoreDef.ActorTypeDef'
        elif entity['kind']=='resources':
            entity['display_name']='中立资源 '+ident;entity['unit_kind']='neutral_resource';entity['name_source']='resource_list_and_camp'
        elif entity['kind']=='minions':
            entity['display_name']=('兵线/阵营怪物 ' if camp in (1,2) else '怪物 ')+ident
            entity['unit_kind']='camp_monster_or_minion' if camp in (1,2) else 'monster'
            entity['name_source']='monster_type_source_vector_and_camp'
        else:
            entity['display_name']=(entity['actor_type_name'] or '其他单位')+' '+ident
            entity['unit_kind']='other_actor';entity['name_source']='actor_type_or_source_list'
        observed=catalog.get('observed_units',{}).get(str(entity.get('presentation_config_id') or entity['config_id']))
        variant=catalog.get('configured_resource_variants',{}).get(ident) if entity['kind']=='resources' else None
        entity['configured_resource_variant']=dict(variant) if variant else None
        if variant:
            active=(entity.get('game_object_id') is not None and entity.get('managed_core_sequence') is not None and
                    entity.get('presentation_config_id')==entity['config_id'] and bool(entity.get('runtime_name')))
            entity['configured_resource_variant'].update(current_active_unit_verified=active,
                runtime_display_name_verified=bool(active),
                current_runtime_name=entity.get('runtime_name') if active else None,
                runtime_name_matches_configuration=(entity['runtime_name']==variant.get('configuration_name')) if active else None)
        if entity.get('runtime_name'):
            entity['display_name']=entity['runtime_name']
            entity['name_source']='current_client_ActorStaticData_ResInfo_Name'
        elif observed and (entity['actor_type_raw'] is None or observed['actor_type']==entity['actor_type_raw']):
            entity['display_name']=observed['display_name']
            entity['name_source']='recorded_game_config_name_same_game_version'
        elif variant:
            entity['display_name']=variant.get('configuration_name',variant['configuration_species'])+'（配置'+ident+'）'
            entity['name_source']='verified_native_monster_configuration_name' if variant.get('runtime_configuration_name_verified') else 'native_monster_configuration_species_enum'
        entity['asset_path']=entity.get('runtime_asset_path') or (observed.get('asset_path') if observed else None)
        subtype=entity.get('actor_subtype_raw')
        entity['actor_subtype_name']=None
        entity['actor_subtype_enum']=None
        if subtype is not None and entity['actor_type_raw'] in (1,2):
            table=catalog.get('organ_types' if entity['actor_type_raw']==2 else 'monster_types',{})
            definition=table.get(str(subtype),{})
            entity['actor_subtype_name']=definition.get('name')
            entity['actor_subtype_enum']=definition.get('enum')
            if entity['actor_type_raw']==1:
                entity['unit_kind']={1:'lane_unit',2:'jungle_monster',3:'pve_jungle_monster'}.get(subtype,'monster')
        client_visibility=entity.get('client_visibility')
        if client_visibility is not None:
            entity['visibility']=client_visibility['logic_visible']
        if entity.get('client_buffs') is not None:
            entity['buffs']=entity['client_buffs']
            for buff in entity['buffs']:
                buff['remaining_ms']=None
                buff.pop('remaining_time_basis',None)
                buff.pop('remaining_time_scope',None)
                definition=catalog.get('known_buffs',{}).get(str(buff['config_id']),{})
                buff['name']=definition.get('name')
                buff['name_source']=definition.get('source')
                buff['native_configuration']=native_buff_configuration(buff,configuration_cache)
                clock=frame.get('match_clock')
                age=clock['logic_tick_ms']-buff['ui_start_time_raw'] if clock else None
                if (age is not None and age>=0 and buff['ui_start_time_raw']>0 and buff['duration_ms'] is not None
                        and buff['duration_ms']>0 and buff['delay_raw']==0 and not buff['duration_growth']):
                    buff['remaining_ms']=max(0,buff['duration_ms']-age)
                    buff['remaining_time_basis']='Duration_minus_FrameSynchr_LogicFrameTick_age'
                    buff['remaining_time_scope']='client_config_countdown'
                for key,table in [('effect_type','buff_effect_types'),('effect_subtype','buff_effect_subtypes'),('control_type','buff_control_types')]:
                    info=catalog.get(table,{}).get(str(buff[key+'_raw']),{})
                    buff[key+'_enum']=info.get('enum')
                    buff[key+'_name']=info.get('name')
            entity['control_effects']=[{'buff_id':b['config_id'],'instance_id':b['instance_id'],
                'effect_subtype':b.get('effect_subtype_name'),'effect_subtype_enum':b.get('effect_subtype_enum'),
                'control_type':b.get('control_type_name'),'control_type_enum':b.get('control_type_enum'),
                'control_type_raw':b['control_type_raw'],'scope':'client_spawned_buff_configs'}
                for b in entity['buffs'] if b['control_type_raw'] or b.get('effect_type_enum')=='SKILL_COMBINE_TYPE_CONTROL']
        xyz=entity['position_raw']
        entity['world_position']={'x':xyz[0]/1000,'y':xyz[1]/1000,'z':xyz[2]/1000,
                                  'unit':'unity_world_unit','source':'original_projection_scale'} if xyz is not None else None
        entity['hp_percent']=(100*entity['hp']/entity['max_hp']) if entity['hp'] is not None else None
        entity['health_state']=None if entity['hp'] is None else 'zero' if entity['hp']==0 else 'positive'
        speed=entity['position_component_ac_raw']
        entity['move_speed']=speed/10 if speed is not None else None
        entity['move_speed_source']='training_attribute_panel_483_raw_4830' if speed is not None else None
        summoner=entity['skill_slot_150_id_raw']
        summoner_info=catalog.get('summoners',{}).get(str(summoner))
        entity['summoner_skill_id']=summoner if summoner_info else None
        entity['summoner_skill_name']=summoner_info['name'] if summoner_info else None
        for cd in entity['cooldowns']:
            definition=catalog.get('cooldown_slots',[{}]*5)[cd['slot']]
            cd['canonical_skill']=definition.get('role')
            cd['label']=definition.get('name')
            cd['core_slot']=definition.get('core_slot')
            cd['remaining_ms']=cd['raw_fixed']/8192 if cd['confirmed'] and cd['raw_fixed'] is not None else None
            cd['cooldown_active']=cd['remaining_ms']>0 if cd['remaining_ms'] is not None else None
            cd['castable']=None
            cd['name']=entity['summoner_skill_name'] if cd['slot']==4 else None
            hero=catalog.get('heroes',{}).get(ident,{}) if entity['kind']=='heroes' else {}
            names=hero.get('ability_names_in_page_order',[])
            if cd['slot']<3 and len(names)>cd['slot']+1:
                cd['official_ability_name_reference']=names[cd['slot']+1]
                cd['official_ability_name_source']=hero.get('official_page')
        for skill in entity.get('client_skills') or []:
            if skill is None:continue
            slot=skill['core_slot']
            by_slot={cd['core_slot']:cd for cd in entity['cooldowns']}
            matching=by_slot.get(slot)
            skill['canonical_skill']=matching['canonical_skill'] if matching else {0:'basic_attack',5:'slot_5',7:'slot_7'}.get(slot)
            skill['label']=matching['label'] if matching else {0:'普攻',5:'辅助槽5',7:'辅助槽7'}.get(slot)
            skill['native_cooldown_delta_ms']=(skill['cooldown_ms']-matching['remaining_ms']
                if matching and matching['remaining_ms'] is not None else None)
        entity['resource_timer']=None
        if entity['kind']=='resources':
            current,maximum=entity['resource_counter_240_raw'],entity['resource_counter_1e4_raw']
            if current is not None and maximum is not None and 0<=current<=maximum<=3600000 and maximum>0:
                mode='counting_down' if current<maximum else 'duration_or_reset'
                entity['resource_timer']={'counter_ms':current,'configured_interval_ms':maximum,
                    'counter_seconds':current/1000,'interval_seconds':maximum/1000,'mode':mode,
                    'respawn_remaining_seconds':current/1000 if entity['hp']==0 else None,
                    'respawn_interpretation':'health_zero_plus_original_resource_timer_path' if entity['hp']==0 else None,
                    'source':'original_0x1129b74_fields_240_1e4_div1000',
                    'not_a_match_clock':True}
        entity['gameplay_visibility']=None
        entity['unresolved_semantics']=['camp_specific_vision_rules','hidden_Core_only_buffs','complete_mechanical_control_state']
        if entity.get('client_buffs') is None:entity['unresolved_semantics'].append('buffs')
        if entity.get('client_visibility') is None:entity['unresolved_semantics'].append('client_visibility')
    frame['semantic_catalog_date']=catalog.get('catalog_date')
    frame['semantic_sources']=sources
    frame['semantic_units']={'world_position':'original raw /1000','move_speed':'panel value, raw /10',
                              'cooldown_remaining_ms':'fixed raw /8192','resource_timer':'raw /1000 seconds'}
    actors = {}
    for entity in frame['entities']:
        actor = entity['related_actor_id'] if not entity['issues'] & 2 else None
        entity['canonical_actor_id'] = actor
        entity['same_actor_observation_ids'] = []
        if actor is not None:
            actors.setdefault(actor, []).append(entity)
    for observations in actors.values():
        for entity in observations:
            entity['same_actor_observation_ids'] = [other['id'] for other in observations if other is not entity]
    return frame


class ResourceTimeline:
    """Observed resource transitions; never synthesizes health or ticks a local timer.

    A zero-health anchor can bridge temporarily unreadable health while the SAME
    resource counter continues. Group failures, identity changes and gaps reset
    that evidence. Starting mid-countdown does not prove a preceding death.
    """
    def __init__(self):
        self.session = self.sequence = None
        self.states = {}
        self.last_clock=None

    def apply(self, frame):
        if self.session != frame['session_id'] or (self.sequence is not None and frame['sequence'] <= self.sequence):
            self.states.clear()
            self.last_clock=None
        clock=frame.get('match_clock')
        if clock:
            key=(clock['source_identity'],clock['logic_tick_ms'])
            if self.last_clock and (key[0]!=self.last_clock[0] or key[1]<self.last_clock[1]):self.states.clear()
            self.last_clock=key
        self.session, self.sequence = frame['session_id'], frame['sequence']
        events = frame['game_events'] = []
        for entity in frame['entities']:
            if entity['kind'] == 'resources':
                entity['resource_lifecycle'] = {'phase': 'unknown', 'zero_health_observed_guest_ns': None,
                    'respawn_remaining_seconds': None, 'evidence': None}
        group = next((g for g in frame['groups'] if g['kind'] == 'resources'), None)
        if group is None or group['status'] not in ('read', 'empty'):
            self.states.clear()
            return frame
        seen = set()
        for entity in frame['entities']:
            if entity['kind'] != 'resources':
                continue
            ident = entity['id']
            seen.add(ident)
            timer = entity.get('resource_timer')
            now = entity['observed_guest_ns']
            signature = (entity['config_id'], entity['local_slot_generation'], entity['related_actor_id'])
            previous = self.states.get(ident)
            if (previous and (signature != previous['signature'] or
                    not 0 < now-previous['time'] <= 2_000_000_000)):
                previous = None
            if timer is None or entity['issues'] & 2 or entity['config_id'] is None:
                self.states.pop(ident, None)
                continue
            current, interval = timer['counter_ms'], timer['configured_interval_ms']
            hp = entity['hp']
            if previous and (interval != previous['interval'] or current > previous['counter']):
                previous_anchor = None
            else:
                previous_anchor = previous['zero'] if previous else None
            zero = now if hp == 0 else previous_anchor if hp is None else None
            if hp == 0 and previous_anchor is not None:
                zero = previous_anchor
            lifecycle = entity['resource_lifecycle']
            lifecycle['zero_health_observed_guest_ns'] = zero
            if hp is not None and hp > 0:
                lifecycle.update(phase='positive_health', evidence='current_health_read')
            elif zero is not None:
                phase = 'zero_health_waiting' if hp == 0 and current == interval else (
                    'respawn_countdown_observed' if current > 0 else 'timer_elapsed_health_unconfirmed')
                lifecycle.update(phase=phase, respawn_remaining_seconds=current/1000,
                    evidence='zero_health_then_same_resource_timer')
                timer['respawn_remaining_seconds'] = current/1000
                timer['respawn_interpretation'] = lifecycle['evidence']
            elif current < interval:
                lifecycle.update(phase='countdown_without_zero_health_anchor', evidence='resource_counter_only')
            else:
                lifecycle.update(phase='interval_or_reset', evidence='resource_counter_only')
            # Events describe observed changes, not asserted gameplay causality.
            types = []
            if previous is not None:
                if hp == 0 and previous['hp'] is not None and previous['hp'] > 0:
                    types.append('resource_health_reached_zero')
                if current < interval and previous['counter'] == interval and current < previous['counter']:
                    types.append('resource_countdown_started')
                if hp is not None and hp > 0 and previous['zero'] is not None:
                    types.append('resource_positive_health_returned')
                if current == interval and previous['counter'] < interval:
                    types.append('resource_timer_reset')
            for event_type in types:
                events.append({'type': event_type, 'entity_id': ident, 'config_id': entity['config_id'],
                    'sequence': frame['sequence'], 'observed_guest_ns': now, 'clock_domain': frame['clock_domain'],
                    'counter_ms': current, 'configured_interval_ms': interval, 'hp': hp,
                    'prior_zero_health_observed_guest_ns': previous['zero'] if previous else None})
            self.states[ident] = {'signature': signature, 'time': now, 'hp': hp, 'counter': current,
                                 'interval': interval, 'zero': zero}
        self.states = {key: value for key, value in self.states.items() if key in seen}
        return frame


class ActorTimeline:
    """Events between complete client observations, fenced by actor identity."""
    def __init__(self):
        self.session = self.sequence = None
        self.states = {}
        self.last_clock=None

    def apply(self, frame):
        if self.session!=frame['session_id'] or self.sequence is not None and frame['sequence']<=self.sequence:
            self.states.clear()
            self.last_clock=None
        clock=frame.get('match_clock')
        if clock:
            key=(clock['source_identity'],clock['logic_tick_ms'])
            if self.last_clock and (key[0]!=self.last_clock[0] or key[1]<self.last_clock[1]):self.states.clear()
            self.last_clock=key
        self.session,self.sequence=frame['session_id'],frame['sequence']
        events=frame.setdefault('game_events',[])
        states={}
        for entity in frame['entities']:
            ident=entity.get('game_object_id')
            if ident is None or ident in states:
                continue
            now=entity['managed_observed_guest_ns']
            signature=(entity['id'],entity['local_slot_generation'],entity['managed_core_sequence'])
            visibility=entity.get('client_visibility')
            visible=visibility['logic_visible'] if visibility is not None else None
            buffs=({(buff['config_id'],buff['instance_id']):buff['layers'] for buff in entity['client_buffs']}
                   if entity.get('client_buffs_complete') else None)
            previous=self.states.get(ident)
            if previous and signature==previous['signature'] and 0<now-previous['time']<=2_000_000_000:
                common={'entity_id':entity['id'],'game_object_id':ident,'config_id':entity['config_id'],
                        'sequence':frame['sequence'],'observed_guest_ns':now,'clock_domain':frame['clock_domain'],
                        'scope':'current_client'}
                if visible is not None and previous['visible'] is not None and visible!=previous['visible']:
                    events.append(dict(common,type='client_visibility_changed',visible=visible))
                if buffs is not None and previous['buffs'] is not None:
                    old=previous['buffs']
                    for key in buffs.keys()-old.keys():
                        events.append(dict(common,type='client_buff_added',buff_id=key[0],instance_id=key[1],layers=buffs[key]))
                    for key in old.keys()-buffs.keys():
                        events.append(dict(common,type='client_buff_removed',buff_id=key[0],instance_id=key[1]))
                    for key in old.keys()&buffs.keys():
                        if old[key]!=buffs[key]:
                            events.append(dict(common,type='client_buff_layers_changed',buff_id=key[0],instance_id=key[1],layers=buffs[key]))
            states[ident]={'signature':signature,'time':now,'visible':visible,'buffs':buffs}
        self.states=states
        return frame


class GameClient:
    def __init__(self, host='127.0.0.1', port=18768, timeout=3, viewport=None,*,readonly_configurations=False):
        if viewport is not None and (len(viewport)!=2 or any(not 0<v<=32768 for v in viewport)):
            raise ValueError('Invalid viewport dimensions')
        self.viewport=viewport
        self.readonly_configurations=readonly_configurations
        self.socket = socket.create_connection((host, port), timeout=timeout)
        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.session = self.sequence = None
        self.resources = ResourceTimeline()
        self.actor_events = ActorTimeline()

    def exact(self, count):
        if count==0:return b''
        first=self.socket.recv(count)
        if not first:raise ConnectionError('Game collector disconnected')
        if len(first)==count:return first
        data = bytearray(first)
        while len(data) < count:
            chunk = self.socket.recv(count-len(data))
            if not chunk:
                raise ConnectionError('Game collector disconnected')
            data.extend(chunk)
        return bytes(data)

    def pull(self,_bundle=False):
        before = time.perf_counter_ns()
        try:
            if _bundle not in (False,True,2,3,4,5,6,7,9):raise ValueError('Invalid bundle version')
            self.socket.sendall(b'BND9' if _bundle==9 else b'BND7' if _bundle==7 else b'BND6' if _bundle==6 else b'BND5' if _bundle==5 else b'BND4' if _bundle==4 else b'BND3' if _bundle==3 else b'BND2' if _bundle==2 else b'BND1' if _bundle else b'PULL')
            header = self.exact(HEADER_SIZE)
            data = header+self.exact(frame_size(header)-HEADER_SIZE)
            received = time.perf_counter_ns()
            try:
                from .buff_catalog import ReadOnlyConfigurationCache
            except ImportError:
                from buff_catalog import ReadOnlyConfigurationCache
            self._configuration_cache=ReadOnlyConfigurationCache() if getattr(self,'readonly_configurations',False) else {}
            if isinstance(self._configuration_cache,ReadOnlyConfigurationCache):
                self._configuration_cache.skill_evidence_cache=getattr(self,'readonly_skill_evidence_cache',False)
            frame = decode_frame(data,configuration_cache=self._configuration_cache)
            if self.viewport is not None:
                frame['viewport']=list(self.viewport)
                for entity in frame['entities']:
                    entity['screen_position']=project_position(entity['position_raw'],frame['camera_matrix_raw'],*self.viewport)
            if self.session == frame['session_id'] and frame['sequence'] <= self.sequence:
                raise ValueError('Non-monotonic sequence')
            self.session, self.sequence = frame['session_id'], frame['sequence']
            self.resources.apply(frame)
            self.actor_events.apply(frame)
        except BaseException:
            self.close()
            raise
        frame['host_receive_perf_ns'] = received
        frame['request_round_trip_ms'] = (received-before)/1e6
        ready = time.perf_counter_ns()
        frame['receiver_processing_ms'] = (ready-received)/1e6
        frame['request_to_ready_ms'] = (ready-before)/1e6
        return frame, data

    def close(self):
        self.socket.close()

    def pull_core(self,version=1,_request=True):
        """Pull the separately timed native Core effect channel, when supported."""
        try:
            try:
                from .core_stream import pull_on_socket
            except ImportError:
                from core_stream import pull_on_socket
            before=time.perf_counter_ns()
            frame,raw=pull_on_socket(self.socket,version,send_request=_request,
                configuration_cache=getattr(self,'_configuration_cache',None) if not _request else None)
            received=time.perf_counter_ns()
            if self.session==frame['session_id'] and frame['sequence']<=self.sequence:
                raise ValueError('Non-monotonic Core sequence')
            self.session,self.sequence=frame['session_id'],frame['sequence']
            frame['request_to_ready_ms']=(received-before)/1e6
            return frame,raw
        except BaseException:
            self.close()
            raise

    def pull_with_core(self,version=1,include_vision=False,vision_version=4,bundle=False,include_mechanics=False,mechanics_version=6,
                       *,native_skill_backend=None,native_skill_slots=(0,1,2,3,6,7)):
        """Join checked identities; preserve both independent observation times."""
        if bundle and (version not in (5,12) or not include_vision or vision_version not in (4,5)):
            raise ValueError('Bundled transport requires HKE3 effects and HKV2/HKV3 vision')
        if mechanics_version not in (6,7,8,9,11):raise ValueError('Unsupported mechanics version')
        if bundle and vision_version==5 and (mechanics_version not in (9,11) or not include_mechanics):
            raise ValueError('HKV3 bundles require HKM4/HKM5 mechanics')
        if mechanics_version==11 and (not bundle or vision_version!=5):raise ValueError('HKM5 requires the complete BND7 bundle')
        if version==12 and (not bundle or vision_version!=5 or not include_mechanics or mechanics_version!=11):
            raise ValueError('HKE4 requires the complete BND9 bundle')
        bundle_mode=(7 if mechanics_version==11 else 6) if vision_version==5 else {6:2,7:3,8:4,9:5}[mechanics_version]
        if version==12:bundle_mode=9
        bundle_started=time.perf_counter_ns()
        frame,raw=self.pull(_bundle=bundle_mode if include_mechanics else True) if bundle else self.pull()
        hks_ready=time.perf_counter_ns()
        core,core_raw=self.pull_core(version,_request=False) if bundle else self.pull_core(version)
        if frame['session_id']!=core['session_id']:
            raise ValueError('Game/Core collector session mismatch')
        by_id={a['game_object_id']:a for a in core['actors'] if a['game_object_id'] is not None}
        for entity in frame['entities']:
            entity['core_effects']=None
            entity['core_effects_complete_for_four_holder_lists']=None
            entity['core_control_buffs']=None
            entity['native_controller']=None
            native=by_id.get(entity.get('game_object_id'))
            attach_core_buff_timers(entity,native)
            if not native or native['core_sequence']!=entity.get('managed_core_sequence'):
                continue
            if native['camp']!=entity.get('camp') or native['config_id']!=entity.get('presentation_config_id'):
                continue
            entity['core_effects']=native['effects']
            entity['core_effects_complete_for_four_holder_lists']=native['effects_complete_for_four_holder_lists']
            entity['core_effects_observed_guest_ns']=native['observed_guest_ns']
            entity['core_control_buffs']={k:native[k] for k in ('control_buff_categories_complete',
                'has_hard_control_buff','has_soft_control_buff','all_mechanical_control_states_complete')}
            entity['native_controller']=native.get('native_controller')
            shown={(b['config_id'],b['instance_id']) for b in entity.get('client_buffs') or []}
            for effect in entity['core_effects'] or []:
                effect['client_displayed']=(effect['config_id'],effect['instance_id']) in shown if entity.get('client_buffs_complete') else None
        frame['native_core_observation']=core
        frame['combined_observation_atomic']=False
        frame['transport_mode']=(('BND7' if mechanics_version==11 else 'BND6') if vision_version==5 else {6:'BND2',7:'BND3',8:'BND4',9:'BND5'}[mechanics_version] if include_mechanics else 'BND1') if bundle else 'separate_requests'
        if version==12:frame['transport_mode']='BND9'
        raws=[raw,core_raw]
        if include_vision:
            vision,vision_raw=self.pull_core(10 if vision_version==5 else vision_version,_request=False) if bundle else self.pull_core(10 if vision_version==5 else vision_version)
            if vision['session_id']!=frame['session_id']:raise ValueError('Game/vision collector session mismatch')
            by_id={a['game_object_id']:a for a in vision['actors'] if a['game_object_id'] is not None}
            for entity in frame['entities']:
                entity['native_camp_visibility']=None
                native=by_id.get(entity.get('game_object_id'))
                if native and native['core_sequence']==entity.get('managed_core_sequence') and native['camp']==entity.get('camp') and native['config_id']==entity.get('presentation_config_id'):
                    entity['native_camp_visibility']=native
            frame['native_vision_observation']=vision
            raws.append(vision_raw)
        if include_mechanics:
            mechanics,mechanics_raw=self.pull_core(mechanics_version,_request=False) if bundle else self.pull_core(mechanics_version)
            if mechanics['session_id']!=frame['session_id']:raise ValueError('Game/mechanics collector session mismatch')
            by_id={a['game_object_id']:a for a in mechanics['actors'] if a['game_object_id'] is not None}
            for entity in frame['entities']:
                entity['native_mechanics']=None;native=by_id.get(entity.get('game_object_id'))
                if native and native['core_sequence']==entity.get('managed_core_sequence') and native['camp']==entity.get('camp') and native['config_id']==entity.get('presentation_config_id'):
                    entity['native_mechanics']=native
                    state=native['mechanics'];skills=state.get('skill_restrictions') if state else None
                    if skills and skills['slots'] is not None:
                        client_slots={s['core_slot']:s for s in entity.get('client_skills') or [] if s is not None}
                        for slot in skills['slots']:
                            source=client_slots.get(slot['core_slot'])
                            if source is not None:
                                attach_client_slot_observation(slot,source,entity.get('managed_observed_guest_ns'))
            frame['native_mechanics_observation']=mechanics;raws.append(mechanics_raw)
        if native_skill_backend is not None:
            started=time.monotonic_ns()
            for entity in frame['entities']:
                if entity.get('relation_to_self')!='self':continue
                try:
                    observations=native_skill_backend.observe_entity(entity,native_skill_slots)
                    attach_engine_skill_observations(entity,observations)
                    entity['native_skill_query_error']=None
                except (OSError,ValueError) as error:
                    attach_engine_skill_observations(entity,[])
                    entity['native_skill_query_error']=str(error)
            frame['native_skill_enrichment_ms']=(time.monotonic_ns()-started)/1e6
            frame['native_skill_query_mode']='optional_copied_ARM64_host_queries'
        try:from .cooldown_quality import annotate as annotate_cooldowns
        except ImportError:from cooldown_quality import annotate as annotate_cooldowns
        annotate_cooldowns(frame)
        bundle_ready=time.perf_counter_ns()
        frame['bundle_request_start_perf_ns']=bundle_started
        frame['bundle_timing_ms']={'request_to_hks_ready':(hks_ready-bundle_started)/1e6,
                                  'remaining_channels_and_join':(bundle_ready-hks_ready)/1e6,
                                  'request_to_bundle_ready':(bundle_ready-bundle_started)/1e6}
        try:
            from .observation_views import NativeFrame
        except (ImportError,ValueError):
            try:from observation_views import NativeFrame
            except ImportError:NativeFrame=None
        return NativeFrame(frame) if NativeFrame else frame,tuple(raws)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _distribution(values):
    values = sorted(values)
    return {key: values[min(len(values)-1, round((len(values)-1)*fraction))]
            for key, fraction in [('min', 0), ('p50', .5), ('p95', .95), ('p99', .99), ('max', 1)]}


def capture(host, port, seconds, hz, output, viewport=None, core=False, vision=False, mechanics=None,mechanics_version=9,vision_version=None):
    if mechanics is None:mechanics=core and vision
    if not 0 < seconds <= 3600 or not 0 < hz <= 1000 or (vision or mechanics) and not core:
        raise ValueError('Capture limits: 0<seconds<=3600, 0<hz<=1000')
    if vision_version is None:vision_version=5 if vision and mechanics and mechanics_version in (9,11) else 4
    if vision and vision_version not in (4,5):raise ValueError('Unsupported vision version')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    from contextlib import ExitStack
    rtts, collect, sizes, counts, statuses = [], [], [], [], Counter()
    combined_ready,core_ms,vision_ms,mechanics_ms=[],[],[],[]
    processing, ready, event_counts = [], [], Counter()
    identities = set()
    latest = None
    started = time.perf_counter()
    with (ExitStack() as extra, GameClient(host, port, viewport=viewport) as client, output.with_suffix('.hks').open('wb') as recording,
          output.with_suffix('.events.jsonl').open('w', encoding='utf-8') as event_file):
        core_recording=extra.enter_context(output.with_suffix('.hke').open('wb')) if core else None
        vision_recording=extra.enter_context(output.with_suffix('.hkv').open('wb')) if vision else None
        mechanics_recording=extra.enter_context(output.with_suffix('.hkm').open('wb')) if mechanics else None
        next_frame = started
        while time.perf_counter()-started < seconds:
            before=time.perf_counter_ns()
            if core:
                frame,raws=client.pull_with_core(5,include_vision=vision,vision_version=vision_version,bundle=vision,include_mechanics=mechanics,mechanics_version=mechanics_version);raw=raws[0]
                core_recording.write(raws[1]);core_ms.append(frame['native_core_observation']['collector_ms'])
                if vision:
                    vision_recording.write(raws[2]);vision_ms.append(frame['native_vision_observation']['collector_ms'])
                if mechanics:
                    mechanics_recording.write(raws[-1]);mechanics_ms.append(frame['native_mechanics_observation']['collector_ms'])
                combined_ready.append((time.perf_counter_ns()-before)/1e6)
            else:frame, raw = client.pull()
            recording.write(raw)
            latest = frame
            rtts.append(frame['request_round_trip_ms'])
            collect.append(frame['collector_ms'])
            processing.append(frame['receiver_processing_ms'])
            ready.append(frame['request_to_ready_ms'])
            for event in frame['game_events']:
                event_file.write(json.dumps(event, ensure_ascii=False)+'\n')
                event_counts[event['type']] += 1
            sizes.append(sum(map(len,raws)) if core else len(raw))
            counts.append(len(frame['entities']))
            for g in frame['groups']:
                statuses[g['kind']+':'+g['status']] += 1
            for e in frame['entities']:
                if e['config_id'] is not None:
                    identities.add((e['kind'], e['config_id']))
            next_frame += 1/hz
            pause = next_frame-time.perf_counter()
            if pause > 0:
                time.sleep(pause)
            else:
                next_frame = time.perf_counter()
    elapsed = time.perf_counter()-started
    report = {'frames': len(rtts), 'elapsed_seconds': elapsed, 'received_hz': len(rtts)/elapsed,
              'source_kind': 'real_game_process', 'protocol': latest['protocol'], 'partial_original_coverage': True,
              'request_round_trip_ms': _distribution(rtts), 'native_collection_ms': _distribution(collect),
              'receiver_processing_ms': _distribution(processing), 'request_to_ready_ms': _distribution(ready),
              'observed_resource_events': {k:v for k,v in event_counts.items() if k.startswith('resource_')},
              'observed_game_events': dict(event_counts),
              'frame_bytes': _distribution(sizes), 'entity_counts': _distribution(counts),
              'bytes_per_second': sum(sizes)/elapsed, 'group_status_counts': dict(statuses),
              'configuration_ids_seen': sorted(identities),
              'one_way_latency_ms': None, 'source_game_update_age_ms': None,
              'note': 'Round trip includes request, native collection and return; no division by two. '
                      'Guest and host clocks are not synchronized. Faster polling does not imply a new game tick.'}
    if core:
        report.update(auxiliary_protocols=['HKE3']+(['HKV3' if vision_version==5 else 'HKV2'] if vision else [])+([{6:'HKM1',7:'HKM2',8:'HKM3',9:'HKM4',11:'HKM5'}[mechanics_version]] if mechanics else []),transport_mode=(('BND7' if mechanics_version==11 else 'BND6') if vision_version==5 else {6:'BND2',7:'BND3',8:'BND4',9:'BND5'}[mechanics_version] if mechanics else 'BND1') if vision else 'separate_requests',
            combined_request_to_ready_ms=_distribution(combined_ready),core_collection_ms=_distribution(core_ms),
            combined_observation_atomic=False)
    if vision:report['vision_collection_ms']=_distribution(vision_ms)
    if mechanics:report['mechanics_collection_ms']=_distribution(mechanics_ms)
    output.with_suffix('.latest.json').write_text(json.dumps(latest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    output.with_suffix('.report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return report


def replay_recording(path, output, viewport=None):
    """Decode a recorded HKS2/HKS3/HKS4 stream, preserving guest timestamps."""
    if viewport is not None and (len(viewport)!=2 or any(not 0<v<=32768 for v in viewport)):
        raise ValueError('Invalid viewport dimensions')
    source, output = Path(path), Path(output)
    targets = [output.with_suffix(suffix) for suffix in ('.events.jsonl', '.latest.json', '.report.json')]
    if any(source.resolve() == target.resolve() for target in targets):
        raise ValueError('Replay output must not overwrite its source')
    output.parent.mkdir(parents=True, exist_ok=True)
    tracker, actors, events, count, latest = ResourceTimeline(), ActorTimeline(), Counter(), 0, None
    with source.open('rb') as recording, targets[0].open('w', encoding='utf-8') as event_file:
        while header := recording.read(HEADER_SIZE):
            size = frame_size(header)
            frame = decode_frame(header+recording.read(size-HEADER_SIZE))
            tracker.apply(frame)
            actors.apply(frame)
            if viewport is not None:
                frame['viewport'] = list(viewport)
                for entity in frame['entities']:
                    entity['screen_position'] = project_position(entity['position_raw'], frame['camera_matrix_raw'], *viewport)
            for event in frame['game_events']:
                event_file.write(json.dumps(event, ensure_ascii=False)+'\n')
                events[event['type']] += 1
            latest = frame
            count += 1
    if latest is None:
        raise ValueError('Empty recording')
    report = {'source': str(source), 'mode': 'recorded_real_frames', 'frames': count,
              'observed_resource_events': {k:v for k,v in events.items() if k.startswith('resource_')},
              'observed_game_events':dict(events),'clock_domain': latest['clock_domain']}
    targets[1].write_text(json.dumps(latest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    targets[2].write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18768)
    parser.add_argument('--seconds', type=float, default=10)
    parser.add_argument('--hz', type=float, default=120)
    parser.add_argument('--output', default='runs/game-stream')
    parser.add_argument('--width',type=int)
    parser.add_argument('--height',type=int)
    parser.add_argument('--replay', help='Replay an existing .hks/.hks2 recording without connecting to Android')
    parser.add_argument('--core',action='store_true',help='Also collect HKE3 native effects and checked controller summaries')
    parser.add_argument('--vision',action='store_true',help='Also collect HKV2 native camp visibility; requires --core')
    parser.add_argument('--mechanics',action=argparse.BooleanOptionalAction,default=None,help='Read native immunity contexts; defaults on with --core --vision')
    parser.add_argument('--mechanics-version',type=int,choices=(6,7,8,9,11),default=9,help='11: HKM5 independently sampled native cooldowns; 9: HKM4; 8: HKM3; 7: HKM2; 6: HKM1')
    args = parser.parse_args()
    if (args.width is None)!=(args.height is None):
        parser.error('--width and --height are required together')
    if args.vision and not args.core:parser.error('--vision requires --core')
    if args.mechanics and not args.core:parser.error('--mechanics requires --core')
    if args.replay and (args.core or args.vision or args.mechanics):parser.error('Auxiliary replay is not yet supported; preserve the raw .hke/.hkv/.hkm files')
    viewport=(args.width,args.height) if args.width is not None else None
    result = (replay_recording(args.replay, args.output, viewport) if args.replay else
              capture(args.host, args.port, args.seconds, args.hz, args.output, viewport,args.core,args.vision,args.mechanics,args.mechanics_version))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
