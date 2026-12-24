"""HKE1 native effect channel on the game collector's existing TCP endpoint."""
from __future__ import annotations
import socket
import struct
import zlib
try:
    from .buff_catalog import native_effect_configuration,ReadOnlyConfigurationCache
except ImportError:
    from buff_catalog import native_effect_configuration,ReadOnlyConfigurationCache

HEADER, ROW, EFFECT, MAX_ACTORS, MAX_EFFECTS = 96,64,64,512,16384
MAX_FRAME=HEADER+MAX_ACTORS*ROW+MAX_EFFECTS*EFFECT
STATUS={0:'read',1:'read_failed',2:'changed_during_read',4:'bounds_rejected',5:'empty'}
LISTS=('holder_list_48','holder_list_68','holder_list_a0','holder_list_c0')


def native_buff_remaining_ms(start_tick_ms,action_duration_ms,clock_tick_ms):
    """Match the native u64 arithmetic followed by its signed-negative clamp."""
    value=(start_tick_ms+action_duration_ms-clock_tick_ms)&0xffffffffffffffff
    return 0 if value&(1<<63) else value
EFFECT_TYPES={0:'positive',1:'negative',2:'control',3:'persistent',4:'max_sentinel'}
CONTROL_TYPES={0:'none',1:'hard',2:'soft',3:'only_show_ui'}
OUT_OF_CONTROL_TYPES={0:'none',1:'taunt',2:'chaos',3:'terror'}


def frame_size(header):
    if len(header)!=HEADER or header[:6] not in (b'HKE1\x01\x01',b'HKE2\x02\x01',b'HKE3\x03\x01',b'HKE4\x04\x01',b'HKV1\x01\x01',b'HKV2\x02\x01',b'HKV3\x03\x01',b'HKM1\x01\x01',b'HKM2\x02\x01',b'HKM3\x03\x01',b'HKM4\x04\x01',b'HKM5\x05\x01'):
        raise ValueError('Unsupported Core header')
    size=struct.unpack_from('<I',header,8)[0]
    actors,effects=struct.unpack_from('<II',header,56)
    row,effect,rows,details,flags=struct.unpack_from('<HHIII',header,64)
    if (struct.unpack_from('<H',header,6)[0]!=HEADER or actors>MAX_ACTORS or effects>MAX_EFFECTS or
            row!=ROW or effect!=EFFECT or rows!=actors*ROW or details!=effects*EFFECT or flags!=1 or
            (header[:4]==b'HKE4' and (struct.unpack_from('<I',header,80)[0]>1 or any(header[84:])) or
             header[:4]!=b'HKE4' and any(header[80:])) or size!=HEADER+rows+details or size>MAX_FRAME):
        raise ValueError('Invalid Core frame bounds')
    return size


def decode_frame(data,*,configuration_cache=None):
    if len(data)<HEADER or len(data)!=frame_size(data[:HEADER]):raise ValueError('Incomplete Core frame')
    crc=zlib.crc32(data[:12]);crc=zlib.crc32(b'\0'*4,crc);crc=zlib.crc32(memoryview(data)[16:],crc)&0xffffffff
    if crc!=struct.unpack_from('<I',data,12)[0]:raise ValueError('Core checksum mismatch')
    mechanics=data[:4] in (b'HKM1',b'HKM2',b'HKM3',b'HKM4',b'HKM5');mechanics_v2=data[:4] in (b'HKM2',b'HKM3',b'HKM4',b'HKM5');mechanics_v3=data[:4] in (b'HKM3',b'HKM4',b'HKM5');mechanics_v4=data[:4] in (b'HKM4',b'HKM5');mechanics_v5=data[:4]==b'HKM5'
    resolved_handles=data[:4]==b'HKE4'
    handle_rule_verified=resolved_handles and bool(struct.unpack_from('<I',data,80)[0])
    actor_limit=512 if handle_rule_verified else 128
    control=data[:4] in (b'HKE3',b'HKE4') or mechanics
    extended=data[4]==2 or control
    vision=data[:4] in (b'HKV1',b'HKV2',b'HKV3');vision_v2=data[:4] in (b'HKV2',b'HKV3');vision_v3=data[:4]==b'HKV3'
    session,sequence,start,end=struct.unpack_from('<4Q',data,16)
    tick,clock_status,count,total=struct.unpack_from('<4I',data,48)
    if end<start or clock_status not in (0,1,5) or clock_status==5 and count:
        raise ValueError('Invalid Core clock or time interval')
    arena=HEADER+count*ROW;used=0;actors=[]
    for i in range(count):
        row=data[HEADER+i*ROW:HEADER+(i+1)*ROW]
        token,object_id,serial,config,kind,camp,mask,when,offset,n,total_actor,status,lists=struct.unpack_from('<QIIIiiIQIHHII',row)
        if (mask&~1 or status not in STATUS or lists&~15 or n>actor_limit or total_actor>16384 or n>total_actor or
            offset!=used or arena+offset+n*EFFECT>len(data) or not control and any(row[56:]) or
            mask and (status!=0 or lists!=(1 if vision or mechanics else 15) or
                (n!=total_actor and not (resolved_handles and handle_rule_verified and 0<total_actor-n<=actor_limit)) or
                not object_id or not start<=when<=end) or
            not mask and n):raise ValueError('Invalid Core actor record')
        control_flags,forced_type,forced_count,repress=struct.unpack_from('<BBHi',row,56)
        if control and (control_flags not in (0,1,3) or
            not control_flags and any(row[56:]) or control_flags and (not mask or forced_type>3 or forced_count>128 or
                not forced_count and forced_type)):
            raise ValueError('Invalid native controller summary')
        if mechanics:
            try:
                from .mechanics_stream import decode_records
            except ImportError:
                from mechanics_stream import decode_records
            state=decode_records(data[arena+offset:arena+offset+n*EFFECT],start,end,66 if mechanics_v2 else 21,include_force=mechanics_v3,include_skills=mechanics_v4,include_cooldowns=mechanics_v5,
                readonly_evidence=isinstance(configuration_cache,ReadOnlyConfigurationCache) and
                    getattr(configuration_cache,'skill_evidence_cache',False)) if mask else None
            actors.append({'id':token,'game_object_id':object_id or None,'core_sequence':serial,'config_id':config,
                'actor_type_raw':kind,'camp':camp,'status':STATUS[status],
                'observed_guest_ns':when if mask else None,'mechanics':state,
                'native_controller':{'verified':bool(control_flags),
                    'source':'global_fallback' if control_flags&2 else 'actor_controller' if control_flags else None,
                    'repress_count_raw':repress if control_flags else None,'is_repressed':repress>0 if control_flags else None,
                    'out_of_control_type':OUT_OF_CONTROL_TYPES[forced_type] if control_flags else None,
                    'out_of_control_entries':forced_count if control_flags else None},
                'all_mechanical_control_states_complete':False})
            if mask and not control_flags:raise ValueError('Mechanics without a verified controller')
            used+=n*EFFECT;continue
        records=[]
        for j in range(n):
            at=arena+offset+j*EFFECT
            if vision:
                viewer,cached,previous,gate,fow,marker=struct.unpack_from('<I4BQ',data,at)
                layers=struct.unpack_from('<8b',data,at+16)
                observed=struct.unpack_from('<Q',data,at+24)[0]
                effective,relation=data[at+32:at+34]
                matched,viewer_kind,helper,forced,blocked=data[at+34:at+39]
                expected=1 if not gate or viewer==camp else cached&1 if relation==0 else 255
                if vision_v2:
                    expected_kind=0 if j<n-2 else 1 if j==n-2 else 2
                    expected_viewer=j+1 if expected_kind==0 else 41 if expected_kind==1 else 0
                    expected=1 if not gate or viewer==camp or viewer_kind==1 or matched==1 else 255 if matched==255 else cached&1
                    if viewer_kind==2 and expected!=1:
                        expected=255 if matched==255 else 1 if forced else 0 if blocked else helper
                    if (not 3<=n<=42 or viewer_kind!=expected_kind or viewer!=expected_viewer or
                        matched not in (0,1,255) or relation==0 and matched!=(255 if viewer_kind==1 else 0) or
                        viewer_kind==1 and matched!=255 or helper not in ((0,1,255) if viewer_kind==2 else (0,)) or
                        forced>1 or blocked>1 or viewer_kind!=2 and (forced or blocked) or
                        viewer_kind and (cached or previous or marker or any(layers)) or any(data[at+39:at+64])):
                        raise ValueError('Invalid extended visibility rule evidence')
                if (not vision_v2 and (n>40 or viewer!=j+1 or any(data[at+34:at+64])) or
                    gate>1 or fow>1 or effective not in (0,1,255) or
                    relation not in (0,1,255) or effective!=expected or not start<=observed<=end):
                    raise ValueError('Invalid native camp visibility record')
                records.append({'viewer_camp':viewer,'cached_visible_raw':cached,'previous_visible_raw':previous,
                    'visibility_gate_active':bool(gate),'global_fow_enabled':bool(fow),
                    'force_visible_marker_raw':marker,'layer_counts_raw':list(layers),
                    'force_visible_from_marker':bool(fow and marker),
                    'positive_layers':[bool(fow and x>0) for x in layers],
                    'visible_for_camp':bool(effective) if effective!=255 else None,
                    'disguise_relation_active':bool(relation) if relation!=255 else None,
                    'observed_guest_ns':observed})
                if vision_v2:
                    records[-1].update(viewer_kind=('camp','observer','neutral')[viewer_kind],
                        disguise_pair_present=bool(matched) if matched!=255 else None,
                        neutral_helper_visible=bool(helper) if viewer_kind==2 and helper!=255 else None,
                        neutral_scene_geometry_included=(True if vision_v3 else None) if viewer_kind==2 else None,
                        neutral_any_force_marker=bool(forced) if viewer_kind==2 else None,
                        neutral_any_positive_layer_1_or_2=bool(blocked) if viewer_kind==2 else None)
                continue
            ident,instance,layers,list_index,began,duration,flags,observed,action_seq,state,custom,growth,clock=struct.unpack_from('<iIiIQiIQIIiII',data,at)
            effect_type,subtype,control_type,reserved=data[at+60:at+64]
            if (not 1<=ident<=(0x7fffffff if handle_rule_verified else 9999999) or not 0<=layers<=1000000 or list_index>3 or flags&~(3 if extended else 1) or
                state&0xff000000 or not start<=observed<=end or reserved or
                flags&2 and (effect_type>4 or subtype>20 or control_type>3) or
                not flags&2 and any(data[at+60:at+64]) or not flags&1 and (duration or action_seq)):
                raise ValueError('Invalid Core effect record')
            remaining=native_buff_remaining_ms(began,duration,clock) if flags&1 else None
            records.append({'config_id':ident,'instance_id':instance,'layers':layers,'source_list':LISTS[list_index],
                'start_tick_ms':began,'actual_action_duration_ms':duration if flags&1 else None,
                'remaining_ms':remaining,'timer_source':'BuffSkill_GetRemainingDuration' if flags&1 else None,
                'countdown_ms':remaining if flags&1 and 0<=duration<0x3fffffff else None,
                'countdown_kind':('finite' if 0<=duration<0x3fffffff else 'sentinel_or_long_duration') if flags&1 else None,
                'active_holder_record':list_index==0,
                'timer_read_tick_ms':clock,'observed_guest_ns':observed,'action_sequence':action_seq if flags&1 else None,
                'state_flags_raw':state,'custom_duration_raw':custom,'growth_type_raw':growth,
                'effect_type':EFFECT_TYPES[effect_type] if flags&2 else None,
                'effect_subtype_raw':subtype if flags&2 else None,
                'control_effect_type':CONTROL_TYPES[control_type] if flags&2 else None,
                'configuration_categories_verified':bool(flags&2),
                'native_configuration':native_effect_configuration(ident,effect_type,subtype,control_type,cache=configuration_cache) if flags&2 else None,
                'excluded_from_native_GetBuffIDs':bool(state&0xff0000),
                'scope':'native_BuffHolderComponent','client_displayed':None})
        used+=n*EFFECT
        if vision:
            if vision_v2 and mask:
                common=(records[0]['visibility_gate_active'],records[0]['global_fow_enabled'],records[0]['disguise_relation_active'])
                if any((r['visibility_gate_active'],r['global_fow_enabled'],r['disguise_relation_active'])!=common for r in records):
                    raise ValueError('Inconsistent visibility context')
                neutral=records[-1]
                if (neutral['neutral_any_force_marker']!=any(r['force_visible_from_marker'] for r in records[:-2]) or
                    neutral['neutral_any_positive_layer_1_or_2']!=any(r['positive_layers'][1] or r['positive_layers'][2] for r in records[:-2])):
                    raise ValueError('Invalid neutral aggregate evidence')
            actors.append({'id':token,'game_object_id':object_id or None,'core_sequence':serial,'config_id':config,
                'actor_type_raw':kind,'camp':camp,'status':STATUS[status],
                'observed_guest_ns':when if mask else None,'camp_visibility':records if mask else None,
                'ordinary_camp_rules_resolved':bool(mask) and all(r['visible_for_camp'] is not None for r in (records[:-2] if vision_v2 else records)),
                'neutral_viewer_rule_resolved':bool(mask) and vision_v2 and records[-1]['visible_for_camp'] is not None,
                'scene_geometry_in_neutral_helper':(True if vision_v3 else None) if mask else None,
                'full_visibility_rules_complete':False})
            continue
        main_list=[r for r in records if r['source_list']==LISTS[0]]
        if resolved_handles and mask and len(main_list)+total_actor-n>actor_limit:
            raise ValueError('Resolved active handle count exceeds native list bound')
        control_complete=bool(mask) and extended and all(r['configuration_categories_verified'] for r in main_list)
        actors.append({'id':token,'game_object_id':object_id or None,'core_sequence':serial,'config_id':config,
            'actor_type_raw':kind,'camp':camp,'status':STATUS[status],'native_lists_read_mask':lists,
            'observed_guest_ns':when if mask else None,'effects':records if mask else None,
            'effects_complete_for_four_holder_lists':bool(mask),'all_Core_effect_mechanisms_complete':False,
            'control_buff_categories_complete':control_complete,
            'has_hard_control_buff':any(r['control_effect_type']=='hard' for r in main_list) if control_complete else None,
            'has_soft_control_buff':any(r['control_effect_type']=='soft' for r in main_list) if control_complete else None,
            'all_mechanical_control_states_complete':False})
        actors[-1]['native_controller']={
            'verified':bool(control_flags),
            'source':'global_fallback' if control_flags&2 else 'actor_controller' if control_flags else None,
            'repress_count_raw':repress if control_flags else None,
            'is_repressed':repress>0 if control_flags else None,
            'out_of_control_type':OUT_OF_CONTROL_TYPES[forced_type] if control_flags else None,
            'out_of_control_type_raw':forced_type if control_flags else None,
            'out_of_control_entries':forced_count if control_flags else None,
            'all_mechanical_control_states_complete':False}
        if resolved_handles:
            actors[-1].update(holder_entries_raw=total_actor,
                resolved_effect_records=n if mask else None,
                invalid_active_handles_omitted=total_actor-n if mask else None,
                active_handle_skip_rule_verified=bool(handle_rule_verified),
                invalid_handles_are_empty_effects=False)
    if arena+used!=len(data):raise ValueError('Unreferenced Core effect data')
    return {'protocol':'HKE4' if resolved_handles else 'HKM5' if mechanics_v5 else 'HKM4' if mechanics_v4 else 'HKM3' if mechanics_v3 else 'HKM2' if mechanics_v2 else 'HKM1' if mechanics else 'HKE3' if control else 'HKV3' if vision_v3 else 'HKV2' if vision_v2 else 'HKV1' if vision else 'HKE2' if extended else 'HKE1','scene_geometry_in_neutral_helper':vision_v3,'session_id':session,'sequence':sequence,'collector_start_guest_ns':start,
        'collector_end_guest_ns':end,'collector_ms':(end-start)/1e6,'core_logic_tick_ms':tick if clock_status==0 else None,
        'core_clock_status':STATUS[clock_status],'actors':actors,'full_original_coverage':False}


def pull_on_socket(sock,version=1,send_request=True,*,configuration_cache=None):
    if version not in (1,2,3,4,5,6,7,8,9,10,11,12):raise ValueError('Unsupported Core request version')
    def exact(n):
        if n==0:return b''
        first=sock.recv(n)
        if not first:raise ConnectionError('Core collector disconnected')
        if len(first)==n:return first
        data=bytearray(first)
        while len(data)<n:
            block=sock.recv(n-len(data))
            if not block:raise ConnectionError('Core collector disconnected')
            data.extend(block)
        return bytes(data)
    if send_request:sock.sendall({1:b'CORE',2:b'COR2',3:b'CVIS',4:b'CVI2',5:b'COR3',6:b'MECH',7:b'MEC2',8:b'MEC3',9:b'MEC4',10:b'CVI3',11:b'MEC5',12:b'COR4'}[version])
    header=exact(HEADER);raw=header+exact(frame_size(header)-HEADER);frame=decode_frame(raw,configuration_cache=configuration_cache)
    if frame['protocol']!={1:'HKE1',2:'HKE2',3:'HKV1',4:'HKV2',5:'HKE3',6:'HKM1',7:'HKM2',8:'HKM3',9:'HKM4',10:'HKV3',11:'HKM5',12:'HKE4'}[version]:
        raise ValueError('Core response protocol does not match the requested channel')
    return frame,raw


class CoreClient:
    def __init__(self,host='127.0.0.1',port=18768,timeout=3,version=1):
        if version not in (1,2,3,4,5,6,7,8,9,10,11,12):raise ValueError('Unsupported Core request version')
        self.version=version
        self.socket=socket.create_connection((host,port),timeout=timeout)
        self.socket.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    def pull(self):return pull_on_socket(self.socket,self.version)
    def close(self):self.socket.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
