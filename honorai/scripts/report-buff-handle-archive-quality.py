"""Inspect a committed raw frontier without reading target memory or changing gates."""
import argparse,collections,hashlib,json,struct,sys,zlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.bot_storage import open_binary
from hok_ai.core_stream import frame_size,decode_frame
from hok_ai.buff_catalog import ReadOnlyConfigurationCache

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epoch',type=int);a=p.parse_args()
    if a.epoch is not None and a.epoch<1:raise ValueError('Positive recording epoch required')
    rows=[];frontier=0;index_digest=hashlib.sha256()
    with (a.source/'index.jsonl').open('rb') as f:
        for line in f:
            if not line.endswith(b'\n'):break
            index_digest.update(line);rows.append(json.loads(line));frontier=f.tell()
    if a.epoch is not None:rows=[r for r in rows if r.get('recording_epoch')==a.epoch]
    states=collections.Counter();omitted=collections.Counter();bad_frames=0;missing_frames=0;guard_frames=0;streaks={};long_runs=[];long_ended=[];scope=None;previous_tick=None
    large_ids=collections.Counter();large_first={};max_records=0;max_example=None;examples=[];cache=ReadOnlyConfigurationCache()
    with open_binary(a.source/'frames.hke.zst') as stream:
        for row in rows:
            start,end=row['offsets']['hke'];stream.seek(start);raw=stream.read(end-start)
            if raw[:4]!=b'HKE4' or len(raw)!=frame_size(raw[:96]):raise ValueError('Expected complete HKE4 packet')
            crc=zlib.crc32(raw[:12]);crc=zlib.crc32(bytes(4),crc);crc=zlib.crc32(memoryview(raw)[16:],crc)&0xffffffff
            if crc!=struct.unpack_from('<I',raw,12)[0]:raise ValueError('Packet CRC mismatch')
            session,sequence=struct.unpack_from('<QQ',raw,16);tick,clock,actors=struct.unpack_from('<III',raw,48)
            current=(session,row.get('recording_epoch'));guard=struct.unpack_from('<I',raw,80)[0];guard_frames+=guard==1
            if current!=scope or clock!=0 or previous_tick is not None and tick<previous_tick:
                for key,value in streaks.items():
                    if value['last_tick']-value['first_tick']>=1000:long_ended.append(dict(identity=key,**value))
                streaks={}
            scope=current;previous_tick=tick;players=[];any_bad=False;used=0;interesting=False
            arena=96+actors*64
            for i in range(actors):
                at=96+i*64;object_id,serial,config,kind,camp,mask=struct.unpack_from('<IIIiiI',raw,at+8)
                n,total,status,complete=struct.unpack_from('<HHII',raw,at+44)
                offset=struct.unpack_from('<I',raw,at+40)[0]
                if status not in (0,1,2,4,5) or mask not in (0,1) or n>(512 if guard else 128) or n>total or mask and (status or complete!=15 or total-n>(512 if guard else 128) or total>n and not guard) or not mask and n:
                    raise ValueError('Invalid effects actor summary')
                if offset!=used or arena+offset+n*64>len(raw):raise ValueError('Invalid effects arena offset')
                used+=n*64
                if kind!=0 or camp not in (1,2):continue
                identity=(object_id,serial,config,camp);players.append(identity);states[str(status)]+=1
                omitted[str(total-n) if mask else 'unknown']+=1
                any_bad|=status!=0 or not mask
                if status==0 and mask:
                    if n>max_records:
                        max_records=n;max_example=dict(identity=identity,records=n,tick_ms=tick,sequence=sequence,run_row=row['run_row']);interesting|=n>128
                    for j in range(n):
                        ident=struct.unpack_from('<i',raw,arena+offset+j*64)[0]
                        if not 1<=ident<=(0x7fffffff if guard else 9999999):raise ValueError('Invalid exported effect identity')
                        if ident>9999999:
                            large_ids[str(ident)]+=1
                            if str(ident) not in large_first:
                                large_first[str(ident)]=dict(identity=identity,tick_ms=tick,sequence=sequence,run_row=row['run_row']);interesting=True
                    old=streaks.pop(identity,None)
                    if old and old['last_tick']-old['first_tick']>=1000:long_ended.append(dict(identity=identity,**old))
                elif clock==0:
                    old=streaks.setdefault(identity,dict(first_tick=tick,last_tick=tick,first_sequence=sequence,last_sequence=sequence,frames=0,epoch=row.get('recording_epoch')))
                    old.update(last_tick=tick,last_sequence=sequence,frames=old['frames']+1)
            missing_frames+=len(players)!=10
            bad_frames+=any_bad
            if arena+used!=len(raw):raise ValueError('Unreferenced effects bytes')
            if interesting and len(examples)<16:
                decoded=decode_frame(raw,configuration_cache=cache)
                examples.append(dict(run_row=row['run_row'],tick_ms=tick,sequence=sequence,raw_sha256=hashlib.sha256(raw).hexdigest(),
                    full_payload_decode_passed=True,players=[dict(identity=[x[k] for k in ('game_object_id','core_sequence','config_id','camp')],
                    status=x['status'],resolved_records=x['resolved_effect_records'],
                    large_ids=[dict(id=b['config_id'],instance=b['instance_id'],source_list=b['source_list'],
                        configuration_categories_verified=b['configuration_categories_verified'],excluded_from_native_GetBuffIDs=b['excluded_from_native_GetBuffIDs'])
                        for b in x['effects'] or [] if b['config_id']>9999999])
                    for x in decoded['actors'] if x['actor_type_raw']==0 and x['camp'] in (1,2)]))
            for identity in list(streaks):
                if identity not in players:
                    old=streaks.pop(identity)
                    if old['last_tick']-old['first_tick']>=1000:long_ended.append(dict(identity=identity,**old))
            prolonged=[key for key,value in streaks.items() if tick-value['first_tick']>=1000]
            if len(prolonged)>=3 and len(long_runs)<100:long_runs.append(dict(tick=tick,sequence=sequence,identities=prolonged,epoch=row.get('recording_epoch')))
    for identity,value in streaks.items():
        if value['last_tick']-value['first_tick']>=1000:long_ended.append(dict(identity=identity,**value))
    result=dict(schema='committed-hke4-quality-v1',source=str(a.source.resolve()),committed_frames=len(rows),index_frontier_bytes=frontier,
        index_prefix_sha256=index_digest.hexdigest(),actor_status_counts=dict(states),invalid_handle_counts=dict(omitted),
        frames_with_unreadable_players=bad_frames,frames_with_missing_player_identities=missing_frames,
        native_rule_verified_frames=guard_frames,unreadable_runs_at_least_1000_game_ms=long_ended,
        three_players_prolonged_failure_examples=long_runs,sample_limit=100,raw_packet_crc_and_actor_summaries_checked=True,
        full_effect_payload_semantics_revalidated=False,controls_device=False,changes_training_eligibility=False)
    result.update(max_resolved_records_per_player=max_records,max_records_example=max_example,
        large_id_record_observations=dict(large_ids),large_id_first_observations=large_first,
        selected_full_payload_checks=examples,large_record_counts_are_observations_not_unique_buffs=True)
    result['recording_epoch_filter']=a.epoch
    if len(rows)>1:
        duration=(rows[-1]['request_start_perf_ns']-rows[0]['request_start_perf_ns'])/1e9
        rtt=sorted((r['bundle_receive_perf_ns']-r['request_start_perf_ns'])/1e6 for r in rows)
        result.update(observed_wall_seconds=duration,observed_capture_hz=(len(rows)-1)/duration if duration else None,
            capture_request_to_bundle_ms=dict(median=rtt[len(rtt)//2],p95=rtt[int((len(rtt)-1)*.95)],maximum=rtt[-1]))
    save(a.output,result);print(json.dumps({k:v for k,v in result.items() if k not in ('unreadable_runs_at_least_1000_game_ms','three_players_prolonged_failure_examples')}))
    print(json.dumps(dict(prolonged_player_runs=len(long_ended),three_player_prolonged_examples=len(long_runs))))

if __name__=='__main__':main()
