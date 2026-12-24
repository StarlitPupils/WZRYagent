"""Measure committed capture cadence and payload coverage without a collector client."""
import argparse,json,statistics,sys,time
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import psutil
from hok_ai.atomic_json import save
from hok_ai.bot_storage import open_binary
from hok_ai.learning_metrics import decode_frame
from hok_ai.bot_observation import actors


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames',type=int,default=256)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not 32<=args.frames<=2048:parser.error('Frame window must be 32..2048')
    runtime=json.loads((ROOT/'.runtime/current-bot-training.json').read_text(encoding='utf-8'))
    source=Path(runtime['control']['source']);live=json.loads((source/'observer/live-status.json').read_text(encoding='utf-8'))
    candidates=[(p,json.loads(p.read_text(encoding='utf-8'))) for p in sorted((source/'observer/matches').glob('*/manifest.json'))]
    choices=[(p,m) for p,m in candidates if m['records']>=args.frames]
    if not choices:raise ValueError('Waiting for enough committed match frames')
    path,manifest=choices[-1]
    indices=[json.loads(line) for line in (path.parent/'index.jsonl').read_text(encoding='utf-8').splitlines()[:manifest['records']]][-args.frames:]
    counts=Counter();times=[];ticks=[];wire_bytes=Counter();observed_players=0;capture_ms=[];speeds=Counter();native_ticks=[]
    with open_binary(source/'observer/observations.jsonl.zst') as stream:
        for index in indices:
            a,b=index['offsets']['observations'];stream.seek(a);frame=decode_frame(stream.read(b-a))
            if frame['sequence']!=index['source_sequence']:raise ValueError('Committed frame sequence mismatch')
            times.append(frame['bundle_request_start_perf_ns']);ticks.append((frame.get('match_clock') or {}).get('logic_tick_ms'))
            speeds[str((frame.get('match_clock') or {}).get('frame_speed'))]+=1
            native_ticks.append((frame.get('native_mechanics_observation') or {}).get('core_logic_tick_ms'))
            counts['spectator_learning_ready_frames']+=bool((frame.get('spectator_observation') or {}).get('learning_ready'))
            capture_ms.append((frame['host_receive_perf_ns']-times[-1])/1e6)
            heroes=[a for a in actors(frame) if a['kind']=='heroes'];observed_players+=len(heroes)
            counts['ten_player_frames']+=len(heroes)==10
            for hero in heroes:
                counts['positions']+=hero.get('position_raw') is not None
                counts['health']+=hero.get('hp') is not None and hero.get('max_hp') is not None
                counts['seven_skill_slots']+={0,1,2,3,5,6,7}.issubset(s['core_slot'] for s in hero.get('client_skills') or [] if s)
            for key in ('hks','hke','hkv','hkm'):
                a,b=index['offsets'][key];wire_bytes[key]+=b-a
    span=(times[-1]-times[0])/1e9;intervals=[(b-a)/1e6 for a,b in zip(times,times[1:])]
    process=psutil.Process(runtime['control']['pid'])
    result={'schema':'native-spectator-capture-rate-verification-v1','checked_unix_s':time.time(),
        'source':str(source),'manifest':str(path),'frames':len(indices),'window_host_seconds':span,
        'measured_capture_hz':(len(indices)-1)/span,'interval_p50_ms':statistics.median(intervals),
        'interval_p95_ms':sorted(intervals)[__import__('math').ceil(.95*len(intervals))-1],
        'request_to_hks_receive_median_ms':statistics.median(capture_ms),
        'observed_players':observed_players,'field_counts':dict(counts),'original_wire_bytes':dict(wire_bytes),
        'reported_frame_speed_counts':dict(speeds),
        'received_game_seconds_per_host_second':((native_ticks[-1]-native_ticks[0])/1000/span
            if type(native_ticks[0]) is int and type(native_ticks[-1]) is int else None),
        'logic_advances':sum(b>a for a,b in zip(ticks,ticks[1:]) if a is not None and b is not None),
        'logic_repeats':sum(b==a for a,b in zip(ticks,ticks[1:]) if a is not None and b is not None),
        'capture_private_mib':process.memory_info().private/1048576,'capture_rss_mib':process.memory_info().rss/1048576,
        'live_status':{k:live.get(k) for k in ('status','capture_gaps','input_dispatches','target_capture_hz','capture_cadence','consistency_audit')},
        'raw_archives_changed':False,'no_collector_connection_opened':True,'hard_realtime_guarantee':False}
    args.output.parent.mkdir(parents=True,exist_ok=True);save(args.output,result)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
