"""Measure committed acquisition cadence and decoded quality without a game connection."""
import argparse,json,statistics,sys,time
from collections import Counter,deque
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.wire_capture import ArchiveGameClient
from hok_ai.atomic_json import save
from hok_ai.bot_observation import actors

def main():
    p=argparse.ArgumentParser();p.add_argument('--frames',type=int,default=512);a=p.parse_args()
    r=json.loads((ROOT/'.runtime/current-bot-training.json').read_text(encoding='utf-8'))
    source=Path(r['high_rate_acquisition']['source']);rows=deque(maxlen=a.frames)
    with (source/'index.jsonl').open(encoding='utf-8') as index:
        for line in index:
            if line.endswith('\n'):rows.append(json.loads(line))
    counts=Counter();speeds=Counter();ticks=[];times=[];durations=[];bytes_by_channel=Counter()
    with ArchiveGameClient(source,viewport=(1600,900)) as client:
        client.socket.index=(source/'index.jsonl').open(encoding='utf-8')
        # Skip only the index, never materialize previous payloads.
        for _ in range(rows[0]['run_row']):client.socket.index.readline()
        for row in rows:
            frame,raws=client.pull_with_core(5,include_vision=True,vision_version=5,bundle=True,include_mechanics=True,mechanics_version=11)
            if client.socket.row['run_row']!=row['run_row']:raise ValueError('Archive cursor mismatch')
            clock=frame.get('match_clock') or {};heroes=[x for x in actors(frame) if x['kind']=='heroes']
            counts['ten_player_frames']+=len(heroes)==10
            counts['backend_error_frames']+=any(x.get('position_read_status') for x in frame['entities'] if x['kind']=='heroes')
            counts['managed_changed_during_read_frames']+=frame.get('managed_backend_status')=='changed_during_read'
            counts['positions_available']+=sum(x.get('position_raw') is not None for x in frame['entities'] if x['kind']=='heroes')
            speeds[str(clock.get('frame_speed'))]+=1
            tick=clock.get('logic_tick_ms')
            if tick is not None:ticks.append(tick);times.append(row['request_start_perf_ns'])
            durations.append((row['bundle_receive_perf_ns']-row['request_start_perf_ns'])/1e6)
            for c,(b,e) in row['offsets'].items():bytes_by_channel[c]+=e-b
    starts=[x['request_start_perf_ns'] for x in rows];span=(starts[-1]-starts[0])/1e9
    intervals=[(b-a)/1e6 for a,b in zip(starts,starts[1:])];actual=(len(rows)-1)/span
    analysis=json.loads((Path(r['control']['source'])/'observer/live-status.json').read_text(encoding='utf-8'))
    result={'source':str(source),'frames':len(rows),'host_seconds':span,'actual_capture_hz':actual,'target_hz':r['high_rate_acquisition']['target_hz'],
        'first_run_row':rows[0]['run_row'],'last_run_row':rows[-1]['run_row'],
        'interval_p50_ms':statistics.median(intervals),'interval_p95_ms':sorted(intervals)[int(.95*(len(intervals)-1))],
        'request_to_four_channels_p50_ms':statistics.median(durations),'frame_speed_counts':dict(speeds),
        'received_game_seconds_per_host_second':(ticks[-1]-ticks[0])*1e6/(times[-1]-times[0]) if len(ticks)>1 else None,
        'quality':dict(counts),'wire_bytes_by_channel':dict(bytes_by_channel),'analysis_queue_delay_ms':analysis.get('analysis_queue_delay_ms'),
        'all_frames_ten_player':counts['ten_player_frames']==len(rows),'stable_80hz_verified':False,
        'no_game_socket_opened':True,'input_dispatches':0,'checked_unix_s':time.time()}
    out=Path(r['high_rate_acquisition']['evidence'])/('live-acceptance-'+time.strftime('%H%M%S')+'.json');save(out,result);print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
