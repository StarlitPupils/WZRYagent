"""Inspect committed replay trajectories without connecting to the collector."""
import argparse,json,sys,time
from collections import Counter,deque
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.bot_storage import open_binary
from hok_ai.learning_metrics import decode_frame
from hok_ai.position_motion_audit import PositionMotionAudit
try:
    import orjson
    loads=orjson.loads
except ImportError:loads=json.loads


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--frames',type=int,default=5000);p.add_argument('--small-diameter-raw',type=float,default=1000.)
    p.add_argument('--last-row',type=int,help='Reproduce a previously committed audit frontier')
    args=p.parse_args();agent=args.source/'observer';selected=deque(maxlen=args.frames)
    for path in sorted((agent/'matches').glob('*/index.jsonl')):
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                if line.endswith('\n'):
                    row=loads(line)
                    if args.last_row is None or row['run_row']<=args.last_row:selected.append(row)
    audit=PositionMotionAudit(small_diameter_raw=args.small_diameter_raw);counts=Counter();first=None;last=None
    with open_binary(agent/'observations.jsonl.zst') as stream:
        for index in selected:
            begin,end=index['offsets']['observations'];stream.seek(begin);raw=stream.read(end-begin)
            if len(raw)!=end-begin or not raw.endswith(b'\n'):raise ValueError('Indexed frame not committed')
            frame=decode_frame(raw);audit.check(frame);heroes=[a for a in frame['entities'] if a.get('kind')=='heroes']
            counts['backend_error_frames']+=any(a.get('position_read_status')=='backend_unverified_or_changed' for a in heroes)
            counts['missing_position_frames']+=len(heroes)!=10 or any(a.get('position_raw') is None for a in heroes)
            keys=[tuple(a.get(k) for k in ('game_object_id','managed_core_sequence','presentation_config_id','camp')) for a in heroes]
            counts['missing_identity_frames']+=len(set(keys))!=10 or any(None in key for key in keys)
            point={'host_ns':frame['host_receive_perf_ns'],'tick_ms':(frame.get('match_clock') or {}).get('logic_tick_ms'),
                'wire_tick_ms':((frame.get('spectator_observation') or {}).get('wire_state',{}).get('match_clock') or {}).get('logic_tick_ms'),
                'run_row':index['run_row']}
            if first is None:first=point
            last=point
    operations=Counter();event_counts=Counter();transitions=Counter();actual_inputs=0
    if selected:
        for name,filename in (('events','events'),('operations','operations'),('player_transitions','player-transitions')):
            with open_binary(agent/(filename+'.jsonl.zst')) as stream:
                stream.seek(selected[0]['offsets'][name][0]);end=selected[-1]['offsets'][name][1]
                while stream.tell()<end:
                    raw=stream.readline()
                    if not raw or not raw.endswith(b'\n') or stream.tell()>end:raise ValueError('Uncommitted auxiliary journal')
                    row=loads(raw);actual_inputs+=row.get('actual_input_observed') is True
                    if name=='events':event_counts[row.get('type','unknown')]+=1
                    elif name=='operations':operations['rows']+=1;operations['executed']+=row.get('executed') is True
                    else:
                        transitions['rows']+=1;transitions['with_direction_proxy']+=row.get('direction_proxy') is not None
    report={**audit.report(),'source':str(args.source.resolve()),'checked_unix_s':time.time(),
        'first':first,'last':last,'quality':dict(counts),'events':dict(event_counts),
        'host_duration_s':(last['host_ns']-first['host_ns'])/1e9 if first else 0,
        'player_transitions':dict(transitions),'controller_operations':dict(operations),'actual_input_observed_rows':actual_inputs}
    save(args.output,report)
    print(json.dumps({k:report[k] for k in ('frames','advancing_frames','quality','three_same_camp_confined_windows',
        'maximum_simultaneously_confined_by_camp','events','player_transitions','controller_operations')},ensure_ascii=False))
    print(json.dumps(report['players'],ensure_ascii=False))

if __name__=='__main__':main()
