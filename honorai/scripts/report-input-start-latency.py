"""Report committed per-hero input-start samples, without opening a collector."""
import argparse,json,math,sys,time
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.bot_storage import open_binary


def stats(values):
    values=sorted(values)
    return {'samples':len(values),'p50_ms':values[math.ceil(.5*len(values))-1] if values else None,
        'p95_ms':values[math.ceil(.95*len(values))-1] if values else None,
        'p99_ms':values[math.ceil(.99*len(values))-1] if values else None,
        'max_ms':max(values) if values else None,'over_or_equal_150ms':sum(v>=150 for v in values)}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    runtime=json.loads((ROOT/'.runtime/current-bot-training.json').read_text(encoding='utf-8'))
    source=Path(runtime['control']['source']);config=json.loads((source/'config.json').read_text(encoding='utf-8'))
    bindings=[('observer',config['observer_binding'])] if 'observer_binding' in config else [(a['slot_id'],a) for a in config['agents']]
    heroes={};breaches=[]
    for folder,binding in bindings:
        directory=source/folder;path=directory/'operations.jsonl.zst'
        if not path.exists():continue
        groups=defaultdict(lambda:{'start':[],'completion':[],'unknown_start_samples':0})
        audit_sequences=set()
        for report in (directory/'consistency-audits').glob('*/report.json'):
            audit_sequences.add(json.loads(report.read_text(encoding='utf-8')).get('sequence'))
        with open_binary(path) as stream:
            for index in sorted((directory/'matches').glob('*/index.jsonl')):
                for raw_index in index.read_bytes().splitlines(keepends=True):
                    if not raw_index.endswith(b'\n'):continue
                    entry=json.loads(raw_index);offset=entry.get('offsets',{}).get('operations')
                    if not offset:continue
                    a,b=offset;stream.seek(a);raw=stream.read(b-a)
                    if not raw:continue
                    row=json.loads(raw);label=row.get('label') or {};dispatch=row.get('dispatch',row)
                    if label.get('operation') in (None,'NOOP') or dispatch.get('executed') is not True:continue
                    pipeline=row.get('pipeline_latency') or {};group=groups[label['operation']]
                    start=pipeline.get('request_to_input_start_upper_bound_ms');completion=pipeline.get('request_to_ack_ms')
                    if start is None:group['unknown_start_samples']+=1
                    else:
                        group['start'].append(start)
                        if start>=150:
                            sequence=label.get('source_sequence',row.get('source_sequence'))
                            breaches.append({'hero_id':binding['hero_id'],'vm_index':binding.get('vm_index'),'operation':label['operation'],
                                'source_sequence':sequence,'start_ms':start,'same_frame_has_audit':sequence in audit_sequences,
                                'timing':pipeline,'dispatch_timing_ms':dispatch.get('timing_ms'),
                                'pointer_worker_first_command':any(e.get('sequence')==1 for e in dispatch.get('pointer_events') or [])})
                    if completion is not None:group['completion'].append(completion)
        heroes[folder]={'hero_id':binding['hero_id'],'vm_index':binding.get('vm_index'),
            'operations':{op:{'input_start':stats(g['start']),'completion':stats(g['completion']),
                'unknown_or_held_start_samples':g['unknown_start_samples']} for op,g in groups.items()}}
    report={'target_ms':150,'target_endpoint':'guest_pre_input_command_boundary_notification_received',
        'source':str(source),'checked_unix_s':time.time(),'heroes':heroes,'breaches':breaches,
        'all_five_instances_verified':False,'actual_motion_event_start_verified':False,
        'gesture_duration_excluded_from_start_target':True,'old_unknown_timings_not_estimated':True,
        'sampling':'all_newline_committed_operation_index_entries_in_current_source'}
    args.output.parent.mkdir(parents=True,exist_ok=True);save(args.output,report)
    print(json.dumps({k:v for k,v in report.items() if k!='breaches'},ensure_ascii=False))


if __name__=='__main__':main()
