"""Sample committed five-instance archives; no device access or training writes."""
import argparse,hashlib,json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.bot_storage import open_binary
from hok_ai.learning_metrics import decode_frame
from hok_ai.position_health import assess_positions


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True);reports=[]
    with (args.output/'samples.jsonl').open('x',encoding='utf-8') as evidence:
        for slot in ('clash','jungle','mid','farm','roam'):
            source=args.source/slot;index=source/'matches/000001/index.jsonl';raw_index=index.read_bytes()
            rows=[json.loads(line) for line in raw_index.splitlines()];chosen=sorted({round(i*(len(rows)-1)/127) for i in range(128)})
            counts=Counter();first_bad=None;first_backend=None;last_good=None;partial=0;sample_hash=hashlib.sha256();reasons=Counter()
            with open_binary(source/'observations.jsonl.zst') as stream:
                for n in chosen:
                    a,b=rows[n]['offsets']['observations'];stream.seek(a);raw=stream.read(b-a)
                    if len(raw)!=b-a:raise ValueError('Committed archive is truncated')
                    sample_hash.update(raw);frame=decode_frame(raw);health=assess_positions(frame,{'enabled':True})
                    counts[health['status']]+=1
                    reasons.update({i['reason'] for i in health['issues']})
                    row=dict(slot=slot,index_row=n,source_sequence=frame['sequence'],game_time_s=frame.get('match_clock_seconds'),health=health)
                    evidence.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
                    if health['status']=='blocked_incomplete_positions':
                        if first_bad is None:first_bad={k:row[k] for k in ('index_row','source_sequence','game_time_s')}
                        if first_backend is None and any(a['reason']=='backend_unverified_or_changed' for c in health['camps'].values() for a in c['unavailable']):
                            first_backend={k:row[k] for k in ('index_row','source_sequence','game_time_s')}
                        partial+=int(any(c['readable']>0 for c in health['camps'].values()))
                    elif health['status']=='complete_not_accuracy_verified' and first_bad is None:last_good={k:row[k] for k in ('index_row','source_sequence','game_time_s')}
            reports.append(dict(slot=slot,match_index_rows=len(rows),sampled_frames=len(chosen),status_counts=dict(counts),
                index_sha256=hashlib.sha256(raw_index).hexdigest(),sampled_raw_sha256=sample_hash.hexdigest(),
                first_sampled_failure=first_bad,last_sampled_complete_before_failure=last_good,partial_coordinate_failure_samples=partial))
            reports[-1].update(first_sampled_backend_failure=first_backend,sampled_frame_failure_reasons=dict(reasons))
            print(json.dumps(reports[-1],ensure_ascii=False),flush=True)
    save(args.output/'historical-audit.json',dict(schema='historical-coordinate-blocker-audit-v1',source=str(args.source),reports=reports,
        sampled_frames=sum(r['sampled_frames'] for r in reports),sampling='128 evenly spaced committed match frames per instance',
        counts_are_sampled_not_full_match_totals=True,absolute_accuracy_verified=False,raw_archives_changed=False,device_inputs=0))

if __name__=='__main__':main()
