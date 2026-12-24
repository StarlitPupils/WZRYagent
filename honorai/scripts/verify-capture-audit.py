"""Audit indexed historical snapshots against all four original channels without input."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.bot_consistency_audit import verify_bundle,confirm_reports
from hok_ai.bot_storage import open_binary
from hok_ai.bot_recording import save


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    reports=[]
    for slot in ('roam','jungle'):
        source=a.source/slot
        manifests=sorted((source/'matches').glob('*/manifest.json'))
        if not manifests:continue
        path=manifests[-1];rows=[json.loads(s) for s in (path.parent/'index.jsonl').read_text().splitlines()]
        active=[i for i,r in enumerate(rows) if r.get('game_tick_ms') is not None]
        if not active:continue
        selected=sorted(set([active[min(10,len(active)-1)],active[len(active)//2],active[max(0,len(active)-10)]]))
        with ExitStack() as stack:
            files={key:stack.enter_context(open_binary(source/name)) for key,name in
                (('observations','observations.jsonl'),('hks','frames.hks'),('hke','frames.hke'),('hkv','frames.hkv'),('hkm','frames.hkm'))}
            def read(row):
                chunks={}
                for key,s in files.items():
                    start,end=row['offsets'][key];s.seek(start);chunks[key]=s.read(end-start)
                return json.loads(chunks['observations']),tuple(chunks[k] for k in ('hks','hke','hkv','hkm'))
            for i,index in enumerate(selected):
                row=rows[index];f,raws=read(row);began=time.perf_counter()
                r=verify_bundle(f,raws)
                if r['independent_disagreements'] and index+1<len(rows) and rows[index+1].get('game_tick_ms') is not None:
                    second,raws=read(rows[index+1]);following=verify_bundle(second,raws)
                    save(a.output/f'{slot}-{i+1}-first-sample.json',r)
                    r=confirm_reports(r,following,second['match_clock']['logic_tick_ms']-f['match_clock']['logic_tick_ms'])
                r.update(agent=slot,run_row=row['run_row'],audit_elapsed_ms=(time.perf_counter()-began)*1000)
                save(a.output/f'{slot}-{i+1}.json',r)
                reports.append({k:r[k] for k in ('agent','run_row','sequence','status','errors','unknown','audit_elapsed_ms')})
    save(a.output/'summary.json',{'source':str(a.source.resolve()),'read_only':True,'checks':reports,
                                'screen_ground_truth_verified':False})
    print(json.dumps(reports,ensure_ascii=False))


if __name__=='__main__':main()
