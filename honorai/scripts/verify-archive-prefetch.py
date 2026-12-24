"""Bounded full-pipeline disk replay; compare all wires and training journals."""
import argparse
from contextlib import ExitStack
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prefetch',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--skill-evidence-cache',action='store_true')
    p.add_argument('--overlap-compression',action='store_true')
    a=p.parse_args()
    if a.output.exists():raise ValueError('New output required')
    from unittest.mock import patch
    import numpy as np
    import psutil
    from hok_ai.atomic_json import save
    from hok_ai.bot_observer import run
    from hok_ai.bot_storage import open_binary,open_text
    from hok_ai.wire_capture import ArchiveGameClient
    try:
        from orjson import loads
    except ImportError:loads=json.loads
    config=json.loads((a.reference/'config.json').read_text(encoding='utf-8'))
    limit=json.loads((a.reference/'summary.json').read_text(encoding='utf-8'))['frames']
    if not 1<=limit<=2000 or not config.get('offline_performance_probe') or config.get('execute_control'):
        raise ValueError('Bounded read-only performance reference required')
    config['archive_prefetch']=a.prefetch;config['readonly_skill_evidence_cache']=a.skill_evidence_cache
    config['overlap_observation_compression']=a.overlap_compression
    original=ArchiveGameClient.pull_with_core;state={'frames':0,'first_ready':None}
    def bounded(self,*args,**kwargs):
        if state['frames']>=limit:raise EOFError('Bounded offline performance probe')
        result=original(self,*args,**kwargs);state['frames']+=1
        if state['first_ready'] is None:state['first_ready']=time.perf_counter()
        return result
    began=time.perf_counter()
    with patch.object(ArchiveGameClient,'pull_with_core',bounded),patch('hok_ai.bot_observer.windows_notice'),patch('hok_ai.bot_consistency_audit.windows_notice'):
        run(config,a.output,300)
    finished=time.perf_counter();summary=json.loads((a.output/'summary.json').read_text(encoding='utf-8'))
    if summary['frames']!=limit or summary['error']:raise ValueError('Replay did not finish')
    timings=dict(full_pipeline_seconds=finished-began,including_initialization_frames_per_second=limit/(finished-began),
        steady_frames_per_second=(limit-1)/(finished-state['first_ready']))
    save(a.output/'performance.json',timings)
    def normalize(value):
        if isinstance(value,str):
            for path in (a.reference,a.output):
                if value.startswith(str(path.resolve())):return 'same-offline-source'+value[len(str(path.resolve())):]
        if isinstance(value,dict):return {k:normalize(v) for k,v in value.items()}
        if isinstance(value,list):return [normalize(v) for v in value]
        return value
    proof={}
    for name in ('demonstrations','opponent-labels','player-transitions','utility-events','events','observations'):
        count=0;digest=hashlib.sha256()
        with ExitStack() as stack:
            x,y=(stack.enter_context(open_text(folder/'observer'/(name+'.jsonl.zst'))) for folder in (a.reference,a.output))
            for first,second in zip_longest(x,y):
                if first is None or second is None:raise ValueError('Journal length differs: '+name)
                left,right=loads(first),loads(second)
                if name=='observations':
                    keys=('session_id','sequence','entities','groups','match_clock','camera_matrix_raw','game_events','spectator_observation')
                    left={k:left.get(k) for k in keys};right={k:right.get(k) for k in keys}
                else:left,right=normalize(left),normalize(right)
                if left!=right:raise ValueError('Evidence differs: '+name+' row '+str(count))
                # The archived reference line fingerprints the evidence after
                # equality checking, avoiding a second huge JSON serialization.
                digest.update(first.encode('utf-8'));count+=1
        proof[name]=dict(rows=count,sha256=digest.hexdigest())
    for ext in ('hks','hke','hkv','hkm'):
        hashes=[]
        for folder in (a.reference,a.output):
            digest=hashlib.sha256()
            with open_binary(folder/'observer'/('frames.'+ext+'.zst')) as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
            hashes.append(digest.hexdigest())
        if hashes[0]!=hashes[1]:raise ValueError('Wire differs: '+ext)
        proof[ext]=hashes[0]
    for path in (a.reference/'observer').glob('*latest-model.npz'):
        with np.load(path,allow_pickle=False) as old,np.load(a.output/'observer'/path.name,allow_pickle=False) as new:
            if old.files!=new.files or any(not np.array_equal(old[k],new[k]) for k in old.files):
                raise ValueError('Learned weights differ: '+path.name)
    report=dict(schema='native-archive-prefetch-verification-v1',passed=True,frames=limit,
        archive_prefetch_enabled=a.prefetch,
        readonly_skill_evidence_cache_enabled=a.skill_evidence_cache,
        overlap_observation_compression_enabled=a.overlap_compression,
        timings=timings,evidence=proof,all_training_journals_game_fields_and_wires_identical=True,
        online_weights_identical=True,live_load_verified=False,game_input_sent=False,
        peak_process_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',None))
    save(a.output/'prefetch-verification.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='evidence'},ensure_ascii=False))


if __name__=='__main__':main()
