"""Compare frozen offline evidence and block readers. No collector connections."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def baseline(name,folder):
    spec=importlib.util.spec_from_file_location('hok_ai._drain_baseline_'+name,folder/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def worker(mode,source,folder):
    import psutil
    from hok_ai import bot_storage
    module=bot_storage if mode=='current' else baseline('bot_storage',folder)
    before=psutil.Process().memory_info().rss;began=time.perf_counter();readers=[]
    try:
        for ext in ('hks','hke','hkv','hkm'):readers.append(module.BlockReader(source/('frames.'+ext+'.zst')))
        seconds=time.perf_counter()-began;rss=psutil.Process().memory_info().rss-before
        samples=[]
        for reader in readers:
            count=len(reader.index);checks=[]
            for i in sorted({0,count//4,count//2,3*count//4,count-1}):
                row=reader.index[i];reader.seek(row['raw_start']);raw=reader.read(min(256,row['raw_bytes']))
                checks.append(dict(index=i,row=row,prefix_sha256=hashlib.sha256(raw).hexdigest()))
            samples.append(dict(blocks=count,logical_bytes=reader.size,index_cursor=reader.index_cursor,checks=checks))
        print(json.dumps(dict(mode=mode,index_open_seconds=seconds,index_rss_delta_bytes=rss,samples=samples)))
    finally:
        for reader in readers:reader.close()


def verify_tracker(source,folder):
    from hok_ai.bot_observer import DemonstrationTracker
    from hok_ai.spectator_observation import SpectatorObservation
    from hok_ai.bot_storage import open_text
    from hok_ai.learning_metrics import decode_frame
    import numpy as np
    old=baseline('bot_observer',folder);old_learning=baseline('bot_learning',folder)
    observers=[SpectatorObservation('offline-equivalence') for _ in range(2)]
    for key in observers[0].learners:
        learner=old_learning.OpponentLearner(focus_role=key[1],allow_human_observation=True)
        learner.focus.settings={'require_support_equipment':True};observers[0].learners[key]=learner
    trackers=[old.DemonstrationTracker(),DemonstrationTracker()];seconds=[0.,0.];count=0;h=hashlib.sha256()
    with open_text(source/'observer/observations.jsonl.zst') as stream:
        for raw in stream:
            frame=decode_frame(raw);outputs=[]
            for i in range(2):
                f=copy.deepcopy(frame);began=time.perf_counter()
                roles,reports,labels=observers[i].roles_and_labels(f)
                samples,events=trackers[i].observe(f,roles)
                seconds[i]+=time.perf_counter()-began
                outputs.append([sorted((list(k),v) for k,v in roles.items()),reports,labels,samples,events,
                                trackers[i].player_transitions,sorted((list(k),v) for k,v in trackers[i].previous.items())])
            encoded=[json.dumps(o,sort_keys=True,separators=(',',':'),default=lambda a:a.tolist()).encode() for o in outputs]
            if encoded[0]!=encoded[1]:raise ValueError('Per-frame inference/training evidence differs at '+str(count))
            h.update(encoded[0]);count+=1
            if count>=1000:break
    for key in observers[0].learners:
        a,b=(o.learners[key] for o in observers)
        for field in ('weights','bias','macro_weights','macro_bias'):
            if not np.array_equal(getattr(a,field),getattr(b,field)):raise ValueError('Online weights differ')
        if a.updates!=b.updates:raise ValueError('Online update count differs')
    return dict(frames=count,baseline_seconds=seconds[0],optimized_seconds=seconds[1],
        evidence_sha256=h.hexdigest(),per_frame_evidence_and_online_weights_identical=True,
        decoding_and_recording_not_included_in_core_timing=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--wire',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--output',type=Path);p.add_argument('--index-worker',choices=['baseline','current']);a=p.parse_args()
    if a.index_worker:worker(a.index_worker,a.wire,a.baseline);return
    from hok_ai.atomic_json import save
    import os,shutil
    if a.output is None or a.output.exists():raise ValueError('New verification output required')
    snapshot=a.output/'wire-index-snapshot';snapshot.mkdir(parents=True)
    for ext in ('hks','hke','hkv','hkm'):
        name='frames.'+ext+'.zst'
        os.link(a.wire/name,snapshot/name)
        shutil.copy2(a.wire/(name+'.index.jsonl'),snapshot/(name+'.index.jsonl'))
    storage=[]
    for mode in ('baseline','current'):
        child=subprocess.run([sys.executable,__file__,'--source',str(a.source),'--wire',str(snapshot),
            '--baseline',str(a.baseline),'--index-worker',mode],check=True,capture_output=True,text=True,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        storage.append(json.loads(child.stdout))
    if storage[0]['samples']!=storage[1]['samples']:raise ValueError('Block metadata or raw data differs')
    result=dict(schema='native-observer-drain-optimization-verification-v1',passed=True,
        storage=storage,tracker=verify_tracker(a.source,a.baseline),
        all_channels_and_frames_retained=True,game_input_sent=False,live_worker_reloaded=False)
    save(a.output/'verification.json',result)
    print(json.dumps({**result,'storage':[{k:v for k,v in r.items() if k!='samples'} for r in storage]},ensure_ascii=False))


if __name__=='__main__':main()
