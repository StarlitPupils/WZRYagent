"""Verify identical full evidence with bulk recording moved after the input marker."""
import argparse
from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.bot_recording import FrameEvidence,save
from hok_ai.bot_storage import open_binary,open_text
from hok_ai.training_resources import lower_training_priority


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    lower_training_priority();agent=a.source/'jungle'
    index=json.loads((agent/'matches/000001/index.jsonl').read_text(encoding='utf-8').splitlines()[30])
    raw={}
    for key,name in [('observations','observations.jsonl'),*[(k,'frames.'+k) for k in ('hks','hke','hkv','hkm')]]:
        with open_binary(agent/name) as stream:
            start,end=index['offsets'][key];stream.seek(start);raw[key]=stream.read(end-start)
    frame=json.loads(raw['observations']);wires=tuple(raw[k] for k in ('hks','hke','hkv','hkm'))
    results={};canonical=(json.dumps(frame,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode('utf-8')*5
    for name,deferred in (('before_input',False),('after_input',True)):
        elapsed=[];record_ms=[]
        with open_text(a.output/(name+'.jsonl.zst'),'xt') as journal:
            for repeat in range(5):
                sinks=[io.BytesIO() for _ in wires];start=time.perf_counter_ns()
                if deferred:
                    with FrameEvidence(journal,sinks,frame,wires) as evidence:
                        marker=time.perf_counter_ns()
                else:
                    with FrameEvidence(journal,sinks,frame,wires) as evidence:pass
                    marker=time.perf_counter_ns()
                elapsed.append((marker-start)/1e6);record_ms.append(evidence.record_ms)
                if [s.getvalue() for s in sinks]!=list(wires):raise ValueError('Wire bytes changed')
                journal.flush()
        with open_binary(a.output/(name+'.jsonl.zst')) as stream:actual=stream.read()
        if actual!=canonical:raise ValueError('Snapshot fields or bytes changed')
        results[name]={'pre_input_marker_ms':elapsed,'recording_ms':record_ms,
            'median_pre_input_ms':statistics.median(elapsed),'evidence_sha256':hashlib.sha256(actual).hexdigest()}
    save(a.output/'report.json',{'read_only':True,'no_device_commands':True,'no_real_input_latency_claim':True,
        'source_sequence':frame['sequence'],'snapshot_bytes':len(canonical)//5,'full_raw_and_fields_identical':True,'results':results})
    print(json.dumps({name:r['median_pre_input_ms'] for name,r in results.items()}))

if __name__=='__main__':main()
