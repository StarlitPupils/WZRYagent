"""CPU data-staging benchmark on the same real rows; no second GPU worker."""
import argparse,json,sys,time,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from hok_ai.atomic_json import save
from hok_ai.bot_storage import open_text
from hok_ai.compact_samples import compact_row
from hok_ai.bot_observer_training import tensor_batch,make_windows,add_motion_history
from hok_ai.bot_skill_effects import enrich_samples
from hok_ai.bot_learning import MACROS
from hok_ai.prepared_training import PreparedSamples


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);rows=[]
    with open_text(a.source) as stream:
        for line in stream:
            rows.append(compact_row(json.loads(line)))
            if len(rows)>=4096:break
    rows=add_motion_history(enrich_samples(rows,[]));windows=make_windows(rows,compact=True);device=torch.device('cpu')
    prepared=PreparedSamples(rows,windows,device,MACROS);order=np.random.default_rng(123).permutation(len(windows));timings={}
    for name,data in (('original',rows),('prepared',prepared)):
        elapsed=[]
        for i in range(25):
            indices=order[i*128:(i+1)*128]
            if not len(indices):continue
            start=time.perf_counter_ns();batch=tensor_batch(data,windows,indices,device);elapsed.append((time.perf_counter_ns()-start)/1e6)
            if name=='prepared':
                original=tensor_batch(rows,windows,indices,device)
                for x,y in zip(batch,original):assert torch.equal(x,y)
        timings[name]={'batches':len(elapsed),'median_ms':statistics.median(elapsed),'p95_ms':sorted(elapsed)[int(.95*(len(elapsed)-1))]}
    report={'timings':timings,'speedup_median':timings['original']['median_ms']/timings['prepared']['median_ms'],
        'preparation':prepared.report,'all_tensors_bit_exact':True,'rows':len(rows),'device':'cpu',
        'second_gpu_training_worker_started':False,'actual_cuda_training_speedup_verified':False}
    a.output.parent.mkdir(parents=True,exist_ok=True);save(a.output,report);print(json.dumps(report))


if __name__=='__main__':main()
