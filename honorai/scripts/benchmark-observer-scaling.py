"""Bounded synthetic CUDA capacity probe; not a gameplay/strength evaluation."""
import argparse
import gc
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hok_ai.runtime_threads import configure_cpu_threads
configure_cpu_threads(training=True)
import torch
from hok_ai.bot_observer_training import create_policy
from hok_ai.observer_networks import PROFILES
from hok_ai.atomic_json import save


def probe(architecture, precision, batch_size=128):
    torch.manual_seed(1); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model = create_policy(architecture=architecture).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
    def data(n):
        return (torch.randn(n,16,144,device='cuda'),
                torch.tensor([[0,166]],device='cuda').expand(n,-1),
                torch.randn(n,16,10,16,device='cuda'),
                torch.ones(n,16,10,dtype=torch.bool,device='cuda'))
    batch = data(batch_size); steps = []
    for i in range(7):
        torch.cuda.synchronize(); started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=precision=='bf16'):
            out = model(*batch); loss = sum(t.float().square().mean() for t in out)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step(); torch.cuda.synchronize()
        if i>=2: steps.append(time.perf_counter()-started)
    model.eval(); single=data(1); latencies=[]
    with torch.no_grad():
        for i in range(25):
            torch.cuda.synchronize(); started=time.perf_counter()
            model(*single); torch.cuda.synchronize()
            if i>=5:latencies.append(1000*(time.perf_counter()-started))
    report=dict(architecture=architecture,precision=precision,batch_size=batch_size,
        parameters=sum(p.numel() for p in model.parameters()),
        synthetic_train_windows_per_s=batch_size/statistics.median(steps),
        inference_single_window_fp32_median_ms=statistics.median(latencies),
        inference_single_window_fp32_max_ms=max(latencies),
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
        finite_backward=True, synthetic_only=True, end_to_end_control_latency_measured=False)
    del optimizer,model,batch,single,out,loss;gc.collect();torch.cuda.empty_cache()
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    results=[]
    for arch in ('legacy',*PROFILES):
        for precision in ('fp32','bf16'):
            try: result=probe(arch,precision)
            except (RuntimeError,torch.OutOfMemoryError) as exc:
                result=dict(architecture=arch,precision=precision,error=str(exc),synthetic_only=True)
                gc.collect();torch.cuda.empty_cache()
            results.append(result)
            save(a.output,dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,results=results))
            print(json.dumps(result),flush=True)


if __name__=='__main__':main()
