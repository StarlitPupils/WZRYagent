"""Measure archived shadow forecasts without opening a collector or input device."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.neural_shadow import Shadow
import torch


def summary(values):
    ordered=sorted(values)
    def percentile(q):
        index=(len(ordered)-1)*q;lower=int(index);upper=min(lower+1,len(ordered)-1)
        return ordered[lower]+(ordered[upper]-ordered[lower])*(index-lower)
    return dict(samples=len(values),min_ms=min(values),median_ms=statistics.median(values),
        p95_ms=percentile(.95),p99_ms=percentile(.99),max_ms=max(values))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--training',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--repeats',type=int,default=20)
    args=parser.parse_args()
    if not 5<=args.repeats<=200:parser.error('repeats must be 5..200')
    torch.set_num_threads(1);shadow=Shadow(args.device)
    if args.device=='cuda':torch.cuda.reset_peak_memory_stats()
    timings=[];network=[];forecasts=[];first=None
    for i in range(args.repeats+1):
        started=time.perf_counter();result=shadow.step(args.source,args.training,allow_closed=True)
        elapsed=(time.perf_counter()-started)*1000
        if not result.get('forecasts') or result['status']!='archive_forecast_verification':
            raise ValueError(f'No archived forecasts: {result["status"]}')
        if i==0:first=dict(step_ms=elapsed,inference_ms=result['inference_ms'])
        else:
            timings.append(elapsed);network.append(result['inference_ms'])
            forecasts.append([(x['actor_identity'],x['direction_class']) for x in result['forecasts']])
    report=dict(schema='archived-observer-inference-benchmark-v1',checked_unix_s=time.time(),
        source=str(args.source.resolve()),training=str(args.training.resolve()),
        checkpoint_sha256=shadow.sha,device=str(shadow.device),torch_version=torch.__version__,
        forecasts_per_batch=len(result['forecasts']),cold=first,warm_network=summary(network),
        warm_archive_step=summary(timings),raw_warm_network_ms=network,raw_warm_archive_step_ms=timings,
        repeated_forecasts_identical=all(x==forecasts[0] for x in forecasts),
        source_sequence=result['source_sequence'],match_id=result['match_id'],
        controls_device=False,opens_collector_connection=False,independent_quality_evaluation=False,
        live_end_to_end_latency_verified=False,
        measurement_scope='Fixed archived ten-player input; archive step includes enrichment and tensor preparation; neither metric includes collection or ADB input.',
        last_forecast=result)
    if args.device=='cuda':report.update(gpu_name=torch.cuda.get_device_name(),
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())
    save(args.output,report)
    print(json.dumps({k:report[k] for k in ('device','forecasts_per_batch','cold','warm_network','warm_archive_step','repeated_forecasts_identical')}))


if __name__=='__main__':main()
