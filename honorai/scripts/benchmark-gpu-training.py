"""Compare synchronized CPU/GPU forward/backward updates; synthetic batches only."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch.nn import functional as F
from hok_ai.bot_reward_training import NativeActorValue
from hok_ai.models import SharedPolicy
from hok_ai.env import MiniArena
from hok_ai.features import batch_observations
from hok_ai.torch_device import training_device,synchronize,device_report


def bench(kind,size,device,iterations):
    torch.manual_seed(20261019)
    if kind=='native':
        model=NativeActorValue().to(device)
        x=torch.randn(size,32,device=device);role=torch.arange(size,device=device)%5
        target=torch.arange(size,device=device)%9
        def loss():
            a,d,v=model(x,role)
            return F.cross_entropy(a,target)+F.cross_entropy(d,target%16)+.5*F.smooth_l1_loss(v,torch.ones_like(v))
    else:
        env=MiniArena();env.reset();original=batch_observations(env.observations(),device)
        batch={k:v.repeat((size//5+1,)+(1,)*(v.ndim-1))[:size] for k,v in original.items()}
        model=SharedPolicy(256).to(device);hidden=model.initial_state(size)
        # Fix synthetic action labels outside timed updates so CPU/GPU do the same work.
        with torch.no_grad():chosen=model(batch,hidden,deterministic=True)[0]
        def loss():
            _,logp,entropy,value,_=model(batch,hidden,actions=chosen)
            return -logp.mean()+.5*value.square().mean()-.01*entropy.mean()
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    def step():
        optimizer.zero_grad(set_to_none=True);result=loss();result.backward();optimizer.step()
    for _ in range(5):step()
    synchronize(device);samples=[]
    for _ in range(iterations):
        start=time.perf_counter();step();synchronize(device);samples.append((time.perf_counter()-start)*1000)
    result={'kind':kind,'batch_size':size,'device':str(device),'iterations':iterations,
            'median_step_ms':float(np.median(samples)),'p95_step_ms':float(np.percentile(samples,95)),
            'examples_per_s':size/(sum(samples)/len(samples)/1000),
            'parameters':sum(p.numel() for p in model.parameters())}
    del model,optimizer;gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--iterations',type=int,default=15)
    args=p.parse_args()
    if not 3<=args.iterations<=100:raise ValueError('iterations outside 3..100')
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(2);gpu=training_device('cuda');results=[]
    for kind,sizes in (('native',(128,1024,16384)),('shared_policy',(5,128))):
        for size in sizes:
            pair=[]
            for device in (torch.device('cpu'),gpu):
                row=bench(kind,size,device,args.iterations);results.append(row);pair.append(row)
            print(json.dumps({'kind':kind,'batch_size':size,'cpu_ms':pair[0]['median_step_ms'],
                              'gpu_ms':pair[1]['median_step_ms'],'gpu_speedup':pair[0]['median_step_ms']/pair[1]['median_step_ms']}),flush=True)
    report={'hardware':device_report(gpu),'results':results,
            'scope':'synthetic forward/backward optimizer steps; excludes capture, replay decoding, environment simulation and input dispatch',
            'cpu_threads':2,'emulators_running_during_measurement':True,'mixed_precision':False}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
