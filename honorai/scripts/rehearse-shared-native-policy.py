"""Run the shared actor on independent recorded client streams, without device I/O."""
import argparse
from collections import Counter
from contextlib import ExitStack, closing
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.bot_cooperative import CooperativeActorCritic, MODEL_SCHEMA
from hok_ai.bot_observation import context, identity
from hok_ai.bot_reward import ACTIONS
from hok_ai.bot_rich_features import DIM, rich_features
from hok_ai.bot_storage import open_binary
from hok_ai.bot_team import HEROES, MACROS, ROLES
from hok_ai.bot_team_data import digest_file
from hok_ai.learning_metrics import decode_frame
from hok_ai.observation_views import NativeFrame
from hok_ai.position_health import assess_positions
from hok_ai.torch_device import device_report, synchronize, training_device


def frames(directory, limit):
    index=directory/'matches/000001/index.jsonl'
    with index.open(encoding='utf-8') as rows, open_binary(directory/'observations.jsonl.zst') as observations:
        for _, line in zip(range(limit),rows):
            row=json.loads(line)
            start,end=row['offsets']['observations']
            observations.seek(start)
            raw=observations.read(end-start)
            if len(raw)!=end-start:
                raise ValueError('Incomplete committed observation')
            frame=NativeFrame(decode_frame(raw))
            if frame['sequence']!=row['source_sequence']:
                raise ValueError('Index and observation sequence differ')
            yield row,frame


@torch.inference_mode()
def rehearse(model, device, source, limit):
    continuity=[None]*5
    counts={slot:Counter() for slot in ROLES}
    state=None
    timings=[]
    with ExitStack() as opened:
        streams=[opened.enter_context(closing(frames(source/slot,limit))) for slot in ROLES]
        for batch in zip(*streams,strict=True):
            local=np.zeros((1,1,5,DIM),np.float32)
            present=np.zeros((1,1,5),bool)
            reset=np.ones(5,bool)
            for role,(row,frame) in enumerate(batch):
                stats=counts[ROLES[role]]
                stats['source_frames']+=1
                health=assess_positions(frame,{'enabled':True})
                own,problem=context(frame,HEROES[role])
                if health['blocked'] or problem:
                    stats['skipped:'+ (health['status'] if health['blocked'] else problem)]+=1
                    continuity[role]=None
                    continue
                clock=frame['match_clock']
                scope=(frame['session_id'],clock['source_identity'],identity(own))
                tick=clock['logic_tick_ms']
                prior=continuity[role]
                reset[role]=not (prior and prior[0]==scope and 0<tick-prior[1]<=2000 and row['run_row']==prior[2]+1)
                continuity[role]=(scope,tick,row['run_row'])
                stats['memory_resets']+=int(reset[role])
                local[0,0,role]=rich_features(frame,own)
                present[0,0,role]=True
            started=time.perf_counter_ns()
            if state is not None:
                state=state.masked_fill(torch.from_numpy(reset).to(device)[None,:,None],0)
            result=model.actor_sequence(torch.from_numpy(local).to(device),torch.from_numpy(present).to(device),state)
            picks=torch.stack([result[key].argmax(-1) for key in ('action','direction','macro')]).cpu().numpy()[:,0,0,:]
            timings.append((time.perf_counter_ns()-started)/1e6)
            state=result['state']
            for role,slot in enumerate(ROLES):
                if present[0,0,role]:
                    action,_,macro=picks[:,role]
                    counts[slot].update({'predictions':1,'action:'+ACTIONS[action]:1,'macro:'+MACROS[macro]:1})
    if not timings or any(row['predictions']==0 for row in counts.values()):
        raise ValueError('Need usable archived observations for all five roles')
    return {'slots':{key:dict(value) for key,value in counts.items()},'batches':len(timings),
            'actor_batch_p50_ms':float(np.median(timings[5:] or timings)),
            'actor_batch_p95_ms':float(np.percentile(timings[5:] or timings,95))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--sha256',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--limit',type=int,default=64)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    if not 8<=args.limit<=512:
        parser.error('--limit must be in [8, 512]')
    if args.output.exists():
        parser.error('--output must be a new path')
    digest=digest_file(args.checkpoint)
    if digest!=args.sha256:
        raise ValueError('Checkpoint digest mismatch')
    torch.set_num_threads(2)
    device=training_device(args.device)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if checkpoint['schema']!=MODEL_SCHEMA or digest_file(args.checkpoint)!=digest:
        raise ValueError('Unexpected checkpoint schema or digest changed during load')
    model=CooperativeActorCritic()
    model.load_state_dict(checkpoint['model'],strict=True)
    model=model.to(device).eval()
    synchronize(device)
    report=rehearse(model,device,args.source,args.limit)
    report.update(schema='shared-native-actor-rehearsal-v1',checkpoint=str(args.checkpoint.resolve()),
                  checkpoint_sha256=digest,source=str(args.source.resolve()),
                  hardware=device_report(device),weight_copies=1,independent_recurrent_slots=5,
                  critic_used_for_inference=False,commands_sent=0,behavior_policy_rollout=False,
                  independent_match_evaluation=False,absolute_coordinate_accuracy_verified=False,
                  logits_decoded_without_runtime_action_mask=True,gradient_updates=0,
                  timing_scope='local feature array transfer, actor, argmax and return to host',
                  batching_scope='independent archived streams; not joined as a synchronized match')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    save(args.output,report)
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    main()
