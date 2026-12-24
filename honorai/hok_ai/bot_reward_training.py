"""Native reward replay and offline advantage-weighted behavior cloning.

Rule-controller trajectories are off-policy: they are never labelled PPO rollouts.
Candidates remain shadow-only until an independent game evaluation is available.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
from itertools import zip_longest
import json
import math
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .bot_observation import FEATURE_DIM,FEATURE_SCHEMA,actors,identity,features
from .bot_outcome_credit import attach_outcome,validate_credit
from .bot_reward import ACTIONS,NativeReward
from .torch_device import training_device,device_report,synchronize
from .bot_rich_features import rich_features,validate_vector,SCHEMA as RICH_SCHEMA,DIM as RICH_DIM
from .bot_replay_view import replay_journals
from .bot_jungle_tactics import combat_opportunity
from .bot_tower_guard import TowerGuard

ROOT=Path(__file__).resolve().parents[1]
MODEL_SCHEMA='native-reward-actor-value-v2-utility9'
RICH_MODEL_SCHEMA='native-reward-actor-value-v3-rich128'


class NativeActorValue(nn.Module):
    def __init__(self,action_count=None,*,feature_dim=FEATURE_DIM):
        super().__init__()
        self.role=nn.Embedding(5,8)
        self.encoder=nn.Sequential(nn.Linear(feature_dim+8,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU())
        self.action=nn.Linear(128,action_count or len(ACTIONS));self.direction=nn.Linear(128,16);self.value=nn.Linear(128,1)
        nn.init.zeros_(self.value.weight);nn.init.zeros_(self.value.bias)

    def forward(self,x,roles):
        z=self.encoder(torch.cat((x,self.role(roles)),dim=-1))
        return self.action(z),self.direction(z),self.value(z).squeeze(-1)


def replay_agent(source,binding,reward_config,output,*,team_writer=None):
    path=source/binding['slot_id'];compressed=path/'observations.jsonl.gz'
    journal=compressed if compressed.exists() else path/'observations.jsonl'
    opener=gzip.open if journal.suffix=='.gz' else open
    reward=NativeReward(reward_config);rows=[];previous=None;matched=0;episode=0;last_clock=None;credited=0
    seed=path/'reward-replay-seed.json'
    if seed.exists():
        previous=json.loads(seed.read_text(encoding='utf-8'))
        if previous['frame']['sequence']!=previous['label']['source_sequence'] or not isinstance(previous['dispatch'],dict):
            raise ValueError('Invalid match replay predecessor')
        if team_writer is not None:team_writer.seed(previous['frame'],previous['label'],previous['dispatch'])
    with replay_journals(path,decoded_frames=True) as (frames,operations,_),output.open('x',encoding='utf-8') as target:
        for frame_line,op_line in zip_longest(frames,operations):
            if frame_line is None or op_line is None:raise ValueError('Observation/operation count mismatch')
            from .observation_views import NativeFrame
            frame=NativeFrame(frame_line);operation=json.loads(op_line)
            if team_writer is not None:team_writer.observe(frame,operation)
            if operation.get('capture_reset'):previous=None
            clock=frame.get('match_clock')
            if clock:
                current=(frame['session_id'],clock['source_identity'],clock['logic_tick_ms'])
                if last_clock and (current[:2]!=last_clock[:2] or current[2]<last_clock[2]):episode+=1
                last_clock=current
            if frame['sequence']!=operation['label']['source_sequence']:raise ValueError('Action source mismatch')
            active=operation.get('learning_active',True)
            row={'type':'transition','source_sequence':frame['sequence'],
                 **reward.transition(previous,frame,active=active)}
            if row['valid']:
                row.update(role_id=binding['role_id'],agent=binding['slot_id'],source_run=str(source),dataset_episode_index=episode)
                old_own=next(e for e in actors(previous['frame']) if identity(e)==tuple(row['actor_identity']))
                new_own=next(e for e in actors(frame) if identity(e)==tuple(row['actor_identity']))
                row.update(policy_feature_schema=RICH_SCHEMA,rich_features=rich_features(previous['frame'],old_own).tolist(),
                           rich_next_features=rich_features(frame,new_own).tolist())
                if binding['role_id']==1:
                    towers=TowerGuard(binding.get('tower_guard'));towers.observe(previous['frame'],old_own)
                    row['engagement_teacher']=combat_opportunity(previous['frame'],old_own,towers,binding.get('jungle_tactics'))['teacher']
                rows.append(row)
            target.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            previous={'frame':frame,'label':operation['label'],'dispatch':operation['dispatch']} if active else None
    live=path/'rewards.jsonl'
    live_available=live.exists() or (path/'rewards.jsonl.zst').exists() or (path/'replay-reference.json').exists()
    if live_available:
        with replay_journals(path) as (_,_,a),output.open(encoding='utf-8') as b:
            transitions=(json.loads(s) for s in a)
            transitions=(r for r in transitions if r.get('type')=='transition')
            for actual,line in zip_longest(transitions,b):
                if actual is None or line is None:raise ValueError('Live reward count mismatch')
                rebuilt=json.loads(line)
                for key,value in actual.items():
                    if rebuilt.get(key)!=value:raise ValueError('Live reward replay differs: '+key)
                matched+=1
        with replay_journals(path) as (_,_,a),output.open('a',encoding='utf-8') as target:
            for line in a:
                actual=json.loads(line)
                if actual.get('type')!='outcome':continue
                rebuilt={'type':'outcome',**reward.terminal(actual.get('episode'))}
                if rebuilt!=actual:raise ValueError('Terminal reward replay differs')
                if team_writer is not None:team_writer.set_outcome(rebuilt)
                target.write(json.dumps(rebuilt,ensure_ascii=False,allow_nan=False)+'\n')
                credited+=int(attach_outcome(rows,rebuilt,reward_config['maximum_gap_ms']))
    if credited:
        key=lambda row:(row['session_id'],row['clock_source'],row['from_sequence'],row['to_sequence'])
        annotated={key(row):row['outcome_target'] for row in rows if 'outcome_target' in row}
        lines=[json.loads(s) for s in output.read_text(encoding='utf-8').splitlines()]
        for row in lines:
            if row.get('type')=='transition' and row.get('valid') and key(row) in annotated:
                row['outcome_target']=annotated[key(row)]
        output.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in lines),encoding='utf-8')
    return rows,{'agent':binding['slot_id'],**reward.report(),'live_reward_rows_exact_match':matched if live_available else None,
                'verified_outcome_targets':credited,
                'boundary_predecessor_loaded':seed.exists()}


def cached_streams(directory):
    """Reuse hashed reward exports; preserve original stream boundaries and identities."""
    directory=Path(directory).resolve()
    manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    expected={Path(row['path']).name:row for row in manifest['files']
              if re.fullmatch(r'rewards-\d+-[\w-]+\.jsonl',Path(row['path']).name)}
    if not expected:raise ValueError('Cache has no hashed native reward exports')
    streams=[];provenance=[]
    for name,row in sorted(expected.items()):
        path=directory/name;digest=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
        if digest.hexdigest()!=row['sha256'] or path.stat().st_size!=row['bytes']:
            raise ValueError('Cached reward export hash mismatch: '+name)
        rows=[];outcome_updates=[]
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                sample=json.loads(line)
                if sample.get('type')=='outcome_credit_patch':
                    if sample.get('schema')!='native-reward-v2-role':raise ValueError('Outcome patch requires role reward schema')
                    validate_credit(sample.get('outcome_target'));outcome_updates.append(sample);continue
                if sample.get('type')!='transition' or not sample.get('valid'):continue
                for field in ('features','next_features'):
                    values=np.asarray(sample.get(field),dtype=np.float32)
                    if values.shape!=(FEATURE_DIM,) or not np.isfinite(values).all():raise ValueError('Invalid cached native features')
                if 'policy_feature_schema' in sample:
                    if sample['policy_feature_schema']!=RICH_SCHEMA:raise ValueError('Unknown expanded policy feature schema')
                    for field in ('rich_features','rich_next_features'):
                        validate_vector(sample.get(field))
                action=sample.get('action_index')
                if type(action) is not int or not 0<=action<len(ACTIONS) or ACTIONS[action]!=sample.get('action'):
                    raise ValueError('Cached native action vocabulary mismatch')
                if type(sample.get('role_id')) is not int or not 0<=sample['role_id']<5:raise ValueError('Invalid cached role')
                if not re.fullmatch(r'[a-f0-9]{64}',sample.get('config_hash','')) or not math.isfinite(sample['reward']):
                    raise ValueError('Invalid cached reward version/value')
                credit=sample.get('outcome_target')
                if credit is not None:
                    if sample.get('schema')!='native-reward-v2-role':raise ValueError('Outcome target requires role reward schema')
                    validate_credit(credit)
                rows.append(sample)
        streams.append(rows);provenance.append({'path':str(path),'sha256':row['sha256'],'samples':len(rows),
            'outcome_credit_updates':outcome_updates})
    return streams,provenance


def continuous(a,b):
    return (a['source_run'],a['agent'],a.get('dataset_episode_index'),a['session_id'],a['clock_source'],a['actor_identity'],a['to_sequence'],a['to_tick_ms'])==(
        b['source_run'],b['agent'],b.get('dataset_episode_index'),b['session_id'],b['clock_source'],b['actor_identity'],b['from_sequence'],b['from_tick_ms']) and not a['self_dead_after']


def discounted_targets(rows,model,gamma=.99):
    """Break every gap. Unknown endings use value bootstrap, never a win/loss label."""
    with torch.no_grad():
        device=next(model.parameters()).device
        _,_,next_v=model(torch.tensor([r['next_features'] for r in rows],device=device),torch.tensor([r['role_id'] for r in rows],device=device))
        next_v=next_v.cpu().numpy()
    result=np.zeros(len(rows),np.float32);tails=0
    for i in range(len(rows)-1,-1,-1):
        row=rows[i];discount=gamma**((row['to_tick_ms']-row['from_tick_ms'])/500)
        if i+1<len(rows) and continuous(row,rows[i+1]):following=float(result[i+1])
        else:following=float(next_v[i]);tails+=1
        # Death ends this local life fragment; it is not a game win/loss terminal.
        if row['self_dead_after']:following=0.
        if row.get('outcome_target'):
            credit=row['outcome_target'];following=0.
            result[i]=row['reward']+discount*gamma**(credit['gap_ms']/500)*credit['reward']
            continue
        result[i]=row['reward']+discount*following
    return result,tails


def tensors(rows,returns):
    return (torch.tensor([r['features'] for r in rows]),torch.tensor([r['role_id'] for r in rows]),
            torch.tensor([r['action_index'] for r in rows]),
            torch.tensor([r['direction_index'] if r['direction_index'] is not None else -1 for r in rows]),
            torch.from_numpy(returns))


def diagnostics(model,data):
    with torch.no_grad():
        x,roles,actions,directions,returns=data;logits,aim,value=model(x,roles)
        moving=directions>=0
        return {'action_nll':float(F.cross_entropy(logits,actions)),
                'value_huber':float(F.smooth_l1_loss(value,returns)),
                'direction_nll':float(F.cross_entropy(aim[moving],directions[moving])) if moving.any() else None,
                'samples':len(x)}


def train_candidate(streams,output,epochs=8,seed=20261019,*,device='cpu',batch_size=128):
    if type(epochs) is not int or not 1<=epochs<=100:raise ValueError('epochs outside 1..100')
    if type(batch_size) is not int or not 16<=batch_size<=65536:raise ValueError('batch_size outside 16..65536')
    selected_device=training_device(device)
    torch.set_num_threads(2);torch.manual_seed(seed);random.seed(seed)
    model=NativeActorValue().to(selected_device);train=[];validation=[]
    # Split each stream BEFORE computing future-return targets, preventing leakage.
    for rows in streams:
        if len(rows)<20:continue
        split=int(len(rows)*.8);train.extend(rows[:split]);validation.extend(rows[split:])
    if len(train)<32 or len(validation)<8:raise ValueError('Insufficient native transitions for candidate training')
    targets,tails=discounted_targets(train,model);validation_targets,validation_tails=discounted_targets(validation,model)
    fit=tuple(t.to(selected_device) for t in tensors(train,targets));check=tuple(t.to(selected_device) for t in tensors(validation,validation_targets))
    before=diagnostics(model,check);initial={k:v.detach().clone() for k,v in model.state_dict().items()}
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4);metrics=[]
    synchronize(selected_device);started=time.perf_counter()
    for epoch in range(epochs):
        for index in torch.randperm(len(train),device=selected_device).split(batch_size):
            x,roles,actions,directions,returns=(v[index] for v in fit)
            logits,aim,value=model(x,roles)
            weights=((returns-value.detach())/.5).clamp(-2.3,2.3).exp()
            actor=(F.cross_entropy(logits,actions,reduction='none')*weights).mean()
            moving=directions>=0
            direction=(F.cross_entropy(aim,directions.clamp_min(0),reduction='none')*weights*moving).sum()/moving.sum().clamp_min(1)
            critic=F.smooth_l1_loss(value,returns)
            loss=actor+direction+.5*critic
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite native training loss')
            optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
            metrics.append(loss.detach())
    synchronize(selected_device);training_s=time.perf_counter()-started
    metrics=torch.stack(metrics).cpu().tolist()
    changed={k:float(torch.linalg.vector_norm(v.detach()-initial[k])) for k,v in model.state_dict().items()}
    report={'algorithm':'offline_advantage_weighted_behavior_cloning','model_schema':MODEL_SCHEMA,'feature_schema':FEATURE_SCHEMA,
            'hardware':device_report(selected_device),'training_s':training_s,'batch_size':batch_size,
            'training_examples_per_s':len(train)*epochs/max(training_s,1e-9),
            'model_parameter_devices':sorted({str(p.device) for p in model.parameters()}),
            'optimizer_moment_devices':sorted({str(v.device) for s in optimizer.state.values() for k,v in s.items() if k in ('exp_avg','exp_avg_sq')}),
            'actions':list(ACTIONS),'train_action_counts':{a:sum(r['action']==a for r in train) for a in ACTIONS},
            'validation_action_counts':{a:sum(r['action']==a for r in validation) for a in ACTIONS},
            'train_samples':len(train),'validation_samples':len(validation),'epochs':epochs,'gradient_updates':len(metrics),
            'before_validation':before,'after_validation':diagnostics(model,check),'last_loss':metrics[-1],
            'changed_parameter_norms':changed,'parameters_changed':any(v>0 for v in changed.values()),
            'bootstrap_fragments':tails,'validation_bootstrap_fragments':validation_tails,
            'discount_per_500ms':.99,'time_scaled_discount':True,'truncated_value_bootstrap':'initial_zero_value_head',
            'split':'per_stream_chronological_80_20_before_return_calculation',
            'independent_match_evaluation':False,'win_rate_improvement_verified':False,
            'deployment_approved':False,'deployment':'shadow_only','ppo_on_policy_data':False,
            'terminal_outcome_credit_assigned':any(r.get('outcome_target') for rows in streams for r in rows),'seed':seed}
    digest=sorted({r['config_hash'] for rows in streams for r in rows})
    torch.save({'schema':MODEL_SCHEMA,'feature_schema':FEATURE_SCHEMA,'actions':list(ACTIONS),'model':model.state_dict(),
                'optimizer':optimizer.state_dict(),'reward_config_hashes':digest,'report':report},output/'candidate.pt')
    report['checkpoint_sha256']=hashlib.sha256((output/'candidate.pt').read_bytes()).hexdigest()
    (output/'training-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return report


class NativeShadow:
    def __init__(self,path):
        torch.set_num_threads(2)
        saved=torch.load(path,map_location='cpu',weights_only=True)
        rich=saved.get('schema')==RICH_MODEL_SCHEMA
        self.feature_schema=RICH_SCHEMA if rich else FEATURE_SCHEMA
        self.feature_dim=RICH_DIM if rich else FEATURE_DIM
        if saved.get('schema') not in (MODEL_SCHEMA,'native-reward-actor-value-v1',RICH_MODEL_SCHEMA) or saved.get('feature_schema')!=self.feature_schema:raise ValueError('Native candidate schema mismatch')
        self.actions=tuple(saved.get('actions',ACTIONS[:6] if saved['schema']=='native-reward-actor-value-v1' else ACTIONS))
        if self.actions not in (ACTIONS,ACTIONS[:6]):raise ValueError('Unknown native action vocabulary')
        self.model=NativeActorValue(len(self.actions),feature_dim=self.feature_dim);self.model.load_state_dict(saved['model']);self.model.eval()
        if not all(torch.isfinite(v).all() for v in self.model.state_dict().values()):raise ValueError('Nonfinite native candidate')
        self.reward_hashes=saved['reward_config_hashes']

    def predict(self,vector,role):
        if len(vector)!=self.feature_dim:raise ValueError('Native candidate input dimension differs from its feature schema')
        with torch.no_grad():
            logits,direction,value=self.model(torch.tensor([vector]),torch.tensor([role]))
            p=logits.softmax(-1)[0];action=int(p.argmax())
            return {'action':self.actions[action],'action_probability':float(p[action]),'direction_index':int(direction.argmax()),
                    'state_value':float(value[0]),'shadow_only':True,'controls_device':False,'confidence_calibrated':False}

    def predict_frame(self,frame,own,role):
        vector=rich_features(frame,own) if self.feature_schema==RICH_SCHEMA else features(frame,own)
        return self.predict(vector.tolist(),role)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    inputs=p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--source',type=Path,action='append')
    inputs.add_argument('--data-cache',type=Path,help='Earlier training directory with hashed reward exports')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--training-config',type=Path,default=ROOT/'configs/native_training.json')
    p.add_argument('--device',choices=('cuda','cpu','auto'));p.add_argument('--batch-size',type=int)
    p.add_argument('--replay-only',action='store_true',help='Validate reward journals without fitting a candidate')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    source_dir=args.output/'source';source_dir.mkdir()
    for name in ('bot_reward.py','bot_role_reward.py','bot_outcome_credit.py','bot_reward_training.py','bot_observation.py','bot_rich_features.py','torch_device.py'):
        (source_dir/name).write_bytes((ROOT/'hok_ai'/name).read_bytes())
    setup=json.loads(args.training_config.read_text(encoding='utf-8'))
    (args.output/'training-config.json').write_text(json.dumps(setup,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if args.data_cache:
        if args.replay_only:raise ValueError('Replay verification requires original observations, not a training cache')
        streams,provenance=cached_streams(args.data_cache)
        (args.output/'cache-provenance.json').write_text(json.dumps({'cache':str(args.data_cache.resolve()),'files':provenance},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        training=train_candidate(streams,args.output,args.epochs,device=args.device or setup['device'],batch_size=args.batch_size or setup['batch_size'])
        print(json.dumps({k:training[k] for k in ('hardware','train_samples','validation_samples','gradient_updates','training_s','parameters_changed','deployment')},ensure_ascii=False,indent=2));return
    config=json.loads((ROOT/'configs/native_reward.json').read_text(encoding='utf-8'))
    streams=[];reports=[];manifest=[]
    for i,source in enumerate(args.source):
        bindings=json.loads((source/'config.json').read_text(encoding='utf-8'))['agents']
        for binding in bindings:
            if not binding.get('enabled'):continue
            # For new archives their original reward configuration is authoritative.
            archived=source/binding['slot_id']/'reward-config.json'
            reward_config=json.loads(archived.read_text(encoding='utf-8')) if archived.exists() else config
            rows,report=replay_agent(source,binding,reward_config,args.output/f'rewards-{i}-{binding["slot_id"]}.jsonl')
            streams.append(rows);reports.append({'source':str(source),**report})
            directory=source/binding['slot_id']
            for item in (directory/'observations.jsonl.gz',directory/'observations.jsonl',directory/'operations.jsonl',
                         args.output/f'rewards-{i}-{binding["slot_id"]}.jsonl'):
                if not item.exists():continue
                digest=hashlib.sha256()
                with item.open('rb') as stream:
                    for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
                manifest.append({'path':str(item.resolve()),'bytes':item.stat().st_size,'sha256':digest.hexdigest()})
    (args.output/'manifest.json').write_text(json.dumps({'files':manifest,'torch':str(torch.__version__),
        'sources':[str(p.resolve()) for p in args.source]},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (args.output/'reward-report.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if args.replay_only:
        print(json.dumps({'reward_replay_verified':True,'agents':reports},ensure_ascii=False,indent=2));return
    training=train_candidate(streams,args.output,args.epochs,device=args.device or setup['device'],batch_size=args.batch_size or setup['batch_size'])
    print(json.dumps({k:training[k] for k in ('algorithm','train_samples','validation_samples','gradient_updates','parameters_changed','before_validation','after_validation','deployment')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
