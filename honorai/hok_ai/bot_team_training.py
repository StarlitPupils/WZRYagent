"""Memory-bounded offline CTDE training, with grouped causal replay windows."""
import copy
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F

from .bot_cooperative import CooperativeActorCritic,MODEL_SCHEMA,model_hash
from .bot_team_data import TeamDataset
from .torch_device import training_device,device_report,synchronize
from .atomic_json import save


def continuous(a,b):
    fields=('source_run','dataset_episode_index','agent','session_id','clock_source')
    return all(a[k]==b[k] for k in fields) and a['to_sequence']==b['from_sequence'] and a['to_tick_ms']==b['from_tick_ms'] and a['next_signature']==b['local_signature']


def splits(dataset,purge_ms=2000):
    groups={}
    for index,row in enumerate(dataset.metadata):
        key=(row['source_run'],row['dataset_episode_index']);groups.setdefault(key,[]).append(index)
    result={k:[] for k in ('train','validation','test')};details=[]
    for key,indices in groups.items():
        start=min(dataset.metadata[i]['from_tick_ms'] for i in indices);end=max(dataset.metadata[i]['to_tick_ms'] for i in indices)
        a=start+.6*(end-start);b=start+.8*(end-start)
        for index in indices:
            row=dataset.metadata[index]
            part='train' if row['to_tick_ms']<=a-purge_ms else 'validation' if row['from_tick_ms']>=a and row['to_tick_ms']<=b-purge_ms else 'test' if row['from_tick_ms']>=b else None
            if part:result[part].append(index)
        details.append({'source_run':key[0],'episode':key[1],'train_end_ms':a-purge_ms,'validation_start_ms':a,'validation_end_ms':b-purge_ms,'test_start_ms':b})
    if len(result['train'])<32 or min(len(result['validation']),len(result['test']))<8:raise ValueError('Insufficient cooperative time-split samples')
    return result,{'groups':details,'purge_ms':purge_ms,'independent_match_evaluation':False,'cross_client_frames_joined':False}


def windows(indices,metadata,length=8,burn_in=2):
    ordered=sorted(indices,key=lambda i:(metadata[i]['source_run'],metadata[i]['dataset_episode_index'],metadata[i]['agent'],metadata[i]['session_id'],metadata[i]['clock_source'],metadata[i]['from_sequence']))
    fragments=[]
    for index in ordered:
        if not fragments or not continuous(metadata[fragments[-1][-1]],metadata[index]):fragments.append([])
        fragments[-1].append(index)
    result=[];score=[]
    for fragment in fragments:
        for start in range(0,len(fragment),length):
            prefix=fragment[max(0,start-burn_in):start];chunk=fragment[start:start+length];pad=length+burn_in-len(prefix)-len(chunk)
            result.append(prefix+chunk+[-1]*pad);score.append([False]*len(prefix)+[True]*len(chunk)+[False]*pad)
    return np.asarray(result,np.int64).reshape(-1,length+burn_in),np.asarray(score,bool).reshape(-1,length+burn_in)


def tensor_data(data,device):return {k:torch.from_numpy(v).to(device) for k,v in data.items()}


def predictions(model,data):return model(data['local'],data['present'],data['entities'],data['entity_present'],data['entity_side'])


def returns_for_split(model,dataset,indices,device):
    """Never bootstrap from a different split, view, identity, or capture fragment."""
    values={}
    with torch.no_grad():
        for start in range(0,len(indices),128):
            chosen=indices[start:start+128];data=tensor_data(dataset.fetch(chosen),device)
            following=model.critic(data['next_entities'],data['next_entity_present'],data['next_entity_side']).cpu().tolist()
            for index,reward,terminal,value in zip(chosen,data['reward'].cpu().tolist(),data['terminal'].cpu().tolist(),following):values[index]=(reward,terminal,value)
    ordered=sorted(indices,key=lambda i:(dataset.metadata[i]['source_run'],dataset.metadata[i]['dataset_episode_index'],dataset.metadata[i]['agent'],dataset.metadata[i]['session_id'],dataset.metadata[i]['clock_source'],dataset.metadata[i]['from_sequence']))
    targets={};next_index=None
    for index in reversed(ordered):
        row=dataset.metadata[index];reward,terminal,bootstrap=values[index]
        follow=targets[next_index] if next_index is not None and continuous(row,dataset.metadata[next_index]) else bootstrap
        gamma=.99**((row['to_tick_ms']-row['from_tick_ms'])/500)
        targets[index]=reward+(0 if terminal else gamma*follow);next_index=index
    return targets


def losses(output,data,score,target):
    known=data['action_known']&data['present']&score[...,None]
    if known.any():
        nll=F.cross_entropy(output['action'][known],data['actions'][known],reduction='none')
        weights=(target-output['value'].detach()).clamp(-3,3).exp()[...,None].expand_as(known)[known]
        actor=(nll*weights).sum()/weights.sum().clamp_min(1e-8)
        plain_nll=nll.mean();accuracy=(output['action'][known].argmax(-1)==data['actions'][known]).float().mean()
    else:actor=output['action'].sum()*0;plain_nll=actor;accuracy=actor.detach()
    direction_mask=data['direction_known']&known;macro_mask=data['macro_known']&known
    direction=F.cross_entropy(output['direction'][direction_mask],data['directions'][direction_mask]) if direction_mask.any() else actor*0
    macro=F.cross_entropy(output['macro'][macro_mask],data['macros'][macro_mask]) if macro_mask.any() else actor*0
    critic=F.smooth_l1_loss(output['value'][score],target[score])
    return actor+.2*direction+.1*macro+.5*critic,{'action_nll':plain_nll,'direction_nll':direction,'macro_nll':macro,'team_value_huber':critic,'action_accuracy':accuracy},known


def evaluate(model,dataset,layout,score,targets,device,batch_size):
    model.eval();totals={};counts={};count=0;role_counts=np.zeros(5,np.int64);action_counts=np.zeros(9,np.int64)
    with torch.no_grad():
        for start in range(0,len(layout),batch_size):
            index=layout[start:start+batch_size];mask=torch.from_numpy(score[start:start+batch_size]).to(device)
            data=tensor_data(dataset.fetch(index),device);output=predictions(model,data)
            target=torch.tensor([[targets.get(int(i),0.) for i in row] for row in index],dtype=torch.float32,device=device)
            _,metric,known=losses(output,data,mask,target);weight=int(mask.sum());count+=weight
            role_counts+=known.sum((0,1)).cpu().numpy()
            action_counts+=torch.bincount(data['actions'][known],minlength=9).cpu().numpy()
            for key,value in metric.items():
                n=weight if key=='team_value_huber' else int((data['direction_known']&known).sum()) if key=='direction_nll' else int((data['macro_known']&known).sum()) if key=='macro_nll' else int(known.sum())
                totals[key]=totals.get(key,0.)+float(value)*n;counts[key]=counts.get(key,0)+n
    return {**{k:v/max(1,counts[k]) for k,v in totals.items()},'time_rows':count,'known_actions_by_role':role_counts.tolist(),'known_action_counts':action_counts.tolist()}


def fit_team(directories,output,*,device='cuda',epochs=20,batch_size=32,length=8,burn_in=2,seed=20261020,action_exclusions=None,initial_checkpoint=None):
    if not 1<=epochs<=100 or not 1<=batch_size<=256 or not 2<=length<=32 or not 0<=burn_in<=8:raise ValueError('Bounded cooperative training settings required')
    dataset=TeamDataset(directories,action_exclusions=action_exclusions);parts,split_report=splits(dataset)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    selected=training_device(device);torch.set_num_threads(2);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    model=CooperativeActorCritic().to(selected);warm_start=None
    if initial_checkpoint is not None:
        path=Path(initial_checkpoint)
        from .bot_team_data import digest_file
        before_sha=digest_file(path);checkpoint=torch.load(path,map_location=selected,weights_only=True)
        if checkpoint.get('schema')!=MODEL_SCHEMA:raise ValueError('Cooperative warm-start checkpoint schema mismatch')
        model.load_state_dict(checkpoint['model'],strict=True)
        if digest_file(path)!=before_sha:raise ValueError('Cooperative seed changed during load')
        warm_start={'checkpoint':str(path.resolve()),'sha256':before_sha,'optimizer_restored':False}
    initial=model_hash(model)
    layouts={key:windows(indices,dataset.metadata,length,burn_in) for key,indices in parts.items()}
    targets={key:returns_for_split(model,dataset,indices,selected) for key,indices in parts.items()}
    before={key:evaluate(model,dataset,*layouts[key],targets[key],selected,batch_size) for key in parts}
    if sum(before['train']['known_actions_by_role'])<32:raise ValueError('Insufficient known executed cooperative actor labels')
    if any(sum(before[k]['known_actions_by_role'])<8 for k in ('validation','test')):raise ValueError('Insufficient known cooperative validation/test actions')
    best=copy.deepcopy(model.state_dict());best_epoch=0;best_score=before['validation']['action_nll']+.5*before['validation']['team_value_huber']
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4);history=[];stale=0;started=time.perf_counter()
    layout,scoring=layouts['train']
    updates=0
    save(output/'training-progress-live.json',dict(status='training',epoch=0,maximum_epochs=epochs,gradient_updates=0,device=str(selected),warm_start=warm_start))
    for epoch in range(1,epochs+1):
        model.train();order=rng.permutation(len(layout));loss_values=[]
        for start in range(0,len(order),batch_size):
            chosen=order[start:start+batch_size];indices=layout[chosen]
            data=tensor_data(dataset.fetch(indices),selected);score=torch.from_numpy(scoring[chosen]).to(selected)
            target=torch.tensor([[targets['train'].get(int(i),0.) for i in row] for row in indices],dtype=torch.float32,device=selected)
            loss,_,_=losses(predictions(model,data),data,score,target)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite cooperative offline loss')
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step();loss_values.append(loss.detach());updates+=1
        metric=evaluate(model,dataset,*layouts['validation'],targets['validation'],selected,batch_size)
        score=metric['action_nll']+.5*metric['team_value_huber'];history.append({'epoch':epoch,'loss':float(torch.stack(loss_values).double().mean()),'validation':metric})
        if score<best_score-1e-5:best_score=score;best=copy.deepcopy(model.state_dict());best_epoch=epoch;stale=0
        else:stale+=1
        save(output/'training-progress-live.json',dict(status='training',epoch=epoch,maximum_epochs=epochs,gradient_updates=updates,
            validation=metric,best_epoch=best_epoch,elapsed_seconds=time.perf_counter()-started,device=str(selected),warm_start=warm_start))
        if stale>=5:break
    model.load_state_dict(best);after={key:evaluate(model,dataset,*layouts[key],targets[key],selected,batch_size) for key in parts};synchronize(selected)
    missing=[i for i,n in enumerate(before['train']['known_actions_by_role']) if n==0]
    rejection=['independent_match_evaluation_missing']+(['controlled_roles_missing:'+','.join(map(str,missing))] if missing else [])
    majority=int(np.argmax(before['train']['known_action_counts']));counts=before['test']['known_action_counts']
    majority_accuracy=counts[majority]/max(1,sum(counts))
    if after['test']['action_accuracy']<=majority_accuracy+1e-6:rejection.append('test_action_accuracy_does_not_beat_training_majority')
    if after['test']['direction_nll']>before['test']['direction_nll']:rejection.append('test_direction_nll_regressed')
    if after['test']['team_value_huber']>before['test']['team_value_huber']:rejection.append('test_team_value_loss_regressed')
    report={'schema':MODEL_SCHEMA,'algorithm':'offline_team_advantage_weighted_behavior_cloning_with_centralized_critic',
        'warm_start':warm_start,'gradient_updates':updates,'optimizer_restored':False,
        'hardware':device_report(selected),'parameters':sum(p.numel() for p in model.parameters()),'samples':{k:len(v) for k,v in parts.items()},
        'split':split_report,'before':before,'after':after,'history':history,'best_epoch':best_epoch,
        'parameters_changed':model_hash(model)!=initial,'training_s':time.perf_counter()-started,
        'all_five_controlled_roles_observed':not missing,'missing_controlled_role_ids':missing,
        'feature_chunks_resident_maximum':2,'metadata_rows':len(dataset.metadata),'terminal_credits':len(dataset.credits),
        'deployment':'shadow_only','controls_device':False,'win_rate_improvement_verified':False,
        'on_policy_MAPPO_performed':False,'training_majority_action_index':majority,'test_training_majority_accuracy':majority_accuracy,'rejection_reasons':rejection,
        'action_exclusions':dataset.action_exclusion_provenance}
    torch.save({'schema':MODEL_SCHEMA,'model':model.state_dict(),'report':report},output/'candidate.pt')
    save(output/'evaluation.json',report)
    save(output/'training-progress-live.json',dict(status='completed_shadow_only',epoch=len(history),maximum_epochs=epochs,gradient_updates=updates,
        best_epoch=best_epoch,training_s=report['training_s'],device=str(selected),controls_device=False))
    if action_exclusions is not None:(output/'action-exclusions.json').write_bytes(Path(action_exclusions).read_bytes())
    save(output/'dataset-provenance.json',{'directories':list(map(str,directories)),'action_exclusions':dataset.action_exclusion_provenance})
    return report
