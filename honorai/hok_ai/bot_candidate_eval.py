"""GPU reward-weighted candidates with shared-time splits and frozen test data."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .bot_observation import FEATURE_SCHEMA
from .bot_reward import ACTIONS
from .contracts import ROLES
from .bot_reward_training import (NativeActorValue,MODEL_SCHEMA,RICH_MODEL_SCHEMA,cached_streams,discounted_targets,tensors)
from .bot_rich_features import SCHEMA as RICH_SCHEMA,DIM as RICH_DIM,validate_vector
from .torch_device import training_device,device_report,synchronize


def combined_caches(directories):
    """Accumulate verified batches without silently counting the same transitions twice."""
    paths=[Path(p).resolve() for p in directories]
    if not paths or len(set(paths))!=len(paths):raise ValueError('Choose distinct data caches')
    streams=[];provenance=[];seen=set();indexed={};updates=[]
    for path in paths:
        batch,files=cached_streams(path)
        for rows in batch:
            for row in rows:
                key=(str(Path(row['source_run']).resolve()),row.get('dataset_episode_index',0),row['agent'],
                     row['session_id'],row['from_sequence'],row['to_sequence'])
                if key in seen:raise ValueError('Overlapping cached training transitions')
                seen.add(key)
                indexed[key]=row
        for file in files:updates.extend(file.get('outcome_credit_updates',[]))
        streams.extend(batch);provenance.append({'cache':str(path),'files':files})
    for patch in updates:
        key=(str(Path(patch['source_run']).resolve()),patch.get('dataset_episode_index',0),patch['agent'],
            patch['session_id'],patch['from_sequence'],patch['to_sequence'])
        row=indexed.get(key)
        if row is None or any(row[k]!=patch[k] for k in ('config_hash','reward','clock_source','from_tick_ms','to_tick_ms','actor_identity')):
            raise ValueError('Outcome patch does not match an existing training transition')
        if 'outcome_target' in row and row['outcome_target']!=patch['outcome_target']:raise ValueError('Conflicting outcome patches')
        row['outcome_target']=patch['outcome_target']
    return streams,provenance


def purged_splits(streams,purge_ms=2000):
    """Align both agent views on the same source/episode clock; split before returns."""
    if type(purge_ms) is not int or purge_ms<2000:raise ValueError('At least 2000ms split purge required')
    groups=defaultdict(list);legacy=False;seen=set()
    for stream in streams:
        for row in stream:
            key=(row['source_run'],row.get('dataset_episode_index',0))
            legacy|='dataset_episode_index' not in row
            token=key+(row['agent'],row['session_id'],row['from_sequence'],row['to_sequence'])
            if token in seen:raise ValueError('Duplicate training transition')
            seen.add(token);groups[key].append(row)
    result={name:[] for name in ('train','validation','test')};details=[];discarded=0
    for key,rows in sorted(groups.items()):
        start=min(r['from_tick_ms'] for r in rows);end=max(r['to_tick_ms'] for r in rows)
        first=start+.6*(end-start);second=start+.8*(end-start);counts=Counter()
        for row in rows:
            if row['to_tick_ms']<=first-purge_ms:part='train'
            elif row['from_tick_ms']>=first and row['to_tick_ms']<=second-purge_ms:part='validation'
            elif row['from_tick_ms']>=second:part='test'
            else:discarded+=1;continue
            result[part].append(row);counts[part]+=1
        details.append({'source_run':key[0],'episode_index':key[1],'start_ms':start,'end_ms':end,
                        'train_cutoff_ms':first-purge_ms,'validation_start_ms':first,
                        'validation_cutoff_ms':second-purge_ms,'test_start_ms':second,'counts':dict(counts)})
    for rows in result.values():
        rows.sort(key=lambda r:(r['source_run'],r['agent'],r.get('dataset_episode_index',0),r['from_sequence']))
    if len(result['train'])<32 or min(len(result['validation']),len(result['test']))<8:
        raise ValueError('Insufficient shared-time train/validation/test samples after purge')
    return result,{'schema':'shared-time-purged-60-20-20-v1','purge_ms':purge_ms,
                   'discarded_boundary_transitions':discarded,'legacy_missing_episode_index':legacy,
                   'groups':details,'independent_matches':False,
                   'scope':'future-time blocks shared by both account views; not independent match evaluation'}


def action_weights(labels):
    counts=torch.bincount(labels,minlength=len(ACTIONS));present=counts>0
    weights=torch.zeros(len(ACTIONS),device=labels.device)
    weights[present]=(labels.numel()/(present.sum()*counts[present])).sqrt().clamp(.25,4.)
    return weights,counts


def metrics(model,data,class_weights,majority):
    with torch.no_grad():
        x,roles,labels,directions,returns=data;logits,aim,value=model(x,roles)
        prediction=logits.argmax(-1);per=F.cross_entropy(logits,labels,reduction='none')
        confusion=torch.bincount(labels*len(ACTIONS)+prediction,minlength=len(ACTIONS)**2).reshape(len(ACTIONS),len(ACTIONS)).cpu()
        detail={};recalls=[];baseline=[]
        for i,name in enumerate(ACTIONS):
            support=int(confusion[i].sum());predicted=int(confusion[:,i].sum());correct=int(confusion[i,i])
            recall=correct/support if support else None
            if support:recalls.append(recall);baseline.append(float(i==majority))
            detail[name]={'support':support,'predicted':predicted,'recall':recall,'precision':correct/predicted if predicted else None}
        moving=directions>=0
        if moving.any():
            direction_pred=aim[moving].argmax(-1);delta=(direction_pred-directions[moving]).abs()
            angle=torch.minimum(delta,16-delta).float()*22.5
            direction_nll=float(F.cross_entropy(aim[moving],directions[moving]));angle_error=float(angle.mean())
        else:direction_nll=angle_error=None
        weights=class_weights[labels]
        balanced_nll=float((per*weights).sum()/weights.sum().clamp_min(1e-8))
        return {'samples':len(labels),'action_nll':float(per.mean()),'balanced_action_nll':balanced_nll,
                'action_accuracy':float((prediction==labels).float().mean()),
                'macro_recall':sum(recalls)/len(recalls) if recalls else None,
                'majority_baseline_macro_recall':sum(baseline)/len(baseline) if baseline else None,
                'majority_baseline_accuracy':float((labels==majority).float().mean()),
                'direction_nll':direction_nll,'direction_mean_angle_error_deg':angle_error,
                'value_huber':float(F.smooth_l1_loss(value,returns)),'per_action':detail,
                'confusion_matrix':confusion.tolist()}


def validation_score(result):
    return result['balanced_action_nll']+.25*(result['direction_nll'] or 0)+.5*result['value_huber']


def candidate_rejections(before,after,train_counts):
    reasons=['independent_match_evaluation_missing']
    missing=[name for i,name in enumerate(ACTIONS) if name!='NOOP' and int(train_counts[i])<5]
    if missing:reasons.append('fewer_than_five_training_examples:'+','.join(missing))
    test=after['test']
    if test['macro_recall']<=test['majority_baseline_macro_recall']:reasons.append('test_macro_recall_does_not_beat_majority')
    if test['direction_nll'] is not None and test['direction_nll']>before['test']['direction_nll']:reasons.append('test_direction_nll_regressed')
    if test['value_huber']>before['test']['value_huber']:reasons.append('test_value_loss_regressed')
    failed=[name for i,name in enumerate(ACTIONS) if name!='NOOP' and int(train_counts[i])>=5 and
            test['per_action'][name]['support']>=5 and test['per_action'][name]['recall']<.1]
    if failed:reasons.append('supported_action_recall_below_ten_percent:'+','.join(failed))
    return reasons


def fit(streams,output,*,device='cuda',epochs=60,batch_size=1024,balance=True,seed=20261019,patience=10,feature_mode='legacy'):
    if type(epochs) is not int or not 1<=epochs<=200:raise ValueError('epochs outside 1..200')
    if type(batch_size) is not int or not 16<=batch_size<=65536:raise ValueError('Invalid training batch size')
    if type(patience) is not int or patience<1:raise ValueError('Positive early stopping patience required')
    if feature_mode not in ('legacy','rich'):raise ValueError('Unknown native policy feature mode')
    if feature_mode=='rich':
        converted=[]
        for stream in streams:
            rows=[]
            for row in stream:
                if row.get('policy_feature_schema')!=RICH_SCHEMA:raise ValueError('Expanded features require replay from original snapshots')
                for field in ('rich_features','rich_next_features'):
                    validate_vector(row.get(field))
                rows.append({**row,'features':row['rich_features'],'next_features':row['rich_next_features']})
            converted.append(rows)
        streams=converted
    dimensions=RICH_DIM if feature_mode=='rich' else 32
    feature_schema=RICH_SCHEMA if feature_mode=='rich' else FEATURE_SCHEMA
    model_schema=RICH_MODEL_SCHEMA if feature_mode=='rich' else MODEL_SCHEMA
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    selected=training_device(device);torch.set_num_threads(2);torch.manual_seed(seed)
    model=NativeActorValue(feature_dim=dimensions).to(selected);splits,split_report=purged_splits(streams)
    data={};tails={}
    for name,rows in splits.items():
        values,tails[name]=discounted_targets(rows,model)
        data[name]=tuple(t.to(selected) for t in tensors(rows,values))
    class_weights,counts=action_weights(data['train'][2]);majority=int(counts.argmax())
    fit_weights=class_weights if balance else torch.where(class_weights>0,torch.ones_like(class_weights),class_weights)
    before={name:metrics(model,values,class_weights,majority) for name,values in data.items()}
    # Initial state is a valid candidate; a degraded epoch cannot replace it.
    initial=copy.deepcopy(model.state_dict());best=copy.deepcopy(initial);best_score=validation_score(before['validation']);best_epoch=0
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4);best_optimizer=copy.deepcopy(optimizer.state_dict())
    history=[];updates=0;stale=0;synchronize(selected);start=time.perf_counter()
    for epoch in range(1,epochs+1):
        losses=[]
        for index in torch.randperm(len(splits['train']),device=selected).split(batch_size):
            x,roles,labels,directions,returns=(v[index] for v in data['train'])
            logits,aim,value=model(x,roles)
            advantage_weight=((returns-value.detach())/.5).clamp(-2.3,2.3).exp()
            actor_weight=advantage_weight*fit_weights[labels]
            actor=(F.cross_entropy(logits,labels,reduction='none')*actor_weight).sum()/actor_weight.sum().clamp_min(1e-8)
            moving=directions>=0
            direction=(F.cross_entropy(aim,directions.clamp_min(0),reduction='none')*advantage_weight*moving).sum()/(advantage_weight*moving).sum().clamp_min(1e-8)
            critic=F.smooth_l1_loss(value,returns);loss=actor+direction+.5*critic
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite candidate loss')
            optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
            updates+=1;losses.append(loss.detach())
        validation=metrics(model,data['validation'],class_weights,majority);score=validation_score(validation)
        history.append({'epoch':epoch,'train_loss':float(torch.stack(losses).mean()),'selection_score':score,'validation':validation})
        if score<best_score-1e-5:
            best_score=score;best_epoch=epoch;best=copy.deepcopy(model.state_dict());best_optimizer=copy.deepcopy(optimizer.state_dict());stale=0
        else:stale+=1
        if stale>=patience:break
    synchronize(selected);elapsed=time.perf_counter()-start;model.load_state_dict(best)
    after={name:metrics(model,values,class_weights,majority) for name,values in data.items()}
    rejection=candidate_rejections(before,after,counts)
    role_counts={name:{role:sum(r['role_id']==index for r in rows) for index,role in enumerate(ROLES)}
                 for name,rows in splits.items()}
    missing_roles=[role for role,count in role_counts['train'].items() if not count]
    if missing_roles:rejection.append('training_roles_missing:'+','.join(missing_roles))
    report={'schema':'native-balanced-candidate-evaluation-v1','algorithm':'offline_advantage_weighted_behavior_cloning',
            'feature_mode':feature_mode,'feature_schema':feature_schema,'feature_dimensions':dimensions,
            'model_parameters':sum(p.numel() for p in model.parameters()),
            'balanced_actions':balance,'hardware':device_report(selected),'training_s':elapsed,'epochs_requested':epochs,
            'epochs_run':len(history),'best_epoch':best_epoch,'gradient_updates':updates,'seed':seed,
            'batch_size':batch_size,'early_stopping_patience':patience,'selection':'validation_only_initial_state_included',
            'selection_score':'balanced_action_nll + 0.25*direction_nll + 0.5*value_huber',
            'split':split_report,'samples':{k:len(v) for k,v in splits.items()},
            'role_sample_counts':role_counts,'all_five_roles_observed_in_training':not missing_roles,
            'train_class_weights':dict(zip(ACTIONS,fit_weights.cpu().tolist())),
            'evaluation_class_weights':dict(zip(ACTIONS,class_weights.cpu().tolist())),
            'parameters_changed':any(not torch.equal(v,initial[k]) for k,v in model.state_dict().items()),
            'before':before,'after':after,'bootstrap_fragments':tails,'history':history,
            'deployment':'shadow_only','deployment_approved':False,'rejection_reasons':rejection,
            'win_rate_improvement_verified':False,
            'terminal_outcome_credit_assigned':any(r.get('outcome_target') for rows in streams for r in rows),
            'terminal_outcome_targets_by_split':{part:sum('outcome_target' in r for r in rows) for part,rows in splits.items()}}
    torch.save({'schema':model_schema,'feature_schema':feature_schema,'actions':list(ACTIONS),'model':model.state_dict(),
                'optimizer':best_optimizer,'reward_config_hashes':sorted({r['config_hash'] for rows in streams for r in rows}),
                'report':report},output/'candidate.pt')
    report['checkpoint_sha256']=hashlib.sha256((output/'candidate.pt').read_bytes()).hexdigest()
    (output/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    source=output/'source';source.mkdir()
    for name in ('bot_candidate_eval.py','bot_reward_training.py','bot_jungle_tactics.py','bot_reward.py','bot_role_reward.py','bot_outcome_credit.py','bot_observation.py','bot_rich_features.py','cooldown_quality.py','torch_device.py'):
        (source/name).write_bytes((Path(__file__).parent/name).read_bytes())
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-cache',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda');p.add_argument('--unbalanced',action='store_true')
    p.add_argument('--batch-size',type=int,default=1024);args=p.parse_args()
    streams,provenance=combined_caches(args.data_cache)
    report=fit(streams,args.output,device=args.device,epochs=args.epochs,batch_size=args.batch_size,balance=not args.unbalanced)
    (args.output/'cache-provenance.json').write_text(json.dumps({'caches':provenance},indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'samples':report['samples'],'best_epoch':report['best_epoch'],'epochs_run':report['epochs_run'],
                     'hardware':report['hardware'],'test':report['after']['test'],'rejection_reasons':report['rejection_reasons']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
