"""Causal GRU cold-start candidates trained from verified native reward caches."""
from __future__ import annotations
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .bot_candidate_eval import purged_splits,action_weights,metrics,validation_score,candidate_rejections
from .bot_reward_training import continuous,discounted_targets
from .bot_reward import ACTIONS
from .bot_rich_features import DIM,SCHEMA,validate_vector
from .torch_device import training_device,device_report,synchronize

MODEL_SCHEMA='native-causal-gru-actor-value-v1'
ENGAGEMENT_MODEL_SCHEMA='native-causal-gru-engagement-v2'


class NativeRecurrentActorValue(nn.Module):
    def __init__(self,hidden_size=256,engagement_head=False):
        super().__init__()
        if type(hidden_size) is not int or not 16<=hidden_size<=512:raise ValueError('Invalid recurrent width')
        self.hidden_size=hidden_size
        self.encoder=nn.Sequential(nn.Linear(DIM,128),nn.ReLU())
        self.role=nn.Embedding(5,16)
        self.gru=nn.GRU(144,hidden_size,batch_first=True)
        self.role_scale=nn.Embedding(5,hidden_size);self.role_offset=nn.Embedding(5,hidden_size)
        nn.init.zeros_(self.role_scale.weight);nn.init.zeros_(self.role_offset.weight)
        self.action=nn.Linear(hidden_size,len(ACTIONS));self.direction=nn.Linear(hidden_size,16)
        self.value=nn.Linear(hidden_size,1);nn.init.zeros_(self.value.weight);nn.init.zeros_(self.value.bias)
        self.engagement=nn.Linear(hidden_size,2) if engagement_head else None

    def forward(self,x,roles,state=None):
        return self.forward_all(x,roles,state)[:4]

    def forward_all(self,x,roles,state=None):
        if x.ndim!=3 or x.shape[-1]!=DIM or roles.shape!=x.shape[:2]:raise ValueError('Expected batched feature sequences')
        encoded=torch.cat((self.encoder(x),self.role(roles)),dim=-1)
        latent,state=self.gru(encoded,state)
        adapted=latent*(1+self.role_scale(roles).tanh())+self.role_offset(roles)
        return self.action(adapted),self.direction(adapted),self.value(adapted).squeeze(-1),state,self.engagement(adapted) if self.engagement is not None else None


class BootstrapView(nn.Module):
    def __init__(self,model):super().__init__();self.model=model
    def forward(self,x,roles):
        action,aim,value,_=self.model(x[:,None,:],roles[:,None])
        return action[:,0],aim[:,0],value[:,0]


def rich_rows(streams):
    result=[];excluded=0
    for stream in streams:
        rows=[]
        for row in stream:
            if row.get('policy_feature_schema')!=SCHEMA:excluded+=1;continue
            for key in ('rich_features','rich_next_features'):validate_vector(row.get(key))
            rows.append({**row,'features':row['rich_features'],'next_features':row['rich_next_features']})
        result.append(rows)
    return result,excluded


def sequence_layout(rows,length=16,burn_in=4):
    if type(length) is not int or not 2<=length<=64 or type(burn_in) is not int or not 0<=burn_in<=32:
        raise ValueError('Bounded learning and burn-in lengths required')
    fragments=[]
    for index,row in enumerate(rows):
        if (not fragments or not continuous(rows[index-1],row) or rows[index-1]['role_id']!=row['role_id']):
            fragments.append([])
        fragments[-1].append(index)
    windows=[];masks=[];contextual=0
    for fragment in fragments:
        for start in range(0,len(fragment),length):
            prefix=fragment[max(0,start-burn_in):start];chunk=fragment[start:start+length]
            indices=prefix+chunk;pad=length+burn_in-len(indices)
            windows.append(indices+[-1]*pad)
            masks.append([False]*len(prefix)+[True]*len(chunk)+[False]*pad)
            contextual+=len(chunk) if prefix else max(0,len(chunk)-1)
    return np.asarray(windows,dtype=np.int64).reshape(-1,length+burn_in),np.asarray(masks,dtype=bool).reshape(-1,length+burn_in),{
        'fragments':len(fragments),'windows':len(windows),'scored_rows':len(rows),'rows_with_prior_context':contextual,
        'fragment_lengths':dict(sorted(Counter(map(len,fragments)).items())),
        'context_crosses_split_or_gap':False,'hidden_reset_at_every_window':True,
        'burn_in_maximum':burn_in,'learning_length_maximum':length}


def sequence_data(rows,returns,device,*,length=16,burn_in=4):
    indices,mask,report=sequence_layout(rows,length,burn_in);safe=indices.clip(min=0)
    x=np.asarray([r['features'] for r in rows],dtype=np.float32)[safe].copy();x[indices<0]=0
    roles=np.asarray([r['role_id'] for r in rows],dtype=np.int64)[safe]
    labels=np.asarray([r['action_index'] for r in rows],dtype=np.int64)[safe]
    directions=np.asarray([r['direction_index'] if r['direction_index'] is not None else -1 for r in rows],dtype=np.int64)[safe]
    targets=np.asarray(returns,dtype=np.float32)[safe]
    return tuple(torch.as_tensor(v,device=device) for v in (x,roles,labels,directions,targets,mask)),report


def sequence_metrics(model,data,class_weights,majority):
    x,roles,labels,directions,returns,mask=data
    def flattened(features,role_ids):
        logits,aim,value,_=model(features,role_ids)
        return logits[mask],aim[mask],value[mask]
    return metrics(flattened,(x,roles,labels[mask],directions[mask],returns[mask]),class_weights,majority)


def engagement_labels(rows,device,length,burn_in):
    from .bot_jungle_tactics import SCHEMA as TEACHER_SCHEMA
    labels=[]
    for row in rows:
        teacher=row.get('engagement_teacher')
        if teacher is None:labels.append(-1);continue
        if (teacher.get('schema')!=TEACHER_SCHEMA or type(teacher.get('known')) is not bool or
                teacher.get('label_source')!='same_frame_safety_and_opportunity_rules' or
                teacher.get('actual_fight_outcome_observed') is not False):raise ValueError('Invalid engagement teacher')
        label=teacher.get('label')
        if teacher['known'] and (type(label) is not int or label not in (0,1)):raise ValueError('Unknown engagement class')
        if not teacher['known'] and label is not None:raise ValueError('Unknown teacher must not fabricate a label')
        labels.append(label if teacher['known'] and row['role_id']==1 else -1)
    indices,_,_=sequence_layout(rows,length,burn_in)
    targets=np.asarray(labels,dtype=np.int64)[indices.clip(min=0)];targets[indices<0]=-1
    return torch.as_tensor(targets,device=device)


def engagement_metrics(model,data,labels,weights):
    mask=data[5]&(labels>=0)
    if not mask.any():return {'samples':0,'balanced_nll':None,'accuracy':None,'recall_by_class':[None,None]}
    with torch.no_grad():
        logits=model.forward_all(data[0],data[1])[4][mask];y=labels[mask];prediction=logits.argmax(-1)
        w=weights[y];loss=F.cross_entropy(logits,y,reduction='none')
        return {'samples':len(y),'balanced_nll':float((loss*w).sum()/w.sum().clamp_min(1e-8)),
            'accuracy':float((prediction==y).float().mean()),
            'recall_by_class':[float((prediction[y==i]==i).float().mean()) if (y==i).any() else None for i in (0,1)]}


def fit_recurrent(streams,output,*,device='cuda',epochs=60,batch_size=64,length=16,burn_in=4,hidden_size=256,
        seed=20261020,patience=10,engagement_head=False):
    if type(epochs) is not int or not 1<=epochs<=200 or type(batch_size) is not int or not 1<=batch_size<=1024:
        raise ValueError('Invalid recurrent training budget')
    if type(patience) is not int or patience<1:raise ValueError('Positive patience required')
    selected=training_device(device);torch.set_num_threads(2);torch.manual_seed(seed)
    prepared,excluded=rich_rows(streams);splits,split_report=purged_splits(prepared)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    model=NativeRecurrentActorValue(hidden_size,engagement_head).to(selected);data={};layouts={};tails={}
    for name,rows in splits.items():
        targets,tails[name]=discounted_targets(rows,BootstrapView(model))
        data[name],layouts[name]=sequence_data(rows,targets,selected,length=length,burn_in=burn_in)
    weights,counts=action_weights(data['train'][2][data['train'][5]]);majority=int(counts.argmax())
    before={k:sequence_metrics(model,v,weights,majority) for k,v in data.items()}
    engagement={k:engagement_labels(rows,selected,length,burn_in) for k,rows in splits.items()} if engagement_head else {}
    engagement_counts=None;engagement_weights=None;engagement_trainable=False
    if engagement_head:
        labels=engagement['train'][data['train'][5]];labels=labels[labels>=0]
        engagement_counts=torch.bincount(labels,minlength=2)
        engagement_trainable=bool((engagement_counts>=5).all())
        engagement_weights=(engagement_counts.sum()/(2*engagement_counts.clamp_min(1))).sqrt().clamp(.25,4.)
    def score(result,part):
        extra=engagement_metrics(model,data[part],engagement[part],engagement_weights) if engagement_head else None
        return validation_score(result)+(.25*(extra['balanced_nll'] or 0) if engagement_trainable else 0)
    initial=copy.deepcopy(model.state_dict());best=copy.deepcopy(initial);best_epoch=0
    best_score=score(before['validation'],'validation');optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    best_optimizer=copy.deepcopy(optimizer.state_dict());history=[];stale=0;updates=0
    synchronize(selected);started=time.perf_counter()
    for epoch in range(1,epochs+1):
        losses=[]
        for index in torch.randperm(len(data['train'][0]),device=selected).split(batch_size):
            x,roles,labels,directions,returns,mask=(v[index] for v in data['train'])
            logits,aim,value,_,goal_logits=model.forward_all(x,roles)
            goal_y=engagement['train'][index][mask] if engagement_head else None
            logits,aim,value,labels,directions,returns=(v[mask] for v in (logits,aim,value,labels,directions,returns))
            advantage=((returns-value.detach())/.5).clamp(-2.3,2.3).exp();actor_weights=advantage*weights[labels]
            actor=(F.cross_entropy(logits,labels,reduction='none')*actor_weights).sum()/actor_weights.sum().clamp_min(1e-8)
            moving=directions>=0
            direction=(F.cross_entropy(aim,directions.clamp_min(0),reduction='none')*advantage*moving).sum()/(advantage*moving).sum().clamp_min(1e-8)
            critic=F.smooth_l1_loss(value,returns);loss=actor+direction+.5*critic
            if engagement_trainable:
                known=goal_y>=0
                if known.any():
                    auxiliary=F.cross_entropy(goal_logits[mask][known],goal_y[known],reduction='none')
                    goal_weights=engagement_weights[goal_y[known]]
                    loss=loss+.25*(auxiliary*goal_weights).sum()/goal_weights.sum().clamp_min(1e-8)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite recurrent candidate loss')
            optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
            updates+=1;losses.append(loss.detach())
        validation=sequence_metrics(model,data['validation'],weights,majority);current_score=score(validation,'validation')
        history.append({'epoch':epoch,'train_loss':float(torch.stack(losses).mean()),'selection_score':current_score,'validation':validation})
        if current_score<best_score-1e-5:
            best_score=current_score;best_epoch=epoch;best=copy.deepcopy(model.state_dict());best_optimizer=copy.deepcopy(optimizer.state_dict());stale=0
        else:stale+=1
        if stale>=patience:break
    synchronize(selected);elapsed=time.perf_counter()-started;model.load_state_dict(best)
    after={k:sequence_metrics(model,v,weights,majority) for k,v in data.items()}
    rejection=candidate_rejections(before,after,counts)
    present=sorted({r['role_id'] for r in splits['train']});missing=sorted(set(range(5))-set(present))
    if missing:rejection.append('training_role_ids_missing:'+','.join(map(str,missing)))
    rejection.extend(['recurrent_live_shadow_evaluation_missing','native_on_policy_log_probabilities_missing'])
    schema=ENGAGEMENT_MODEL_SCHEMA if engagement_head else MODEL_SCHEMA
    report={'schema':schema,'algorithm':'offline_advantage_weighted_behavior_cloning',
        'feature_schema':SCHEMA,'feature_dimensions':DIM,'hidden_size':hidden_size,'role_adapter':'learned_scale_and_offset',
        'model_parameters':sum(p.numel() for p in model.parameters()),'hardware':device_report(selected),
        'epochs_requested':epochs,'epochs_run':len(history),'best_epoch':best_epoch,'gradient_updates':updates,
        'training_s':elapsed,'sequence_batch_size':batch_size,'seed':seed,'selection':'validation_only_initial_state_included',
        'split':split_report,'samples':{k:len(v) for k,v in splits.items()},'sequence_layout':layouts,
        'excluded_without_rich_features':excluded,'training_role_ids':present,'all_five_roles_observed_in_training':not missing,
        'bootstrap_fragments':tails,'bootstrap':'initial_zero_value_head; local gaps reset, unknown endings carry no win/loss label',
        'before':before,'after':after,'history':history,'deployment':'shadow_only','deployment_approved':False,
        'rejection_reasons':rejection,'native_mappo_verified':False,'win_rate_improvement_verified':False,
        'parameters_changed':any(not torch.equal(v,initial[k]) for k,v in model.state_dict().items())}
    if engagement_head:
        selected_engagement=engagement_trainable and best_epoch>0 and not torch.equal(best['engagement.weight'],initial['engagement.weight'])
        report['engagement_head']={'trained':selected_engagement,'support_sufficient':engagement_trainable,'label_source':'same_frame_safety_and_opportunity_rules',
            'actual_fight_outcome_observed':False,'train_class_counts':engagement_counts.cpu().tolist(),
            'metrics':{k:engagement_metrics(model,v,engagement[k],engagement_weights) for k,v in data.items()},
            'selection_auxiliary_weight':.25}
        if not engagement_trainable:rejection.append('engagement_teacher_needs_five_train_samples_per_class')
        elif not selected_engagement:rejection.append('no_updated_engagement_head_selected_by_validation')
    torch.save({'schema':schema,'feature_schema':SCHEMA,'hidden_size':hidden_size,'actions':list(ACTIONS),
        'engagement_head':engagement_head,
        'model':best,'optimizer':best_optimizer,'report':report},output/'candidate.pt')
    report['checkpoint_sha256']=hashlib.sha256((output/'candidate.pt').read_bytes()).hexdigest()
    (output/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    source=output/'source';source.mkdir()
    for name in ('bot_recurrent_candidate.py','bot_jungle_tactics.py','bot_candidate_eval.py','bot_reward_training.py','bot_rich_features.py','cooldown_quality.py','bot_reward.py','bot_role_reward.py','bot_outcome_credit.py','torch_device.py'):
        (source/name).write_bytes((Path(__file__).parent/name).read_bytes())
    return report


class NativeRecurrentShadow:
    """Separate actor memories, never an input dispatcher or a deployment approval."""
    def __init__(self,checkpoint):
        value=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if value['schema'] not in (MODEL_SCHEMA,ENGAGEMENT_MODEL_SCHEMA) or value['feature_schema']!=SCHEMA or value['actions']!=list(ACTIONS):
            raise ValueError('Recurrent checkpoint schema differs')
        self.model=NativeRecurrentActorValue(value['hidden_size'],value.get('engagement_head',False));self.model.load_state_dict(value['model']);self.model.eval()
        self.engagement_trained=(value.get('report',{}).get('engagement_head') or {}).get('trained',False)
        self.memories={}

    def update(self,actor_key,features,role_id,scope,tick_ms,*,alive=True):
        if type(role_id) is not int or not 0<=role_id<5 or type(tick_ms) is not int or tick_ms<0:
            raise ValueError('Explicit role and game tick required')
        x=validate_vector(features);previous=self.memories.get(actor_key)
        if alive is not True:
            self.memories.pop(actor_key,None);return {'status':'inactive','hidden_updated':False}
        same=previous is not None and previous['scope']==scope and previous['role_id']==role_id
        if same and previous['tick']==tick_ms:return {'status':'not_advanced','hidden_updated':False}
        continuing=same and 0<tick_ms-previous['tick']<=2000
        state=previous['state'] if continuing else None
        with torch.no_grad():
            logits,aim,value,state,goal=self.model.forward_all(torch.from_numpy(x)[None,None],torch.tensor([[role_id]]),state)
        self.memories[actor_key]={'scope':copy.deepcopy(scope),'role_id':role_id,'tick':tick_ms,'state':state.detach()}
        return {'status':'shadow_prediction','hidden_updated':True,'hidden_reset':not continuing,
            'action':ACTIONS[int(logits[0,0].argmax())],'direction_index':int(aim[0,0].argmax()),
            'value':float(value[0,0]),'controls_device':False,'probabilities_calibrated':False,
            'engagement_opportunity_probability':float(goal[0,0].softmax(-1)[1]) if self.engagement_trained and role_id==1 else None}
