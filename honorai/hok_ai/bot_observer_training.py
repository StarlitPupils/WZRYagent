"""GPU temporal imitation of observed NPC transitions; never dispatches actions."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from contextlib import nullcontext

from .runtime_threads import configure_cpu_threads
configure_cpu_threads(training=True)
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .atomic_json import save
from .bot_learning import MACROS
from .bot_storage import open_text
from .bot_rich_features import validate_vector
from .bot_observer import HEROES, SLOTS
from .training_resources import lower_training_priority, training_budget
from .torch_device import training_device
from .bot_skill_effects import update_evidence,enrich_samples,other_friendly_samples
from .compact_samples import compact_row,joined_features

SCHEMA='native-observer-temporal-policy-v3'
WINDOW=16


def publish_checkpoint(source,target):
    """Publish an immutable batch snapshot atomically, without a file-sized buffer."""
    source,target=Path(source),Path(target);temporary=target.with_suffix('.tmp.pt')
    if temporary.exists():temporary.unlink()
    try:os.link(source,temporary)
    except OSError:shutil.copyfile(source,temporary)
    temporary.replace(target)


def checkpoint_digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def create_policy(teacher_heroes=HEROES, architecture='legacy'):
    if architecture == 'legacy': return ObserverPolicy(teacher_heroes)
    from .observer_networks import InteractionObserverPolicy
    return InteractionObserverPolicy(teacher_heroes, architecture)


def policy_from_checkpoint(checkpoint):
    from .observer_networks import SCALED_SCHEMA, PROFILES
    architecture = checkpoint.get('architecture', 'legacy')
    if not ((checkpoint['schema'] == SCHEMA and architecture == 'legacy') or
            (checkpoint['schema'] == SCALED_SCHEMA and architecture in PROFILES)):
        raise ValueError('Checkpoint schema/architecture mismatch')
    model = create_policy(checkpoint['teacher_hero_ids'], architecture)
    model.load_state_dict(checkpoint['model'])
    return model


class ObserverPolicy(nn.Module):
    def __init__(self,teacher_heroes=HEROES):
        super().__init__()
        self.role=nn.Embedding(6,16) # Sixth entry means no inferred position.
        self.hero=nn.Embedding(1024,16)
        self.register_buffer('teacher_hero_ids',torch.tensor(teacher_heroes,dtype=torch.long))
        self.players=nn.Sequential(nn.Linear(16,48),nn.Tanh())
        self.query=nn.Linear(128,48)
        self.encoder=nn.Sequential(nn.Linear(144+48+16+16,128),nn.Tanh())
        self.temporal=nn.GRU(128,128,batch_first=True)
        self.direction=nn.Linear(128,17)
        self.skill=nn.Linear(128,len(SLOTS))
        self.macro=nn.Linear(128,len(MACROS))
        self.effect=nn.Linear(128,3)

    def forward(self,x,roles,players,player_mask):
        if roles.ndim==2:role_ids,hero_ids=roles[:,0],roles[:,1]
        else:role_ids,hero_ids=roles,self.teacher_hero_ids[roles]
        tokens=self.players(players);query=self.query(x[:,:,:128]).unsqueeze(-2)
        scores=(tokens*query).sum(-1)/(48**.5)
        valid=player_mask.bool();weights=torch.softmax(scores.masked_fill(~valid,-1e4),dim=-1)*valid
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-8)
        pooled=(tokens*weights.unsqueeze(-1)).sum(-2)
        role=self.role(role_ids).unsqueeze(1).expand(-1,x.shape[1],-1)
        hero=self.hero(hero_ids).unsqueeze(1).expand(-1,x.shape[1],-1)
        h,_=self.temporal(self.encoder(torch.cat((x,pooled,role,hero),dim=-1)))
        z=h[:,-1]
        return self.direction(z),self.skill(z),self.macro(z),self.effect(z)


def load_samples(path,max_rows=120000,teacher_heroes=HEROES,*,allow_actual_spectator_heroes=False):
    # Bound training RAM only. Every captured row remains in the source archive.
    from collections import deque
    rows=deque(maxlen=max_rows)
    with open_text(path) as stream:
        for line in stream:
            if not line.endswith('\n'):break
            r=json.loads(line)
            if r.get('schema')!='native-observer-demonstration-v1':raise ValueError('Unexpected sample schema')
            if not isinstance(r.get('match_id'),str) or not r['match_id']:raise ValueError('Unique match ID required')
            role=r['role_id']
            if type(role) is not int or not 0<=role<5:raise ValueError('Role/hero mismatch')
            if allow_actual_spectator_heroes:
                if (r.get('observation_mode')!='spectator' or r.get('relation_to_observer')!='spectated' or
                        not isinstance(r.get('training_split_group'),str) or not r['training_split_group'] or
                        type(r['hero_id']) is not int or not 0<r['hero_id']<1024 or
                        len(r.get('actor_identity',[]))!=4 or r['actor_identity'][2]!=r['hero_id']):
                    raise ValueError('Invalid spectator actor/role provenance')
            elif r['hero_id']!=teacher_heroes[role]:raise ValueError('Role/hero mismatch')
            validate_vector(r['features'])
            if r['slot_order']!=list(SLOTS) or len(r['skill_transition_labels'])!=len(SLOTS) or len(r['skill_transition_known'])!=len(SLOTS):
                raise ValueError('Wrong skill supervision layout')
            if not all(type(v) is bool for v in r['skill_transition_known']):raise ValueError('Skill masks must be booleans')
            if not all(type(v) is int and v in (0,1) for v in r['skill_transition_labels']):raise ValueError('Invalid skill labels')
            if r['direction_proxy'] is not None and (type(r['direction_proxy']) is not int or not 0<=r['direction_proxy']<=16):
                raise ValueError('Invalid direction')
            p=np.asarray(r['players'],np.float32)
            if p.shape!=(10,16) or not np.isfinite(p).all() or not np.isin(p[:,8:],[0,1]).all():raise ValueError('Invalid player tokens')
            if len(r['player_mask'])!=10 or not all(type(v) is bool for v in r['player_mask']):raise ValueError('Invalid player mask')
            if not 80<=r['to_tick_ms']-r['from_tick_ms']<=1500:raise ValueError('Invalid sample interval')
            rows.append(compact_row(r))
    return list(rows)


def make_windows(rows,*,compact=False):
    from collections import deque
    tracks=defaultdict(list)
    for i,r in enumerate(rows):tracks[(r['match_id'],tuple(r['actor_identity']),r['role_id'],r.get('history_segment'))].append(i)
    if compact:
        from array import array
        windows=array('q')
    else:windows=[]
    for indices in tracks.values():
        sequence=deque(maxlen=WINDOW);last_end=None
        for i in indices:
            r=rows[i]
            # Missing/masked intervals, duplicate ticks and resets break recurrent history.
            if last_end!=r['from_tick_ms']:sequence.clear()
            sequence.append(i);last_end=r['to_tick_ms']
            if len(sequence)>=WINDOW:
                if compact:windows.extend(sequence)
                else:windows.append(list(sequence))
    if compact:
        result=np.frombuffer(windows,dtype=np.int64).reshape(-1,WINDOW);result.setflags(write=False);return result
    return windows


def add_motion_history(rows,*,in_place=False):
    """Use only the previous completed transition, not the direction being predicted."""
    previous={};result=[]
    for r in rows:
        key=(r['match_id'],tuple(r['actor_identity']),r.get('history_segment'))
        before=previous.get(key);v=[0.]*8
        if before and before['to_tick_ms']==r['from_tick_ms']:
            d=before.get('direction_proxy')
            if d is not None:
                moving=d<16
                v=[float(np.cos(d*2*np.pi/16)) if moving else 0.,
                   float(np.sin(d*2*np.pi/16)) if moving else 0.,float(not moving),1.,
                   min(1.,(before['to_tick_ms']-before['from_tick_ms'])/1500),0.,0.,0.]
        previous[key]=r
        if in_place:r['motion_history']=v;result.append(r)
        else:result.append({**r,'motion_history':v})
    return result


def unique_transitions(rows,*,experience_priority=False):
    """Curated snapshots can overlap. Keep exact repeats once; reject conflicts."""
    unique=[];seen={};duplicates=0
    for row in rows:
        key=(row['match_id'],tuple(row['actor_identity']),row['role_id'],row['from_tick_ms'],row['to_tick_ms'])
        old=seen.get(key)
        if old is not None:
            keys=set(old)-({'training_experience_tier'} if experience_priority else set())
            other=set(row)-({'training_experience_tier'} if experience_priority else set())
            if keys!=other or any(not np.array_equal(old[k],row[k]) if
                    isinstance(old[k],np.ndarray) or isinstance(row[k],np.ndarray) else old[k]!=row[k] for k in keys):
                raise ValueError('Overlapping replay transition has conflicting payloads')
            if experience_priority and row['training_experience_tier']=='professional':old['training_experience_tier']='professional'
            duplicates+=1;continue
        seen[key]=row;unique.append(row)
    return unique,duplicates


def integrity_filter(source,rows):
    path=source/'observer/capture-integrity-events.jsonl';alerts={}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            r=json.loads(line);alerts[r['alert_id']]=r
    ranges=[{'match_id':r['match_id'],'from_tick_ms':r['from_tick_ms'],
             'to_tick_ms':r['to_tick_ms'],'active':r['active']} for r in alerts.values()]
    fingerprint=hashlib.sha256(json.dumps(ranges,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    active=any(r['active'] for r in ranges)
    clean=[r for r in rows if not any(r['match_id']==q['match_id'] and r['to_tick_ms']>=q['from_tick_ms'] and
        (q['active'] or r['from_tick_ms']<=q['to_tick_ms']) for q in ranges)]
    return clean,{'ranges':ranges,'fingerprint':fingerprint,'active':active,'excluded_samples':len(rows)-len(clean)}


def assign_splits(rows,registry):
    # Whole matches, including all five observed actors, share a fixed partition.
    for r in rows:
        key=r['match_id']
        if r.get('observation_mode')=='spectator':
            group='spectator-group:'+r['training_split_group']
            declared=r.get('prospective_training_partition')
            if declared is not None and declared not in ('train','validation','test'):
                raise ValueError('Unknown declared spectator partition')
            if declared is not None and group in registry and registry[group]!=declared:
                raise ValueError('Previously assigned spectator partition cannot be changed')
            if group not in registry:
                n=sum(not k.startswith('spectator-group:') for k in registry)
                registry[group]=declared or ('validation' if n%5==2 else 'test' if n%5==3 else 'train')
            if key in registry and registry[key]!=registry[group]:raise ValueError('Spectator segments cross whole-session partitions')
            registry[key]=registry[group];continue
        if key not in registry:
            n=len(registry)
            registry[key]='validation' if n%5==2 else 'test' if n%5==3 else 'train'
    return registry


def tensor_batch(rows,windows,indices,device):
    if hasattr(rows,'batch'):return rows.batch(windows,indices,device)
    selected=[windows[i] for i in indices];end=[rows[w[-1]] for w in selected]
    numpy_types={torch.float32:np.float32,torch.long:np.int64,torch.bool:np.bool_}
    # Build the exact final CPU dtype once, rather than allocate a temporary
    # binary64 minibatch and convert it during the device transfer.
    tensor=lambda v,dtype:torch.as_tensor(np.asarray(v,dtype=numpy_types[dtype]),dtype=dtype,device=device)
    return (tensor([[joined_features(rows[i]) for i in w] for w in selected],torch.float32),
            tensor([[r['role_id'],r['hero_id']] for r in end],torch.long),
            tensor([[rows[i]['players'] for i in w] for w in selected],torch.float32),
            tensor([[rows[i]['player_mask'] for i in w] for w in selected],torch.bool),
            tensor([r['direction_proxy'] if r['direction_proxy'] is not None else -1 for r in end],torch.long),
            tensor([r['skill_transition_labels'] for r in end],torch.float32),
            tensor([r['skill_transition_known'] for r in end],torch.bool),
            tensor([MACROS.index(r['macro_proxy']) if r.get('macro_proxy') in MACROS else -1 for r in end],torch.long),
            tensor([r.get('effect_slot_counts',[0.]*3) for r in end],torch.float32))


def losses(outputs,batch,pos_weight,skill_head_enabled=None,example_weights=None,direction_example_weights=None):
    d,s,m=outputs[:3];dy,sy,mask,my=batch[4:8]
    if skill_head_enabled is not None:mask=mask&skill_head_enabled
    valid=dy>=0;mv=my>=0
    weights=torch.ones(len(d),device=d.device) if example_weights is None else example_weights
    mean=lambda value,w:(value*w).sum()/w.sum().clamp_min(1e-8)
    direction_weights=weights if direction_example_weights is None else weights*direction_example_weights
    dl=mean(F.cross_entropy(d[valid],dy[valid],reduction='none'),direction_weights[valid]) if valid.any() else d.sum()*0
    skill_weights=mask*weights[:,None]
    sl=(F.binary_cross_entropy_with_logits(s,sy,reduction='none',pos_weight=pos_weight)*skill_weights).sum()/skill_weights.sum().clamp_min(1e-8)
    ml=mean(F.cross_entropy(m[mv],my[mv],reduction='none'),weights[mv]) if mv.any() else m.sum()*0
    el=d.sum()*0
    if len(outputs)>3:
        counts=batch[8];valid_effect=counts.sum(-1)>0
        if valid_effect.any():
            target=counts[valid_effect]/counts[valid_effect].sum(-1,keepdim=True)
            el=mean(-(target*F.log_softmax(outputs[3][valid_effect],dim=-1)).sum(-1),weights[valid_effect])
    return dl+sl+.3*ml+.5*el


def role_weights(rows,windows,indices):
    """Use train-only role counts; visit every window once, without discarding data."""
    counts=Counter(rows[windows[i][-1]]['role_id'] for i in indices)
    return {r:float(np.clip(len(indices)/(len(counts)*n),.25,4.)) for r,n in counts.items()}


@torch.no_grad()
def evaluate(model,rows,windows,indices,device,enabled=None):
    if not indices:return {'status':'no_independent_match_samples'}
    model.eval();correct=0;count=0;angle_sum=0;angle_n=0;conf=np.zeros((len(SLOTS),3),np.int64)
    effect_count=0;effect_correct=0;effect_nll=0.;persist_n=0;persist_ok=0;per_role=defaultdict(lambda:[0,0])
    paired_correct=0;direction_nll=0.;direction_confusion=np.zeros((17,17),np.int64)
    change_n=0;change_ok=0;role_paired=defaultdict(lambda:[0,0,0])
    calibration=np.zeros((10,3),np.float64);macro_confusion=np.zeros((len(MACROS),len(MACROS)),np.int64)
    for start in range(0,len(indices),256):
        b=tensor_batch(rows,windows,indices[start:start+256],device)
        direction,skill,macro,effect=model(*b[:4]);pred=direction.argmax(-1);truth=b[4];valid=truth>=0
        correct+=int(((pred==truth)&valid).sum());count+=int(valid.sum())
        if valid.any():
            probabilities=direction[valid].softmax(-1);confidence=probabilities.max(-1).values
            direction_nll+=float(F.cross_entropy(direction[valid],truth[valid],reduction='sum'))
            yy=truth[valid].cpu().numpy();pp=pred[valid].cpu().numpy()
            np.add.at(direction_confusion,(yy,pp),1)
            bins=(confidence*10).long().clamp_max(9).cpu().numpy();cc=confidence.cpu().numpy()
            for i,c,ok in zip(bins,cc,yy==pp):calibration[i]+=[1,float(c),int(ok)]
        macro_known=b[7]>=0
        if macro_known.any():np.add.at(macro_confusion,(b[7][macro_known].cpu().numpy(),macro[macro_known].argmax(-1).cpu().numpy()),1)
        moving=valid&(truth<16);diff=(pred-truth).abs();delta=torch.minimum(diff,16-diff)*22.5
        delta=torch.where(pred==16,torch.full_like(delta,180),delta)
        angle_sum+=float(delta[moving].sum());angle_n+=int(moving.sum())
        positive=skill.sigmoid()>=.5;known=b[6];target=b[5].bool()
        if enabled is not None:known=known&enabled
        conf[:,0]+=((positive&target)&known).sum(0).cpu().numpy()
        conf[:,1]+=((positive&~target)&known).sum(0).cpu().numpy()
        conf[:,2]+=((~positive&target)&known).sum(0).cpu().numpy()
        for n,index in enumerate(indices[start:start+256]):
            r=rows[windows[index][-1]];dy=r['direction_proxy'];motion=r.get('motion_history',[0.]*8)
            if dy is not None:
                per_role[r['role_id']][1]+=1;per_role[r['role_id']][0]+=int(int(pred[n])==dy)
                if motion[3]:
                    p=16 if motion[2] else round(np.arctan2(motion[1],motion[0])*16/(2*np.pi))%16
                    persist_n+=1;persist_ok+=int(p==dy)
                    paired_correct+=int(int(pred[n])==dy)
                    role_paired[r['role_id']][0]+=1;role_paired[r['role_id']][1]+=int(int(pred[n])==dy);role_paired[r['role_id']][2]+=int(p==dy)
                    if p!=dy:change_n+=1;change_ok+=int(int(pred[n])==dy)
        counts=b[8];valid_effect=counts.sum(-1)>0
        if valid_effect.any():
            distribution=counts[valid_effect]/counts[valid_effect].sum(-1,keepdim=True)
            effect_nll+=float((-(distribution*F.log_softmax(effect[valid_effect],dim=-1)).sum(-1)).sum())
            effect_count+=int(valid_effect.sum());effect_correct+=int((effect[valid_effect].argmax(-1)==counts[valid_effect].argmax(-1)).sum())
    recalls=[direction_confusion[i,i]/direction_confusion[i].sum() for i in range(17) if direction_confusion[i].sum()]
    ece=sum(n/count*abs(c/n-ok/n) for n,c,ok in calibration if n) if count else None
    return {'samples':len(indices),'direction_accuracy':correct/count if count else None,
        'direction_labeled_samples':count,'mean_direction_confidence':float(calibration[:,1].sum()/count) if count else None,
        'direction_negative_log_likelihood':direction_nll/count if count else None,
        'direction_macro_recall':float(np.mean(recalls)) if recalls else None,'direction_ece_10_bins':ece,
        'macro_intent_proxy':{'samples':int(macro_confusion.sum()),'accuracy':float(macro_confusion.trace()/macro_confusion.sum()) if macro_confusion.sum() else None,
            'intent_verified':False},
        'direction_change_response':{'samples':change_n,'accuracy':change_ok/change_n if change_n else None,'label_is_joystick_input':False},
        'moving_direction_accuracy':float(direction_confusion[:16,:16].trace()/direction_confusion[:16].sum()) if direction_confusion[:16].sum() else None,
        'stopped_recall':float(direction_confusion[16,16]/direction_confusion[16].sum()) if direction_confusion[16].sum() else None,
        'moving_mean_angle_error_degrees':angle_sum/angle_n if angle_n else None,
        'skill_transition_proxies':{str(slot):{'true_positive':int(tp),'false_positive':int(fp),'false_negative':int(fn),
             'precision':float(tp/(tp+fp)) if tp+fp else None,'recall':float(tp/(tp+fn)) if tp+fn else None}
             for slot,(tp,fp,fn) in zip(SLOTS,conf)},'actual_skill_success_metric':False,
        'cooldown_head_enabled':enabled.cpu().tolist() if enabled is not None else None,
        'direction_accuracy_by_role':{str(k):{'samples':n,'accuracy':c/n} for k,(c,n) in per_role.items()},
        'previous_direction_baseline':{'samples':persist_n,'accuracy':persist_ok/persist_n if persist_n else None},
        'paired_previous_direction_comparison':{'samples':persist_n,'model_accuracy':paired_correct/persist_n if persist_n else None,
            'baseline_accuracy':persist_ok/persist_n if persist_n else None,
            'model_minus_baseline':(paired_correct-persist_ok)/persist_n if persist_n else None},
        'paired_comparison_by_role':{str(k):{'samples':n,'model_accuracy':c/n,'baseline_accuracy':p/n,'model_minus_baseline':(c-p)/n}
            for k,(n,c,p) in role_paired.items()},
        'effect_slot_given_event':{'samples':effect_count,'accuracy':effect_correct/effect_count if effect_count else None,
            'negative_log_likelihood':effect_nll/effect_count if effect_count else None,'cast_or_hit_accuracy':False}}


def train_once(source,output,device,epochs=8):
    path=source/'observer/demonstrations.jsonl.zst'
    if not path.exists():return {'status':'waiting_for_observation_journal'}
    config_path=source/'config.json'
    config=json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
    options_path=output/'training-options.json'
    options=json.loads(options_path.read_text(encoding='utf-8')) if options_path.exists() else {}
    from .observer_replay import replay_policy,tag_rows,compatibility_audit,experience_weights,merge_registry
    replay=replay_policy(config)
    from .observer_networks import SCALED_SCHEMA, PROFILES
    architecture=options.get('architecture','legacy')
    if architecture not in ('legacy',*PROFILES):raise ValueError('Unknown observer architecture')
    schema=SCHEMA if architecture=='legacy' else SCALED_SCHEMA
    batch_size=options.get('batch_size',128)
    if type(batch_size) is not int or batch_size not in (32,64,128,256):raise ValueError('Batch size must be 32/64/128/256')
    precision=options.get('precision','fp32')
    if precision not in ('fp32','bf16'):raise ValueError('Precision must be fp32 or bf16')
    if precision=='bf16' and (device.type!='cuda' or not torch.cuda.is_bf16_supported()):
        raise ValueError('BF16 requires a supported CUDA device')
    amp=lambda:torch.autocast('cuda',dtype=torch.bfloat16) if precision=='bf16' else nullcontext()
    enemy_limit=options.get('maximum_teacher_rows_per_source',120000);friendly_limit=options.get('maximum_friendly_rows_per_source',60000)
    if type(enemy_limit) is not int or not 120000<=enemy_limit<=360000:raise ValueError('Teacher row budget outside 120000..360000')
    if type(friendly_limit) is not int or not 60000<=friendly_limit<=180000:raise ValueError('Friendly row budget outside 60000..180000')
    if 'validation_patience' in options and (type(options['validation_patience']) is not int or not 2<=options['validation_patience']<=10):raise ValueError('Validation patience must be 2..10')
    prepared_limit=options.get('maximum_prepared_host_bytes',1024**3)
    if type(prepared_limit) is not int or not 512*1024**2<=prepared_limit<=3*1024**3:
        raise ValueError('Prepared training budget must be 512 MiB..3 GiB')
    teacher_heroes=tuple(config.get('teacher_hero_ids',HEROES))
    if len(teacher_heroes)!=5 or any(type(h) is not int or not 0<h<512 for h in teacher_heroes):raise ValueError('Invalid teacher roster')
    save(output/'training-progress-live.json',{'stage':'loading_observation_journals','checked_unix_s':time.time(),
        'maximum_teacher_rows_per_source':enemy_limit,'maximum_friendly_rows_per_source':friendly_limit})
    primary_enemy=min(enemy_limit,replay.get('primary_teacher_rows',enemy_limit)) if replay else enemy_limit
    primary_friendly=min(friendly_limit,replay.get('primary_friendly_rows',friendly_limit)) if replay else friendly_limit
    events=update_evidence(source,output)
    rows=load_samples(path,max_rows=primary_enemy,teacher_heroes=teacher_heroes,
        allow_actual_spectator_heroes=config.get('observation_mode')=='spectator')+other_friendly_samples(source,output,max_rows=primary_friendly)
    rows,integrity=integrity_filter(source,rows)
    if replay:tag_rows(rows,replay['primary_tier'])
    inherited_splits={}
    inherited_registries=[]
    loaded_sources=[{'source':str(source),'rows':len(rows),**({'experience_tier':replay['primary_tier'],
        'maximum_teacher_rows':primary_enemy,'maximum_friendly_rows':primary_friendly} if replay else {})}]
    for history in config.get('demonstration_history_sources',[]):
        hs,ho=Path(history['source']),Path(history['output'])
        history_config=json.loads((hs/'config.json').read_text(encoding='utf-8')) if (hs/'config.json').exists() else {}
        history_teacher=tuple(history_config.get('teacher_hero_ids',HEROES))
        history_enemy=min(enemy_limit,history.get('maximum_teacher_rows',enemy_limit))
        history_friendly=min(friendly_limit,history.get('maximum_friendly_rows',friendly_limit))
        hr=load_samples(hs/'observer/demonstrations.jsonl.zst',max_rows=history_enemy,teacher_heroes=history_teacher,
            allow_actual_spectator_heroes=history_config.get('observation_mode')=='spectator')
        he=update_evidence(hs,ho);hr+=other_friendly_samples(hs,ho,max_rows=history_friendly)
        hr,hi=integrity_filter(hs,hr)
        if replay:tag_rows(hr,history.get('experience_tier'))
        rows=hr+rows;events=he+events
        loaded_sources.append({'source':str(hs),'rows':len(hr),**({'experience_tier':history['experience_tier'],
            'maximum_teacher_rows':history_enemy,'maximum_friendly_rows':history_friendly} if replay else {})})
        save(output/'training-progress-live.json',{'stage':'loading_history','loaded_sources':loaded_sources,
            'samples_so_far':len(rows),'checked_unix_s':time.time()})
        integrity['ranges']+=hi['ranges'];integrity['active']|=hi['active'];integrity['excluded_samples']+=hi['excluded_samples']
        old_state=ho/'state.json'
        if old_state.exists():inherited_registries.append(json.loads(old_state.read_text(encoding='utf-8')).get('match_splits',{}))
        del hr,he
    integrity['fingerprint']=hashlib.sha256(json.dumps(integrity['ranges'],sort_keys=True).encode()).hexdigest()
    events=[e for e in events if not any(e['match_id']==q['match_id'] and e['first_observed_tick_ms']>=q['from_tick_ms'] and
        (q['active'] or e['first_observed_tick_ms']<=q['to_tick_ms']) for q in integrity['ranges'])]
    reclassification=None
    if config.get('partition_reclassification'):
        from .observer_reclassification import load_receipt,reclassify_rows
        reclassification=load_receipt(Path(__file__).resolve().parents[1],config['partition_reclassification'])
        rows=reclassify_rows(rows,reclassification)
    rows,duplicate_rows=unique_transitions(rows,experience_priority=bool(replay))
    if replay:save(output/'replay-compatibility.json',compatibility_audit(rows))
    # Overlapping snapshots also share effect events. Exact payload duplicates
    # are one observation, not additional evidence for the effect head.
    distinct_events={json.dumps(e,sort_keys=True,separators=(',',':')):e for e in events}
    events=list(distinct_events.values())
    rows=add_motion_history(enrich_samples(rows,events));windows=make_windows(rows,compact=True)
    if integrity['active']:return {'status':'waiting_for_capture_integrity_recovery','integrity':integrity}
    state_path=output/'state.json';state=json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {'match_splits':{},'batches':0}
    for inherited in inherited_registries:
        if reclassification:
            from .observer_reclassification import reclassify_registry
            reclassify_registry(rows,inherited,reclassification)
        merge_registry(inherited_splits,inherited)
    initial=Path(config.get('initial_observation_candidate',str(output/'latest-candidate.pt')))
    seed_state=initial.parent/'state.json'
    if not state_path.exists() and seed_state.is_file():
        inherited=json.loads(seed_state.read_text(encoding='utf-8')).get('match_splits',{})
        if reclassification:reclassify_registry(rows,inherited,reclassification)
        for key,value in inherited.items():
            if key in inherited_splits and inherited_splits[key]!=value:raise ValueError('Seed/history partition conflict')
            inherited_splits[key]=value
    if not state_path.exists():state['match_splits'].update(inherited_splits)
    if reclassification:
        from .observer_reclassification import reclassify_registry
        reclassify_registry(rows,state['match_splits'],reclassification)
    turn_multiplier=options.get('direction_turn_weight',1.)
    if type(turn_multiplier) not in (int,float) or not 1<=turn_multiplier<=3:raise ValueError('Turn weight must be 1..3')
    recipe='train-role-balanced-v1-multimetric-v1'+(f'-turn{turn_multiplier:g}-lr{options.get("warm_learning_rate",3e-4):g}' if turn_multiplier!=1 or 'warm_learning_rate' in options else '')
    if reclassification:recipe+='-reclassification-'+reclassification['receipt_sha256'][:12]
    if replay:recipe+='-experience-'+hashlib.sha256(json.dumps(replay,sort_keys=True).encode()).hexdigest()[:12]
    fingerprint=hashlib.sha256((schema+architecture+precision+str(batch_size)+recipe+integrity['fingerprint']+json.dumps([(r['match_id'],r['actor_identity'],r['to_tick_ms']) for r in rows],separators=(',',':'))).encode()).hexdigest()
    if state.get('sample_fingerprint')==fingerprint:return {'status':'waiting_for_new_demonstrations','samples':len(rows),'completed_batches':state['batches']}
    registry=assign_splits(rows,state['match_splits']);parts=defaultdict(list)
    closed={json.loads(p.read_text(encoding='utf-8')).get('observer_match_id') for p in (source/'observer/matches').glob('*/manifest.json')
            if json.loads(p.read_text(encoding='utf-8')).get('status')=='closed'}
    for history in config.get('demonstration_history_sources',[]):
        for path in (Path(history['source'])/'observer/matches').glob('*/manifest.json'):
            value=json.loads(path.read_text(encoding='utf-8'))
            if value.get('status')=='closed':closed.add(value.get('observer_match_id'))
    for i,w in enumerate(windows):
        r=rows[w[-1]];part=registry[r['match_id']]
        if part=='train' or r['match_id'] in closed:parts[part].append(i)
    if len(parts['train'])<128:
        return {'status':'waiting_for_128_training_windows','samples':len(rows),'windows':len(windows),'train_windows':len(parts['train'])}
    torch.manual_seed(20261020);model=create_policy(teacher_heroes,architecture).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4,fused=device.type=='cuda')
    checkpoint=output/'latest-candidate.pt';warm=False;prior={}
    seed=checkpoint if checkpoint.exists() else Path(config.get('initial_observation_candidate',str(checkpoint)))
    if seed.exists():
        prior=torch.load(seed,map_location=device,weights_only=True)
        if prior['schema'] not in (SCHEMA,SCALED_SCHEMA,'native-observer-temporal-policy-v1','native-observer-temporal-policy-v2'):raise ValueError('Checkpoint schema changed')
        if prior['schema']==schema and prior.get('architecture','legacy')==architecture and prior.get('integrity_fingerprint')==integrity['fingerprint'] and tuple(prior.get('teacher_hero_ids',()))==teacher_heroes:
            model.load_state_dict(prior['model']);optimizer.load_state_dict(prior['optimizer']);warm=True
        prior.pop('model',None);prior.pop('optimizer',None)
    if 'warm_learning_rate' in options:
        rate=options['warm_learning_rate']
        if type(rate) not in (int,float) or not 1e-5<=rate<=3e-4:raise ValueError('Fine-tuning learning rate must be 1e-5..3e-4')
        for group in optimizer.param_groups:group['lr']=rate
    balanced=role_weights(rows,windows,parts['train'])
    tier_factors={};replay_report=None
    if replay:
        tier_factors,replay_report=experience_weights(rows,windows,parts['train'],balanced,replay)
        save(output/'replay-training-mixture.json',replay_report)
    positives=np.zeros(len(SLOTS));negatives=np.zeros(len(SLOTS))
    weighted_positives=np.zeros(len(SLOTS));weighted_negatives=np.zeros(len(SLOTS))
    for i in parts['train']:
        r=rows[windows[i][-1]];k=np.asarray(r['skill_transition_known']);y=np.asarray(r['skill_transition_labels'])
        positives+=k*y;negatives+=k*(1-y)
        if replay:
            factor=balanced[r['role_id']]*tier_factors[r['training_experience_tier']]
            weighted_positives+=factor*k*y;weighted_negatives+=factor*k*(1-y)
    pw=torch.tensor(np.clip((weighted_negatives if replay else negatives)/np.maximum(weighted_positives if replay else positives,1),1,30),dtype=torch.float32,device=device)
    enabled=torch.tensor(positives>=8,dtype=torch.bool,device=device)
    trained_pairs=sorted({(rows[windows[i][-1]]['role_id'],rows[windows[i][-1]]['hero_id']) for i in parts['train']})
    preparation={'backend':'on_demand_python','enabled':False}
    if config.get('training_acceleration',{}).get('prepared_batches',True):
        from .prepared_training import PreparedSamples
        try:
            prepared=PreparedSamples(rows,windows,device,MACROS,maximum_host_bytes=prepared_limit)
            probes=sorted({0,len(windows)//2,len(windows)-1})
            expected=tensor_batch(rows,windows,probes,device);actual=tensor_batch(prepared,windows,probes,device)
            if not all(torch.equal(a,b) for a,b in zip(expected,actual)):raise RuntimeError('Prepared device batch differs from original tensors')
            prepared.report['device_tensor_equality_probe_passed']=True
            rows=prepared
            preparation={'enabled':True,**rows.report}
        except (ValueError,torch.OutOfMemoryError) as exc:
            preparation['fallback_reason']=str(exc)
    save(output/'training-progress-live.json',{'stage':'prepared_training_rows','preparation':preparation,
        'samples':len(rows),'train_windows':len(parts['train']),'checked_unix_s':time.time()})
    before={'validation':evaluate(model,rows,windows,parts['validation'],device,enabled),
            'test':evaluate(model,rows,windows,parts['test'],device,enabled)}
    number=state['batches']+1;directory=output/f'batch-{number:06d}';directory.mkdir()
    best=None;best_score=float('inf');history=[]
    if parts['validation']:
        model.eval();value=0.
        with torch.no_grad():
            for start in range(0,len(parts['validation']),256):
                ix=parts['validation'][start:start+256];b=tensor_batch(rows,windows,ix,device)
                value+=float(losses(model(*b[:4]),b,pw,enabled))*len(ix)
        best_score=value/len(parts['validation'])
        torch.save({'schema':schema,'architecture':architecture,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
            'teacher_hero_ids':list(teacher_heroes),'integrity_fingerprint':integrity['fingerprint'],
            'trained_role_hero_pairs':prior.get('trained_role_hero_pairs',[]) if warm else [],
            'controls_device':False,'selected_epoch':0},directory/'candidate.pt')
    batch_started=time.perf_counter()
    stale_epochs=0
    for epoch in range(epochs):
        epoch_started=time.perf_counter()
        model.train();order=np.random.default_rng(20261020+number*100+epoch).permutation(parts['train']);total=0
        total=torch.zeros((),device=device)
        for start in range(0,len(order),batch_size):
            if (output/'STOP_TRAINING').exists():return {'status':'stopped_by_request','controls_device':False}
            b=tensor_batch(rows,windows,order[start:start+batch_size],device);optimizer.zero_grad(set_to_none=True)
            weight=torch.tensor([balanced[rows[windows[int(i)][-1]]['role_id']]*
                (tier_factors[rows[windows[int(i)][-1]]['training_experience_tier']] if replay else 1.)
                for i in order[start:start+batch_size]],device=device)
            direction_weights=None
            if turn_multiplier!=1:
                import math
                modifiers=[]
                for i in order[start:start+batch_size]:
                    row=rows[windows[int(i)][-1]];motion=row.get('motion_history',[0.]*8);direction=row['direction_proxy']
                    previous_direction=16 if motion[2] else round(math.atan2(motion[1],motion[0])*16/(2*math.pi))%16
                    modifiers.append(turn_multiplier if motion[3] and direction is not None and direction!=previous_direction else 1.)
                direction_weights=torch.tensor(modifiers,device=device)
            with amp():loss=losses(model(*b[:4]),b,pw,enabled,weight,direction_weights)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step();total+=loss.detach().float()*len(b[0])
            if start%8192==0:
                save(output/'training-progress-live.json',{'stage':'training','epoch':epoch+1,'epochs':epochs,
                    'batch':number,'visited_train_windows':min(start+batch_size,len(order)),
                    'train_windows':len(order),'preparation':preparation,
                    'architecture':architecture,'precision':precision,
                    'train_windows_per_second':min(start+batch_size,len(order))/max(.001,time.perf_counter()-epoch_started),
                    'checked_unix_s':time.time()})
        score=float(total)/len(order);history.append({'epoch':epoch+1,'training_loss':score})
        if parts['validation']:
            model.eval();value=0
            with torch.no_grad():
                for start in range(0,len(parts['validation']),256):
                    ix=parts['validation'][start:start+256];b=tensor_batch(rows,windows,ix,device)
                    value+=float(losses(model(*b[:4]),b,pw,enabled))*len(ix)
            score=value/len(parts['validation']);history[-1]['validation_loss']=score
        if score<best_score:
            stale_epochs=0
            best_score=score
            best={'schema':schema,'architecture':architecture,'model':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                  'optimizer':optimizer.state_dict(),'slot_order':list(SLOTS),'window':WINDOW,'source':str(source),
                  'batch':number,'controls_device':False,'sample_fingerprint':fingerprint,'selection_partition':'validation' if parts['validation'] else 'training_only'}
            best['selected_epoch']=epoch+1
            best['integrity_fingerprint']=integrity['fingerprint']
            best['teacher_hero_ids']=list(teacher_heroes)
            best['trained_role_hero_pairs']=[list(v) for v in trained_pairs]
            # Serialize optimizer at the selected epoch, without retaining GPU graphs.
            torch.save(best,directory/'candidate.pt')
        else:stale_epochs+=1
        history[-1]['epoch_seconds']=time.perf_counter()-epoch_started
        if parts['validation'] and options.get('validation_patience') and stale_epochs>=options['validation_patience']:break
    selected=torch.load(directory/'candidate.pt',map_location=device,weights_only=True);model.load_state_dict(selected['model'])
    report={'schema':schema,'architecture':architecture,'precision':precision,'batch_size':batch_size,
        'status':'trained_shadow_only','device':str(device),'batch':number,
        'observation_mode':config.get('observation_mode','player_match'),
        'spectator_samples':sum(r.get('observation_mode')=='spectator' for r in rows),
        'spectator_segments_share_session_partition':True,
        'samples':len(rows),'windows':{k:len(v) for k,v in parts.items()},'warm_started':warm,
        'parameters':sum(p.numel() for p in model.parameters()),'epochs':history,
        'batch_preparation':preparation,'training_and_epoch_validation_seconds':time.perf_counter()-batch_started,
        'sample_capacity_per_source':{'teacher':enemy_limit,'other_friendly':friendly_limit},
        'loaded_observation_sources':loaded_sources,
        'experience_replay':replay_report,
        'duplicate_history_transitions_removed':duplicate_rows,
        'direction_turn_training_weight':turn_multiplier,'effective_learning_rate':optimizer.param_groups[0]['lr'],
        'all_validation_and_test_samples_unweighted':True,'validation_early_stopping_used':bool(parts['validation'] and options.get('validation_patience')),
        'training_recipe':recipe,'train_only_role_loss_weights':balanced,'all_train_windows_visited_each_epoch':True,
        'trained_role_hero_pairs':selected.get('trained_role_hero_pairs',[]),
        'validation':evaluate(model,rows,windows,parts['validation'],device,enabled),
        'test':evaluate(model,rows,windows,parts['test'],device,enabled),
        'selected_epoch':selected.get('selected_epoch'),
        'before_training':before,
        'skill_training_positives':positives.astype(int).tolist(),'skill_training_negatives':negatives.astype(int).tolist(),
        'skill_class_balance_experience_weighted':bool(replay),
        'cooldown_heads_enabled':enabled.cpu().tolist(),'negative_only_skill_training_blocked':True,
        'observed_attributable_effect_events':len(events),
        'effect_training_windows':sum(bool(sum(rows[windows[i][-1]].get('effect_slot_counts',[]))) for i in parts['train']),
        'effect_head_semantics':'conditional_skill_slot_given_observed_buff_effect_not_cast_probability',
        'training_actor_identities':[list(k) for k in sorted({tuple(r['actor_identity']) for r in rows})],
        'generic_friendly_unknown_role_not_mixed_into_role_specialists':True,
        'skill_slot_order':list(SLOTS),'match_splits':registry,'whole_match_partitioning':True,
        'teacher_hero_ids':list(teacher_heroes),'student_hero_ids':list(HEROES),
        'cross_hero_skill_transfer_automatically_enabled':False,
        'heldout_requires_closed_recording':True,'heldout_coverage_verified':False,
        'controls_device':False,'win_rate_verified':False,'actual_enemy_inputs_observed':False,
        'deployment_rejections':['transition_proxies_not_verified_inputs','no_controlled_policy_win_rate'],
        'capture_integrity':integrity,'weights_reset_after_new_integrity_exclusion':checkpoint.exists() and not warm,
        'completed_unix_s':time.time()}
    if reclassification:
        report['partition_reclassification']=reclassification
        report['previous_holdout_group_independence_retired']=True
    save(directory/'evaluation.json',report)
    publish_checkpoint(directory/'candidate.pt',checkpoint)
    report['checkpoint_sha256']=checkpoint_digest(checkpoint)
    state.update(batches=number,sample_fingerprint=fingerprint);save(state_path,state);save(output/'latest-training.json',report)
    publish_progress(source,output,report)
    return report


def publish_progress(source,output,report):
    independent=report['validation'].get('samples',0)>0 or report['test'].get('samples',0)>0
    before=report['before_training'];history=report['epochs']
    progress={'batch':report['batch'],'device':report['device'],'parameters':report['parameters'],
        'training_actors':report['training_actor_identities'],'windows':report['windows'],
        'effect_events':report['observed_attributable_effect_events'],'effect_training_windows':report['effect_training_windows'],
        'negative_only_skill_training_blocked':True,'independent_validation_available':independent,
        'ability_improvement_verified':False,'before':before,'after':{k:report[k] for k in ('validation','test')},
        'source':str(source),'completed_unix_s':report['completed_unix_s']}
    save(output/'progress.json',progress)
    lines=['# 对局与观战观察训练进度','',f'批次 {report["batch"]}；设备 {report["device"]}；参数 {report["parameters"]:,}。',
        '',f'本批数据包含 {len(report["training_actor_identities"])} 名非本账号英雄；训练窗口 {report["windows"].get("train",0):,}。',
        f'可归因技能相关效果事件 {report["observed_attributable_effect_events"]} 条；用于效果槽位预测的训练窗口 {report["effect_training_windows"]} 个。',
        '',f'本批训练损失：{history[0]["training_loss"]:.4f} → {history[-1]["training_loss"]:.4f}。此项仅衡量对训练数据的拟合。',
        '',f'冷却跃迁正样本：{report["skill_training_positives"]}；对应训练头启用：{report["cooldown_heads_enabled"]}。',
        '只有负样本的冷却训练头已屏蔽，避免把观测缺失学成不放技能。效果头预测在观察到技能相关效果时的槽位分布，不是释放或命中概率。',
        '', '独立整局对照：'+('已有独立验证/测试记录，下面列出同一留出集的训练前后结果。' if independent else '尚无独立验证或测试局，暂不能证明实战能力进步。')]
    for part in ('validation','test'):
        lines+=['',f'{part} 训练前：`{json.dumps(before[part],ensure_ascii=False)}`。',
                f'{part} 训练后：`{json.dumps(report[part],ensure_ascii=False)}`。']
    lines+=['','新 GPU 候选仍为旁路；当前设备控制器与记录状态见运行指针。']
    (output/'PROGRESS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda');parser.add_argument('--epochs',type=int,default=8)
    parser.add_argument('--once',action='store_true');args=parser.parse_args()
    if not 1<=args.epochs<=60:parser.error('Epochs must be 1..60')
    args.output.mkdir(parents=True,exist_ok=True);device=training_device(args.device);torch.set_num_threads(2)
    save(args.output/'resource-policy.json',{'priority':lower_training_priority(),'device':str(device),
        'sample_archive_discarded':False,'resident_training_rows_maximum':120000,
        'training_sample_layout':'binary64_dense_payloads_v1','row_field_names_interned':True,
        'batch_host_dtype_matches_model':True,'sample_values_quantized':False})
    while not (args.output/'STOP_TRAINING').exists():
        try:
            budget=training_budget(args.source,device)
            options_path=args.output/'training-options.json'
            options=json.loads(options_path.read_text(encoding='utf-8')) if options_path.exists() else {}
            epochs=options.get('epochs_per_batch',args.epochs)
            if type(epochs) is not int or not 1<=epochs<=60:raise ValueError('Epoch budget must be 1..60')
            report=train_once(args.source,args.output,device,epochs) if budget['ready'] else {'status':'resource_pressure_paused',**budget}
            save(args.output/'worker-status.json',{**report,'checked_unix_s':time.time()})
        except Exception as exc:
            save(args.output/'worker-status.json',{'status':'error','error':f'{type(exc).__name__}: {exc}','checked_unix_s':time.time()})
            if args.once:raise
        if args.once:break
        if (args.source/'summary.json').exists():break
        time.sleep(30)


if __name__=='__main__':main()
