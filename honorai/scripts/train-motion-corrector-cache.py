"""Two predeclared residual ablations from an owned, frozen train/validation cache."""
import argparse,json,time,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.runtime_threads import configure_cpu_threads
configure_cpu_threads(training=True)
import numpy as np
import torch
from torch.nn import functional as F
from hok_ai.atomic_json import save
from hok_ai.motion_corrector import MotionCorrector,previous_classes,direction_summary,promotion_check,SCHEMA
from hok_ai.motion_objectives import EventMotionCorrector,EVENT_SCHEMA,motion_events,event_class_weights,circular_cost,scene_scores
from hok_ai.bot_observer_training import checkpoint_digest
from hok_ai.training_resources import lower_training_priority

def read(p):return json.loads(Path(p).read_text('utf-8'))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--objectives',action='store_true',help='Fixed circular and motion-event objective ablations');a=p.parse_args()
    cache=a.cache.resolve();out=a.output.resolve()
    if not cache.is_relative_to(ROOT/'runs') or not out.is_relative_to(ROOT/'runs') or out.exists():raise ValueError('New owned output and existing owned cache required')
    out.mkdir(parents=True);started=time.perf_counter();lower_training_priority();torch.set_num_threads(2);device=torch.device('cuda')
    report=read(cache/'report.json');provenance=read(cache/'cache-provenance.json');plan=read(cache/'experiment-plan.json')
    if report['status']!='completed_offline_candidate' or report['test_inference_windows']!=0:raise ValueError('Completed test-free cache required')
    base_path=Path(plan['base_checkpoint']);sha=checkpoint_digest(base_path)
    if sha!=report['base_checkpoint_sha256'] or sha!=provenance['checkpoint_sha256']:raise ValueError('Frozen teacher changed')
    if set(provenance['gradient_groups'])&set(provenance['validation_groups']):raise ValueError('Gradient and validation groups overlap')
    cache_file=cache/'frozen-direction-cache.npz';cache_sha=checkpoint_digest(cache_file)
    with np.load(cache_file,allow_pickle=False) as data:
        x=data['features'];roles=data['roles'];logits=data['teacher_logits'];labels=data['labels'];parts=data['partition'];weights=data['weights']
    ntrain=report['training_windows'];nval=report['validation_windows'];n=plan['maximum_train_windows_per_experience_tier']
    if (len(x)!=ntrain+nval or ntrain!=2*n or not np.all(parts[:ntrain]==0) or not np.all(parts[ntrain:]==1) or
        np.any(weights[ntrain:]!=0)):raise ValueError('Unsupported ordered pilot-cache layout')
    known=(parts==0)&(labels>=0);val=parts==1;vix=np.flatnonzero(val);previous=previous_classes(torch.from_numpy(x)).numpy()
    # Verify the original ordered tier ranges against the recorded role-weight
    # normalization, rather than infer a tier from a label or model prediction.
    counts={r:int((known&(roles[:,0]==r)).sum()) for r in np.unique(roles[:ntrain,0])}
    rw={r:float(np.clip(known.sum()/(len(counts)*count),.25,4.)) for r,count in counts.items() if count}
    tier_masks=[known&(np.arange(len(x))<n),known&(np.arange(len(x))>=n)&(np.arange(len(x))<ntrain)]
    for mask,target in zip(tier_masks,(.8,.2)):
        raw=np.asarray([rw[r] for r in roles[mask,0]],dtype=np.float32);expected=raw*(known.sum()*target/raw.sum())
        if not np.allclose(weights[mask],expected,atol=1e-6):raise ValueError('Cache tier/weight provenance does not reproduce')
    variants=[dict(name='no-prior-conservative',turn_weight=1.,distillation=.5),dict(name='no-prior-turn-aware',turn_weight=3.,distillation=0.)]
    if a.objectives:
        variants=[dict(name='circular-residual',turn_weight=1.,distillation=.5,angular_weight=.15,event_weight=0.),
                  dict(name='event-circular-residual',turn_weight=1.,distillation=.5,angular_weight=.15,event_weight=.3)]
    save(out/'experiment-plan.json',dict(variants=variants,epochs=8,teacher_sha256=sha,cache_sha256=cache_sha,
        test_inference_windows=0,new_professional_validation_used=False,controls_device=False))
    teacher=direction_summary(labels[val],logits[val].argmax(-1),previous[val],roles[val,1]);results=[]
    teacher['by_scene']=scene_scores(labels[val],logits[val].argmax(-1),previous[val],roles[val,1])
    event_labels=motion_events(torch.from_numpy(previous),torch.from_numpy(labels)).numpy()
    save(out/'training-scene-counts.json',{name:int((known&(event_labels==i)).sum()) for i,name in enumerate(
        ('remain_stopped','start_moving','straight','small_turn','large_turn','stop_moving'))})
    tensors=[torch.as_tensor(v,device=device) for v in (x,roles,logits,labels)]
    for variant in variants:
        folder=out/variant['name'];folder.mkdir();torch.manual_seed(20261024)
        event_enabled=bool(variant.get('event_weight'));model=(EventMotionCorrector() if event_enabled else MotionCorrector()).to(device)
        with torch.no_grad():model.prior_strength.fill_(-30.)
        model.prior_strength.requires_grad_(False)
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=3e-4,weight_decay=1e-4)
        w=weights.copy();changed=known&(previous>=0)&(previous!=labels);w[changed]*=variant['turn_weight']
        for mask,target in zip(tier_masks,(.8,.2)):w[mask]*=(known.sum()*target/w[mask].sum())
        wt=torch.as_tensor(w,device=device);rng=np.random.default_rng(20261024);history=[];best=None;key_best=None;best_epoch=None
        event_target=torch.as_tensor(event_labels,device=device);aux_weights=np.zeros_like(w)
        if event_enabled:
            train_event=torch.as_tensor(np.flatnonzero(known),device=device)
            classes=event_class_weights(event_target[train_event],wt[train_event]).cpu().numpy()
            aux_weights=w*classes[np.maximum(event_labels,0)]*(event_labels>=0)
            for mask,target in zip(tier_masks,(.8,.2)):
                mass=aux_weights[mask].sum()
                if not mass:raise ValueError('Both tiers need known motion events')
                aux_weights[mask]*=(known.sum()*target/mass)
        aux_wt=torch.as_tensor(aux_weights,device=device)
        def assess():
            model.eval();pred=[];loss_sum=0.;count=0
            with torch.no_grad():
                for start in range(0,len(vix),2048):
                    ix=torch.as_tensor(vix[start:start+2048],device=device);d=model(tensors[0][ix],tensors[1][ix],tensors[2][ix]);y=tensors[3][ix];k=y>=0
                    pred.append(d.argmax(-1).cpu().numpy());loss_sum+=float(F.cross_entropy(d[k],y[k],reduction='sum'));count+=int(k.sum())
            predicted=np.concatenate(pred);s=direction_summary(labels[val],predicted,previous[val],roles[val,1])
            s['by_scene']=scene_scores(labels[val],predicted,previous[val],roles[val,1]);s['nll']=loss_sum/max(count,1);return s
        initial=assess()
        for epoch in range(8):
            if (out/'STOP_TRAINING').exists():return
            model.train();order=rng.permutation(np.flatnonzero(known));loss_total=0.
            for start in range(0,len(order),1024):
                ix=torch.as_tensor(order[start:start+1024],device=device);optimizer.zero_grad(set_to_none=True)
                if event_enabled:d,event_logits=model.forward_with_events(tensors[0][ix],tensors[1][ix],tensors[2][ix])
                else:d=model(tensors[0][ix],tensors[1][ix],tensors[2][ix])
                weight=wt[ix]
                per=F.cross_entropy(d,tensors[3][ix],reduction='none')
                if variant['distillation']:
                    per=per+variant['distillation']*F.kl_div(F.log_softmax(d,-1),F.softmax(tensors[2][ix],-1),reduction='none').sum(-1)
                if variant.get('angular_weight'):per=per+variant['angular_weight']*circular_cost(d,tensors[3][ix])
                loss=(per*weight).sum()/weight.sum()
                if event_enabled:
                    event_loss=F.cross_entropy(event_logits,event_target[ix],ignore_index=-1,reduction='none')
                    loss=loss+variant['event_weight']*(event_loss*aux_wt[ix]).sum()/aux_wt[ix].sum().clamp_min(1e-8)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();loss_total+=float(loss.detach())*len(ix)
            score=assess();verdict=promotion_check(score,teacher);key=(verdict['passed'],-score['nll'])
            if key_best is None or key>key_best:
                best,key_best,best_epoch=score,key,epoch+1
                torch.save(dict(schema=EVENT_SCHEMA if event_enabled else SCHEMA,model=model.state_dict(),base_checkpoint=str(base_path),base_checkpoint_sha256=sha,
                    selected_epoch=best_epoch,controls_device=False),folder/'candidate.pt')
            history.append(dict(epoch=epoch+1,training_loss=loss_total/len(order),validation=score,promotion=verdict))
            save(out/'progress.json',dict(stage='training_residual',variant=variant['name'],epoch=epoch+1,epochs=8,controls_device=False,checked_unix_s=time.time()))
        result=dict(schema=EVENT_SCHEMA if event_enabled else SCHEMA,status='completed_offline_candidate',variant=variant,parameters=sum(p.numel() for p in model.parameters()),
            base_checkpoint_sha256=sha,training_windows=ntrain,validation_windows=nval,teacher_validation=teacher,initial_validation=initial,
            selected_validation=best,selected_epoch=best_epoch,promotion=promotion_check(best,teacher),epochs=history,test_inference_windows=0,
            new_professional_validation_used=False,base_weights_updated=False,controls_device=False,validation_is_historical=True,
            training_mass={'professional':.8,'historical':.2},hard_direction_labels_changed=False,
            auxiliary_event_weighted=event_enabled,bin_boundary_jitter_verified=False,
            completed_unix_s=time.time(),candidate_sha256=checkpoint_digest(folder/'candidate.pt'))
        save(folder/'report.json',result);results.append(dict(name=variant['name'],report=str(folder/'report.json'),promotion=result['promotion'],selected=best['all']))
    if checkpoint_digest(cache_file)!=cache_sha or checkpoint_digest(base_path)!=sha:raise ValueError('Frozen inputs changed during cached training')
    save(out/'comparison.json',dict(status='completed_cache_ablations',variants=results,cache_sha256=cache_sha,elapsed_seconds=time.perf_counter()-started,
        controls_device=False,base_weights_updated=False,test_inference_windows=0,new_professional_validation_used=False))
    save(out/'progress.json',dict(stage='completed_offline_candidate',controls_device=False,checked_unix_s=time.time()))
    print(json.dumps(results,ensure_ascii=False))

if __name__=='__main__':main()
