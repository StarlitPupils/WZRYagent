"""Train a bounded residual on existing train groups; no test inference or inputs."""
import argparse,gc,json,hashlib,time,sys,psutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.runtime_threads import configure_cpu_threads
configure_cpu_threads(training=True)
import numpy as np
import torch
from torch.nn import functional as F
from hok_ai.atomic_json import save
from hok_ai.bot_observer_training import (load_samples,integrity_filter,unique_transitions,add_motion_history,
    make_windows,tensor_batch,policy_from_checkpoint,checkpoint_digest,MACROS)
from hok_ai.bot_observer import HEROES
from hok_ai.bot_skill_effects import other_friendly_samples,enrich_samples
from hok_ai.effect_journal import read_effect_events
from hok_ai.observer_replay import tag_rows
from hok_ai.observer_reclassification import load_receipt,reclassify_rows
from hok_ai.prepared_training import PreparedSamples
from hok_ai.training_resources import lower_training_priority,training_budget
from hok_ai.motion_corrector import MotionCorrector,previous_classes,direction_summary,promotion_check,enrich_owned_samples,SCHEMA

def read(p):return json.loads(Path(p).read_text('utf-8'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--train-per-tier',type=int,default=80000);p.add_argument('--epochs',type=int,default=8)
    a=p.parse_args()
    if not 1000<=a.train_per_tier<=200000 or not 1<=a.epochs<=12:raise ValueError('Bounded pilot budget required')
    if a.output.exists():raise ValueError('New experiment output required')
    a.output.mkdir(parents=True);started=time.perf_counter();lower_training_priority();torch.set_num_threads(2)
    device=torch.device('cuda');base_path=a.training/'latest-candidate.pt';report=read(a.training/'latest-training.json')
    sha=checkpoint_digest(base_path)
    if sha!=report['checkpoint_sha256']:raise ValueError('Frozen teacher hash mismatch')
    source=Path(report['loaded_observation_sources'][0]['source']);cfg=read(source/'config.json')
    budget=training_budget(source,device)
    if not budget['ready']:raise RuntimeError('Resource guard: '+str(budget['reasons']))
    def progress(stage,**kw):save(a.output/'progress.json',dict(stage=stage,controls_device=False,checked_unix_s=time.time(),**kw))
    progress('loading_frozen_training_snapshot')
    caches={str(source.resolve()):a.training}
    caches.update({str(Path(h['source']).resolve()):Path(h['output']) for h in cfg.get('demonstration_history_sources',[])})
    rows=[];events=[];ranges=[];proof={};closed=set();duplicates=0
    receipt=load_receipt(ROOT,cfg['partition_reclassification']) if cfg.get('partition_reclassification') else None
    def retain(path):
        s=path.stat();proof[str(path.resolve())]=[s.st_size,s.st_mtime_ns]
    for n,item in enumerate(report['loaded_observation_sources']):
        if (a.output/'STOP_TRAINING').exists():return
        if psutil.virtual_memory().available<2*1024**3:raise RuntimeError('Preparation stopped below 2 GiB available host memory')
        hs=Path(item['source']);ho=caches[str(hs.resolve())];hc=read(hs/'config.json')
        for file in ('config.json','observer/demonstrations.jsonl.zst','observer/player-transitions.jsonl.zst','observer/capture-integrity-events.jsonl'):
            if (hs/file).exists():retain(hs/file)
        hr=load_samples(hs/'observer/demonstrations.jsonl.zst',max_rows=item['maximum_teacher_rows'],
            teacher_heroes=tuple(hc.get('teacher_hero_ids',HEROES)),allow_actual_spectator_heroes=hc.get('observation_mode')=='spectator')
        hr+=other_friendly_samples(hs,ho,max_rows=item['maximum_friendly_rows'])
        hr,integrity=integrity_filter(hs,hr)
        if integrity['active'] or len(hr)!=item['rows']:raise ValueError('Source integrity or snapshot changed')
        if receipt:hr=reclassify_rows(hr,receipt)
        ranges+=integrity['ranges'];tag_rows(hr,item['experience_tier'])
        # Same prepend/first-occurrence order as the completed trainer, but
        # release exact repeats after each source rather than keep all copies.
        rows,removed=unique_transitions(hr+rows,experience_priority=True);duplicates+=removed
        del hr;gc.collect()
        ep=ho/'observed-skill-effects.jsonl'
        if ep.exists():retain(ep);events=read_effect_events(ep)+events
        for mp in (hs/'observer/matches').glob('*/manifest.json'):
            retain(mp);m=read(mp)
            if m.get('status')=='closed':closed.add(m['observer_match_id'])
        progress('loading_frozen_training_snapshot',sources_loaded=n+1,total_sources=len(report['loaded_observation_sources']),rows=len(rows),
                 available_host_bytes=psutil.virtual_memory().available,process_rss_bytes=psutil.Process().memory_info().rss)
    rows,removed=unique_transitions(rows,experience_priority=True);duplicates+=removed
    if len(rows)!=report['samples']:raise ValueError('Reconstructed unique sample count changed')
    events=[e for e in events if not any(e['match_id']==q['match_id'] and e['first_observed_tick_ms']>=q['from_tick_ms'] and
        (q['active'] or e['first_observed_tick_ms']<=q['to_tick_ms']) for q in ranges)]
    events=list({json.dumps(e,sort_keys=True,separators=(',',':')):e for e in events}.values())
    progress('building_windows',rows=len(rows))
    # This process owns the freshly decoded dictionaries. No source archive or
    # other consumer sees these objects; derived values match the copy path.
    rows=add_motion_history(enrich_owned_samples(rows,events),in_place=True);windows=make_windows(rows,compact=True)
    train={'professional':[],'historical':[]};validation=[]
    for i,w in enumerate(windows):
        r=rows[w[-1]];part=report['match_splits'][r['match_id']]
        if part=='train':train[r['training_experience_tier']].append(i)
        elif part=='validation' and r['match_id'] in closed:validation.append(i)
    if len(validation)!=report['windows']['validation'] or sum(map(len,train.values()))!=report['windows']['train']:
        raise ValueError('Frozen split reconstruction differs')
    rng=np.random.default_rng(20261024);selected=[];selected_tiers=[]
    for tier in ('professional','historical'):
        ix=sorted(rng.choice(train[tier],min(a.train_per_tier,len(train[tier])),replace=False).tolist())
        selected+=ix;selected_tiers +=[tier]*len(ix)
    ntrain=len(selected);selected+=validation;parts=np.r_[np.zeros(ntrain,dtype=np.int8),np.ones(len(validation),dtype=np.int8)]
    # Keep complete 16-transition inputs; never rebuild history after sampling.
    remap={};subset=[];mapped=[];meta=[]
    for i in selected:
        r=rows[windows[i][-1]];meta.append((r['hero_id'],r['role_id'],r['training_experience_tier'],r['match_id']))
        w=[]
        for old in windows[i]:
            key=int(old)
            if key not in remap:remap[key]=len(subset);subset.append(rows[key])
            w.append(remap[key])
        mapped.append(w)
    del rows,windows,events,remap,train;gc.collect()
    rows=subset;windows=np.asarray(mapped,dtype=np.int64);del subset,mapped
    progress('preparing_teacher_inference',training_windows=ntrain,validation_windows=len(validation),referenced_rows=len(rows))
    prepared=PreparedSamples(rows,windows,device,MACROS,maximum_host_bytes=3*1024**3)
    base=policy_from_checkpoint(torch.load(base_path,map_location='cpu',weights_only=True)).to(device).eval()
    for parameter in base.parameters():parameter.requires_grad_(False)
    x=[];roles=[];logits=[];labels=[]
    with torch.no_grad():
        for start in range(0,len(windows),128):
            if (a.output/'STOP_TRAINING').exists():return
            b=tensor_batch(prepared,windows,list(range(start,min(start+128,len(windows)))),device)
            x.append(b[0][:,-1].cpu().numpy());roles.append(b[1].cpu().numpy());labels.append(b[4].cpu().numpy())
            logits.append(base(*b[:4])[0].float().cpu().numpy())
            if start%4096==0:progress('frozen_teacher_inference',completed_windows=start,total_windows=len(windows),test_windows_read=0)
    x,roles,labels,logits=map(np.concatenate,(x,roles,labels,logits))
    del prepared,base,rows,windows;gc.collect();torch.cuda.empty_cache()
    previous=previous_classes(torch.from_numpy(x)).numpy();heroes=roles[:,1]
    weights=np.zeros(len(x),dtype=np.float32);train_known=(parts==0)&(labels>=0)
    role_counts={r:int(((roles[:ntrain,0]==r)&train_known[:ntrain]).sum()) for r in np.unique(roles[:ntrain,0])}
    role_weight={r:float(np.clip(train_known.sum()/(len(role_counts)*n),.25,4.)) for r,n in role_counts.items() if n}
    tiers=np.asarray(selected_tiers+['validation']*len(validation));masses={}
    for tier,target in [('professional',.8),('historical',.2)]:
        mask=train_known&(tiers==tier);raw=np.asarray([role_weight.get(r,0.) for r in roles[mask,0]],dtype=np.float32)
        if not raw.size or raw.sum()==0:raise ValueError('Both tiers need labeled training windows')
        weights[mask]=raw*(train_known.sum()*target/raw.sum());masses[tier]=float(weights[mask].sum()/train_known.sum())
    np.savez_compressed(a.output/'frozen-direction-cache.npz',features=x,roles=roles,teacher_logits=logits,labels=labels,partition=parts,weights=weights)
    save(a.output/'cache-provenance.json',dict(checkpoint_sha256=sha,training_windows=ntrain,validation_windows=len(validation),
        gradient_groups=sorted({m[3] for m,p in zip(meta,parts) if p==0}),validation_groups=sorted({m[3] for m,p in zip(meta,parts) if p==1}),
        test_inference_windows=0,training_mass=masses,full_snapshot_rows=report['samples'],duplicate_rows_removed=duplicates,source_stats=proof))
    valid=parts==1;vix=np.flatnonzero(valid);teacher=direction_summary(labels[valid],logits[valid].argmax(-1),previous[valid],heroes[valid])
    tensors=[torch.as_tensor(v,device=device) for v in (x,roles,logits,labels,weights)]
    torch.manual_seed(20261024);model=MotionCorrector().to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    def assess():
        model.eval();pred=[];total=0.;count=0
        with torch.no_grad():
            for start in range(0,len(vix),2048):
                ix=torch.as_tensor(vix[start:start+2048],device=device);d=model(tensors[0][ix],tensors[1][ix],tensors[2][ix]);y=tensors[3][ix];known=y>=0
                pred.append(d.argmax(-1).cpu().numpy());total+=float(F.cross_entropy(d[known],y[known],reduction='sum'));count+=int(known.sum())
        score=direction_summary(labels[valid],np.concatenate(pred),previous[valid],heroes[valid]);score['nll']=total/max(1,count)
        return score
    initial=assess();history=[];best=None;best_key=None;best_epoch=0
    for epoch in range(a.epochs):
        if (a.output/'STOP_TRAINING').exists():return
        model.train();order=rng.permutation(np.flatnonzero(train_known));loss_total=0.;weight_total=0.
        for start in range(0,len(order),1024):
            ix=torch.as_tensor(order[start:start+1024],device=device);optimizer.zero_grad(set_to_none=True)
            d=model(tensors[0][ix],tensors[1][ix],tensors[2][ix]);w=tensors[4][ix];loss=(F.cross_entropy(d,tensors[3][ix],reduction='none')*w).sum()/w.sum()
            loss.backward();nnorm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            loss_total+=float(loss.detach())*len(ix);weight_total+=len(ix)
        score=assess();verdict=promotion_check(score,teacher);key=(verdict['passed'],-score['nll'])
        if best_key is None or key>best_key:
            best_key=key;best=score;best_epoch=epoch+1
            torch.save(dict(schema=SCHEMA,model=model.state_dict(),base_checkpoint=str(base_path.resolve()),base_checkpoint_sha256=sha,
                selected_epoch=best_epoch,controls_device=False),a.output/'candidate.pt')
        history.append(dict(epoch=epoch+1,training_loss=loss_total/weight_total,validation=score,promotion=verdict))
        progress('training_residual',epoch=epoch+1,epochs=a.epochs,latest=history[-1])
    for file,signature in proof.items():
        s=Path(file).stat()
        if [s.st_size,s.st_mtime_ns]!=signature:raise ValueError('Training input changed during experiment')
    if checkpoint_digest(base_path)!=sha:raise ValueError('Frozen teacher changed')
    result=dict(schema=SCHEMA,status='completed_offline_candidate',base_checkpoint_sha256=sha,parameters=sum(p.numel() for p in model.parameters()),
        training_windows=ntrain,validation_windows=len(validation),test_inference_windows=0,base_weights_updated=False,controls_device=False,
        initial_validation=initial,teacher_validation=teacher,selected_validation=best,selected_epoch=best_epoch,epochs=history,
        promotion=promotion_check(best,teacher),training_mass=masses,elapsed_seconds=time.perf_counter()-started,
        candidate_sha256=checkpoint_digest(a.output/'candidate.pt'),validation_is_historical=True,new_professional_validation_used=False,
        candidate_checkpoint_type='residual_sidecar_requires_frozen_teacher_not_drop_in_observer_checkpoint',completed_unix_s=time.time())
    save(a.output/'report.json',result);progress('completed_offline_candidate',report=str(a.output/'report.json'))
    print(json.dumps({k:v for k,v in result.items() if k not in ('epochs','initial_validation','teacher_validation','selected_validation')},ensure_ascii=False))

if __name__=='__main__':
    try:main()
    except Exception as exc:
        if '--output' in sys.argv:
            directory=Path(sys.argv[sys.argv.index('--output')+1])
            if directory.is_dir():save(directory/'failure.json',dict(error=type(exc).__name__+': '+str(exc),controls_device=False,checked_unix_s=time.time()))
        raise
