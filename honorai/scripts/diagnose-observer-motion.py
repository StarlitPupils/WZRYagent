"""Read-only scene/hero diagnosis of a completed model, without test-set tuning."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.runtime_threads import configure_cpu_threads
configure_cpu_threads(training=True)
import numpy as np
import torch
from hok_ai.atomic_json import save
from hok_ai.bot_observer_training import (load_samples,integrity_filter,unique_transitions,add_motion_history,
    make_windows,tensor_batch,policy_from_checkpoint,checkpoint_digest,MACROS)
from hok_ai.bot_observer import HEROES
from hok_ai.bot_skill_effects import other_friendly_samples,enrich_samples
from hok_ai.observer_replay import tag_rows
from hok_ai.observer_reclassification import load_receipt,reclassify_rows
from hok_ai.observer_diagnostics import MotionMetrics,forecast_margin_grid,read_effect_events
from hok_ai.prepared_training import PreparedSamples
from hok_ai.training_resources import lower_training_priority


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--professional-probe-per-pair',type=int,default=32)
    a=p.parse_args()
    if not 0<=a.professional_probe_per_pair<=128:p.error('Probe count must be 0..128')
    if a.output.exists():raise ValueError('New diagnostic output directory required')
    a.output.mkdir(parents=True);began=time.perf_counter();lower_training_priority();torch.set_num_threads(2)
    def progress(stage,**fields):save(a.output/'progress.json',dict(stage=stage,checked_unix_s=time.time(),**fields))
    report=read(a.training/'latest-training.json');checkpoint=a.training/'latest-candidate.pt'
    if checkpoint_digest(checkpoint)!=report['checkpoint_sha256']:raise ValueError('Checkpoint/report mismatch')
    source=Path(report['loaded_observation_sources'][0]['source']);config=read(source/'config.json')
    caches={str(source.resolve()):a.training}
    caches.update({str(Path(x['source']).resolve()):Path(x['output']) for x in config.get('demonstration_history_sources',[])})
    rows=[];events=[];ranges=[];proof={};counts=[]
    def retain(path):
        stat=path.stat();proof[str(path.resolve())]=(stat.st_size,stat.st_mtime_ns)
    for item in report['loaded_observation_sources']:
        hs=Path(item['source']);ho=caches[str(hs.resolve())];hc=read(hs/'config.json')
        for name in ('demonstrations','player-transitions'):
            path=hs/'observer'/(name+'.jsonl.zst')
            if path.exists():retain(path)
        retain(hs/'config.json')
        hr=load_samples(hs/'observer/demonstrations.jsonl.zst',max_rows=item.get('maximum_teacher_rows',report['sample_capacity_per_source']['teacher']),
            teacher_heroes=tuple(hc.get('teacher_hero_ids',HEROES)),allow_actual_spectator_heroes=hc.get('observation_mode')=='spectator')
        hr+=other_friendly_samples(hs,ho,max_rows=item.get('maximum_friendly_rows',report['sample_capacity_per_source']['other_friendly']))
        hr,integrity=integrity_filter(hs,hr)
        if integrity['active']:raise ValueError('Source has unresolved integrity alert')
        ranges+=integrity['ranges']
        if len(hr)!=item['rows']:raise ValueError('Historical input changed since completed training')
        tag_rows(hr,item.get('experience_tier','professional' if hc.get('match_level_user_reported')=='professional' else 'historical'))
        rows=hr+rows
        evidence=ho/'observed-skill-effects.jsonl'
        if evidence.exists():
            retain(evidence)
            events=read_effect_events(evidence)+events
        counts.append(dict(source=str(hs),rows=len(hr)))
        progress('loading_sources',loaded_sources=counts,rows_before_dedup=len(rows))
    if config.get('partition_reclassification'):
        rows=reclassify_rows(rows,load_receipt(ROOT,config['partition_reclassification']))
    rows,duplicates=unique_transitions(rows,experience_priority=True)
    if len(rows)!=report['samples']:raise ValueError('Reconstructed unique sample count differs')
    events=[e for e in events if not any(e['match_id']==q['match_id'] and e['first_observed_tick_ms']>=q['from_tick_ms'] and
        (q['active'] or e['first_observed_tick_ms']<=q['to_tick_ms']) for q in ranges)]
    events=list({json.dumps(e,sort_keys=True,separators=(',',':')):e for e in events}.values())
    progress('building_contiguous_windows',unique_rows=len(rows))
    rows=add_motion_history(enrich_samples(rows,events));windows=make_windows(rows,compact=True)
    registry=report['match_splits'];closed=set()
    for item in report['loaded_observation_sources']:
        for path in (Path(item['source'])/'observer/matches').glob('*/manifest.json'):
            m=read(path)
            if m.get('status')=='closed':closed.add(m.get('observer_match_id'))
    validation=[];probes=defaultdict(list)
    for i,w in enumerate(windows):
        r=rows[w[-1]];part=registry[r['match_id']]
        if part=='validation' and r['match_id'] in closed:validation.append(i)
        elif part=='train' and r['training_experience_tier']=='professional':probes[(r['hero_id'],r['role_id'])].append(i)
    if len(validation)!=report['windows'].get('validation',0):raise ValueError('Validation selection differs from completed model')
    rng=np.random.default_rng(20261024);probe=[]
    for pair,indices in sorted(probes.items()):probe.extend(sorted(rng.choice(indices,min(len(indices),a.professional_probe_per_pair),replace=False).tolist()))
    chosen=validation+probe;parts=['validation']*len(validation)+['professional_train_probe']*len(probe)
    if not chosen:raise ValueError('No diagnostic windows')
    # Preserve complete previously built input windows, but retain only referenced
    # rows for inference. No recurrent history or labels are recomputed on the subset.
    remap={};selected_rows=[];selected_windows=[]
    for i in chosen:
        mapped=[]
        for old in windows[i]:
            key=int(old)
            if key not in remap:remap[key]=len(selected_rows);selected_rows.append(rows[key])
            mapped.append(remap[key])
        selected_windows.append(mapped)
    del rows,windows,events,remap,probes
    rows=selected_rows;windows=np.asarray(selected_windows,dtype=np.int64)
    device=torch.device(a.device);state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=policy_from_checkpoint(state).to(device).eval();del state
    prepared=PreparedSamples(rows,windows,device,MACROS,maximum_host_bytes=1024**3)
    metrics=defaultdict(MotionMetrics);grid_rows=[]
    progress('inference',validation_windows=len(validation),professional_training_probe_windows=len(probe),prepared=prepared.report)
    with gzip.open(a.output/'motion-predictions.jsonl.gz','xt',encoding='utf-8',compresslevel=3) as journal,torch.no_grad():
        batches=[list(range(start,min(start+256,end))) for begin,end in
            ((0,len(validation)),(len(validation),len(windows))) for start in range(begin,end,256)]
        for ix in batches:
            batch=tensor_batch(prepared,windows,ix,device)
            probabilities=model(*batch[:4])[0].softmax(-1).cpu().numpy()
            for j,i in enumerate(ix):
                r=rows[windows[i][-1]];record=metrics[parts[i]].observe(r,probabilities[j])
                record.update(partition=parts[i],match_id=r['match_id'],actor_identity=r['actor_identity'],hero_id=r['hero_id'],
                    role_id=r['role_id'],from_tick_ms=r['from_tick_ms'],to_tick_ms=r['to_tick_ms'],experience=r['training_experience_tier'])
                journal.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n')
                if parts[i]=='validation':grid_rows.append(record)
    validation_metrics=metrics['validation'].report()
    if validation:
        actual=validation_metrics['all'];expected=report['validation']['paired_previous_direction_comparison']
        if (actual['counts']['paired']!=expected['samples'] or
                not np.isclose(actual['paired_model_accuracy'],expected['model_accuracy'],atol=1e-9)):
            raise ValueError('Diagnostic predictions differ from completed evaluation')
    if checkpoint_digest(checkpoint)!=report['checkpoint_sha256']:raise ValueError('Checkpoint changed during diagnosis')
    for name,signature in proof.items():
        stat=Path(name).stat()
        if (stat.st_size,stat.st_mtime_ns)!=signature:raise ValueError('Source changed during diagnosis')
    result=dict(schema='observer-motion-diagnostics-v1',checkpoint_sha256=report['checkpoint_sha256'],training=str(a.training.resolve()),
        checked_unix_s=time.time(),elapsed_seconds=time.perf_counter()-began,unique_rows_reconstructed=report['samples'],
        duplicate_rows_removed=duplicates,validation_windows=len(validation),professional_training_probe_windows=len(probe),
        groups={part:m.report() for part,m in metrics.items()},margin_grid=forecast_margin_grid(grid_rows),
        validation_matches_existing_evaluation=True,test_set_read_for_metrics=False,optimizer_updates=0,controls_device=False,
        professional_probe_is_training_data_not_independent_evidence=True,source_file_stat_proof=proof,
        raw_input_or_action_labels_modified=False)
    save(a.output/'summary.json',result);progress('completed',summary=str(a.output/'summary.json'))
    print(json.dumps(dict(validation=validation_metrics['all'],professional_training_probe_windows=len(probe),elapsed_seconds=result['elapsed_seconds'])))


if __name__=='__main__':main()
