"""Evaluate frozen candidates on a new audited capture group; never optimize."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.observer_selection import ready_segments


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--baseline',type=Path)
    p.add_argument('--evidence-cache',type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();source=a.source.resolve()
    if a.output.exists():raise ValueError('New evaluation output required')
    config=read(source/'config.json');summary=read(source/'summary.json')
    reservation=config.get('spectator_partition_reservation') or {};group=config.get('spectator_training_group')
    retirement_path=ROOT/'.runtime/spectator-partition-reclassifications.json'
    if retirement_path.exists() and group in read(retirement_path).get('groups',{}):
        raise ValueError('This former holdout group was explicitly retired for training')
    if (config.get('execute_control') is not False or summary.get('execute') is not False or
            summary.get('error') is not None or reservation.get('partition') not in ('validation','test') or
            reservation.get('group')!=group):raise ValueError('Closed reserved spectator holdout required')
    selected,pending=ready_segments(source)
    if not selected or pending:raise ValueError('Closed audited holdout segments unavailable')
    matches={m['observer_match_id'] for _,m in selected}
    checkpoints=[a.checkpoint]+([a.baseline] if a.baseline else []);reports={};model_hashes={}
    for checkpoint in checkpoints:
        report=read(checkpoint.parent/'latest-training.json')
        if ('spectator-group:'+group in report['match_splits'] or matches.intersection(report['match_splits'])):
            raise ValueError('Evaluation group already used or evaluated by this candidate')
        sha=digest(checkpoint)
        if sha!=report['checkpoint_sha256']:raise ValueError('Frozen candidate hash mismatch')
        reports[str(checkpoint)]=report;model_hashes[str(checkpoint)]=sha
    a.output.mkdir(parents=True)
    if a.evidence_cache:
        from hok_ai.skill_evidence_cache import seed_evidence
        reused=seed_evidence(a.evidence_cache,source,a.output)
        if not reused['reused']:raise ValueError('Holdout evidence cache failed verification: '+reused['reason'])
    proof_paths=[source/'config.json',source/'summary.json',source/'observer/demonstrations.jsonl.zst',
        source/'observer/player-transitions.jsonl.zst',source/'observer/observations.jsonl.zst']
    proof_paths+=[path for path,_ in selected]
    proof={str(path):digest(path) for path in proof_paths}
    save(a.output/'status.json',dict(stage='extracting_holdout_effect_evidence',controls_device=False))
    import torch
    from hok_ai.bot_skill_effects import update_evidence,other_friendly_samples,enrich_samples
    from hok_ai.bot_observer_training import (load_samples,integrity_filter,unique_transitions,
        add_motion_history,make_windows,policy_from_checkpoint,evaluate)
    from hok_ai.prepared_training import PreparedSamples
    from hok_ai.bot_learning import MACROS
    torch.set_num_threads(2);device=torch.device('cuda')
    events=update_evidence(source,a.output)
    if (a.output/'STOP_EVALUATION').exists():return
    rows=load_samples(source/'observer/demonstrations.jsonl.zst',allow_actual_spectator_heroes=True)
    rows+=other_friendly_samples(source,a.output)
    rows=[r for r in rows if r['match_id'] in matches]
    rows,integrity=integrity_filter(source,rows)
    if integrity['active']:raise ValueError('Active holdout integrity alert')
    if not rows or any(r.get('training_split_group')!=group or
            r.get('prospective_training_partition')!=reservation['partition'] for r in rows):
        raise ValueError('Holdout row/group provenance differs')
    rows,duplicates=unique_transitions(rows)
    events=[e for e in events if e['match_id'] in matches]
    rows=add_motion_history(enrich_samples(rows,events));windows=make_windows(rows,compact=True)
    if len(windows)==0:raise ValueError('No holdout recurrent windows')
    data=PreparedSamples(rows,windows,device,MACROS);by_hero=defaultdict(list)
    for i,w in enumerate(windows):by_hero[rows[w[-1]]['hero_id']].append(i)
    result=dict(schema='native-frozen-observer-holdout-evaluation-v1',source=str(source),group=group,
        partition=reservation['partition'],samples=len(rows),windows=len(windows),duplicates_removed=duplicates,
        selected_matches=sorted(matches),all_three_audits_passed=True,integrity=integrity,
        capture_group_not_seen_in_candidate_reports=True,original_match_identity_disjoint_verified=False,
        complete_start_to_end_verified=all(m.get('complete_start_to_end') is True for _,m in selected),
        optimizer_updates=0,controls_device=False,actual_input_or_hit_metrics=False,models={})
    for checkpoint in checkpoints:
        if (a.output/'STOP_EVALUATION').exists():return
        save(a.output/'status.json',dict(stage='evaluating_frozen_model',checkpoint=str(checkpoint),windows=len(windows)))
        loaded=torch.load(checkpoint,map_location='cpu',weights_only=True)
        model=policy_from_checkpoint(loaded).to(device);del loaded
        enabled=torch.tensor(reports[str(checkpoint)]['cooldown_heads_enabled'],dtype=torch.bool,device=device)
        started=time.perf_counter();score=evaluate(model,data,windows,list(range(len(windows))),device,enabled)
        heroes={str(hero):evaluate(model,data,windows,indices,device,enabled) for hero,indices in sorted(by_hero.items())}
        result['models'][str(checkpoint)]=dict(checkpoint_sha256=model_hashes[str(checkpoint)],
            overall=score,by_hero=heroes,evaluation_seconds=time.perf_counter()-started)
        del model
    if any(digest(path)!=sha for path,sha in proof.items()):raise ValueError('Holdout input changed')
    if any(digest(Path(path))!=sha for path,sha in model_hashes.items()):raise ValueError('Frozen model changed')
    result.update(source_sha256=proof,checkpoint_files_unchanged=True,completed_unix_s=time.time())
    save(a.output/'evaluation.json',result);save(a.output/'status.json',dict(stage='completed_frozen_evaluation',windows=len(windows)))
    print(json.dumps({k:v for k,v in result.items() if k not in ('models','source_sha256')},ensure_ascii=False))


if __name__=='__main__':main()
