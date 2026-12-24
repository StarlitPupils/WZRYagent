"""Prepare explicit professional-first replay; retain legacy holdout partitions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.skill_evidence_cache import seed_evidence


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def provenance(report_path):
    report=read(report_path);primary=Path(report['loaded_observation_sources'][0]['source'])
    config=read(primary/'config.json')
    outputs={str(Path(x['source']).resolve()):Path(x['output']).resolve()
        for x in config.get('demonstration_history_sources',[])}
    outputs[str(primary.resolve())]=report_path.parent.resolve()
    result=[]
    for item in report['loaded_observation_sources']:
        source=Path(item['source']).resolve()
        if str(source) not in outputs:raise ValueError('Missing historical cache provenance')
        result.append(dict(source=str(source),output=str(outputs[str(source)]),reported_rows=item['rows']))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--professional-report',type=Path,required=True)
    p.add_argument('--historical-report',type=Path,required=True)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.dataset.exists() or args.output.exists():raise ValueError('New dataset/output required')
    professional=read(args.professional_report);historical=read(args.historical_report)
    if professional.get('architecture')!='interaction-large':raise ValueError('Completed large professional model required')
    seed=args.professional_report.parent/'latest-candidate.pt'
    h=hashlib.sha256()
    with seed.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    if h.hexdigest()!=professional['checkpoint_sha256']:raise ValueError('Professional seed checkpoint changed')
    pro=provenance(args.professional_report);old=provenance(args.historical_report)
    source=Path(pro[0]['source']);config=read(source/'config.json');seen={str(source)};history=[];excluded=[]
    for tier,items,teacher,friendly in [('professional',pro[1:],120000,60000),('historical',old,180000,90000)]:
        for item in items:
            if item['source'] in seen:continue
            seen.add(item['source'])
            if not item['reported_rows']:
                excluded.append({**item,'reason':'zero_loaded_rows_in_original_report'});continue
            hs=Path(item['source']);ho=Path(item['output'])
            if not (ho/'skill-effect-state.json').is_file() or not (ho/'state.json').is_file():
                raise ValueError('Historical evidence or partition state missing')
            if tier=='professional' and read(hs/'config.json').get('match_level_user_reported')!='professional':
                raise ValueError('Professional experience provenance absent')
            history.append({**item,'experience_tier':tier,'maximum_teacher_rows':teacher,'maximum_friendly_rows':friendly})
    if config.get('match_level_user_reported')!='professional':raise ValueError('Primary professional provenance absent')
    dest=args.dataset/'observer';dest.mkdir(parents=True);args.output.mkdir(parents=True)
    for name in ('observations','demonstrations','player-transitions'):
        for suffix in ('.jsonl.zst','.jsonl.zst.index.jsonl'):
            original=source/'observer'/(name+suffix)
            if suffix.endswith('.index.jsonl'):shutil.copy2(original,dest/original.name)
            else:os.link(original,dest/original.name)
    shutil.copytree(source/'observer/matches',dest/'matches')
    shutil.copy2(source/'observer/capture-integrity-events.jsonl',dest/'capture-integrity-events.jsonl')
    for path in (dest/'matches').glob('*/manifest.json'):
        manifest=read(path)
        if manifest['status']!='closed':raise ValueError('Only immutable closed professional selection allowed')
        manifest.update(folder=str(path.parent.resolve()),authoritative_agent_directory=str(dest.resolve()))
        save(path,manifest)
    config.update(demonstration_history_sources=history,initial_observation_candidate=str(seed.resolve()),
        execute_control=False,experience_replay=dict(schema='observer-experience-replay-v1',primary_tier='professional',
            primary_teacher_rows=120000,primary_friendly_rows=60000,
            target_training_mass=dict(professional=.8,historical=.2),
            professional_level_source='user_reported_not_independently_verified',
            historical_holdouts_retained=True))
    save(args.dataset/'config.json',config)
    options=read(args.professional_report.parent/'training-options.json')
    options.update(epochs_per_batch=3,maximum_teacher_rows_per_source=180000,maximum_friendly_rows_per_source=90000,
        maximum_prepared_host_bytes=3*1024**3)
    save(args.output/'training-options.json',options)
    proof=seed_evidence(args.professional_report.parent,args.dataset,args.output)
    if not proof['reused']:raise ValueError('Professional evidence reuse failed: '+proof['reason'])
    evidence=dict(schema='weighted-observer-replay-plan-v1',checked_unix_s=time.time(),
        dataset=str(args.dataset.resolve()),output=str(args.output.resolve()),
        initial_checkpoint=str(seed.resolve()),initial_checkpoint_sha256=professional['checkpoint_sha256'],
        professional_report=str(args.professional_report.resolve()),historical_report=str(args.historical_report.resolve()),
        report_sha256={str(x.resolve()):hashlib.sha256(x.read_bytes()).hexdigest()
            for x in (args.professional_report,args.historical_report)},
        historical_reported_loaded_rows=historical['samples'],historical_sources=history,
        omitted_zero_row_sources=excluded,experience_replay=config['experience_replay'],evidence_cache=proof,
        original_archives_modified=False,original_holdouts_promoted_to_train=False,
        real_game_actions_enabled=False,legacy_model_weights_loaded=False,
        exact_compatible_rows_and_windows_pending_loader_audit=True)
    save(args.output/'replay-plan.json',evidence)
    print(json.dumps(dict(dataset=str(args.dataset),output=str(args.output),history_sources=len(history),
        zero_row_sources_omitted=len(excluded),evidence_cache_reused_frames=proof['reused_frames'])))


if __name__=='__main__':main()
