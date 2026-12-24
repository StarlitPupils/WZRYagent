"""A single GPU worker consumes closed match indexes, without touching the game."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from contextlib import nullcontext
import time

from .runtime_threads import configure_cpu_threads
CPU_THREAD_CONFIG=configure_cpu_threads(training=True)

from .bot_recording import export_match, save
from .bot_reward_training import replay_agent
from .bot_candidate_eval import combined_caches, fit
from .torch_device import training_device
from .bot_rich_features import SCHEMA as RICH_SCHEMA
from .bot_feature_comparison import compare_streams
from .training_resources import lower_training_priority,training_budget
from .bot_end_supplement import supplement_version
from .bot_recurrent_candidate import fit_recurrent


def reward_count(source,slot):
    for name in ('live-status.json','report.json'):
        path=Path(source)/slot/name
        if path.exists():
            value=json.loads(path.read_text(encoding='utf-8'))
            if 'reward' in value:return value['reward']['transitions']
    return 0


def pending_matches(source,processed,frontiers=None,learned_counts=None,checkpoint_frames=240,outcome_versions=None):
    result=[]
    frontiers=frontiers or {};learned_counts=learned_counts or {};outcome_versions=outcome_versions or {}
    for path in sorted(Path(source).glob('*/matches/*/manifest.json')):
        manifest=json.loads(path.read_text(encoding='utf-8'))
        key=str(path.resolve())
        closed=manifest.get('status')=='closed'
        fresh=manifest.get('last_run_row',-1)-frontiers.get(key,manifest.get('first_run_row',0)-1)
        checkpoint=(manifest.get('status')=='open' and fresh>=checkpoint_frames and
                    reward_count(source,manifest['slot'])-learned_counts.get(manifest['slot'],0)>=64)
        changed_outcome=closed and supplement_version(path)!=outcome_versions.get(key)
        if (closed or checkpoint) and manifest.get('records',0)>=32 and (key not in processed or changed_outcome):
            result.append((path,manifest))
    return result


def worker_done(source,state):
    return (Path(source)/'summary.json').exists() and not pending_matches(source,state['processed'],
            state.get('frontiers'),state.get('learned_counts'),outcome_versions=state.get('outcome_versions'))


def recurrent_if_due(streams,batch,number,every,source,device,epochs):
    if type(every) is not int or not 0<=every<=100:raise ValueError('Invalid recurrent candidate interval')
    if not every:return None
    if number%every:return {'status':'not_due','every_batches':every}
    budget=training_budget(source,training_device(device))
    if not budget['ready']:return {'status':'deferred_for_resources',**budget}
    try:
        report=fit_recurrent(streams,batch/'recurrent-candidate',device=device,epochs=epochs,engagement_head=True)
    except ValueError as exc:
        if 'Insufficient shared-time' not in str(exc):raise
        return {'status':'waiting_for_more_samples'}
    return {'status':'trained','checkpoint':str(batch/'recurrent-candidate/candidate.pt'),
        'model_parameters':report['model_parameters'],'samples':report['samples'],'test':report['after']['test'],
        'engagement_head':report.get('engagement_head'),
        'rejection_reasons':report['rejection_reasons'],'deployment':'shadow_only','controls_device':False}


def cooperative_if_due(caches,batch,number,settings,source,device):
    if not settings.get('enabled'):return None
    every=settings.get('every_batches',3)
    if type(every) is not int or not 1<=every<=100:raise ValueError('Invalid cooperative batch interval')
    if number%every:return {'status':'not_due','every_batches':every}
    budget=training_budget(source,training_device(device))
    if not budget['ready']:return {'status':'deferred_for_resources',**budget}
    directories=list(settings.get('history_datasets',[]))
    for cache in caches:
        manifest=json.loads((Path(cache)/'manifest.json').read_text(encoding='utf-8'))
        for row in manifest.get('cooperative_datasets',[]):
            path=Path(row['path'])
            if hashlib.sha256((path/'manifest.json').read_bytes()).hexdigest()!=row['manifest_sha256']:raise ValueError('Cooperative dataset manifest changed')
            directories.append(str(path))
    if not directories:return {'status':'waiting_for_cooperative_replay'}
    from .bot_team_training import fit_team
    try:report=fit_team(list(dict.fromkeys(directories)),batch/'cooperative-candidate',device=device,
        epochs=settings.get('epochs',20),batch_size=settings.get('batch_size',32),
        **({'initial_checkpoint':settings['initial_shadow_candidate']} if settings.get('initial_shadow_candidate') else {}),
        **({'action_exclusions':settings['action_exclusions']} if settings.get('action_exclusions') else {}))
    except ValueError as exc:
        if not str(exc).startswith('Insufficient'):raise
        return {'status':'waiting_for_more_cooperative_samples','reason':str(exc)}
    return {'status':'trained','checkpoint':str(batch/'cooperative-candidate/candidate.pt'),'samples':report['samples'],
        'missing_controlled_role_ids':report['missing_controlled_role_ids'],'deployment':'shadow_only','controls_device':False,
        'on_policy_MAPPO_performed':False,'test':report['after']['test']}


def process_batch(source,output,state,history,*,device='cuda',epochs=60,checkpoint_frames=240,recurrent_every=0):
    source=Path(source).resolve();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    state.setdefault('frontiers',{});state.setdefault('learned_counts',{});state.setdefault('outcome_versions',{})
    pending=pending_matches(source,state['processed'],state['frontiers'],state['learned_counts'],checkpoint_frames,state['outcome_versions'])
    if not pending:return False
    number=max([int(p.name.split('-')[-1]) for p in output.glob('batch-*') if p.is_dir()]+[0])+1
    batch=output/f'batch-{number:06d}';batch.mkdir();cache=batch/'cache';cache.mkdir()
    code=batch/'source';code.mkdir()
    for name in ('bot_match_training.py','training_resources.py','bot_recurrent_candidate.py','bot_jungle_tactics.py','bot_end_supplement.py','bot_episode.py','bot_recording.py','atomic_json.py','bot_storage.py','bot_replay_view.py','bot_reward.py','bot_role_reward.py','bot_outcome_credit.py','bot_reward_training.py','bot_rich_features.py','bot_candidate_eval.py','bot_feature_comparison.py','runtime_threads.py','cooldown_quality.py','observation_views.py','bot_team.py','bot_team_data.py','bot_cooperative.py','bot_team_training.py'):
        (code/name).write_bytes((Path(__file__).parent/name).read_bytes())
    config=json.loads((source/'config.json').read_text(encoding='utf-8'))
    reports=[];files=[];new_samples=0;outcome_updates=0;team_datasets=[]
    for index,(path,manifest) in enumerate(pending):
        exported=batch/f'episode-{index:03d}';binding=next(a for a in config['agents'] if a['slot_id']==manifest['slot'])
        original_key=str(path.resolve());export_path=path
        if manifest['status']=='open':
            frozen=batch/f'prefix-{index:03d}';frozen.mkdir()
            index_lines=(path.parent/'index.jsonl').read_text(encoding='utf-8').splitlines()[:manifest['records']]
            if len(index_lines)!=manifest['records']:raise ValueError('Incomplete committed prefix index')
            (frozen/'index.jsonl').write_text('\n'.join(index_lines)+'\n',encoding='utf-8')
            snapshot={**manifest,'status':'closed','close_reason':'live_training_prefix_only',
                      'complete_start_to_end':False,'winner_verified':False,'original_manifest':original_key}
            save(frozen/'manifest.json',snapshot);export_path=frozen/'manifest.json'
        export_match(export_path,exported,config,reference_only=True)
        reward_config=json.loads((exported/binding['slot_id']/'reward-config.json').read_text(encoding='utf-8'))
        target=cache/f'rewards-{index}-{binding["slot_id"]}.jsonl'
        index_rows=[json.loads(s) for s in (export_path.parent/'index.jsonl').read_text(encoding='utf-8').splitlines()]
        frontier=state['frontiers'].get(original_key,-1)
        team_directory=cache/f'team-{index}-{binding["slot_id"]}'
        writer=nullcontext(None)
        if (config.get('team_training') or {}).get('enabled'):
            from .bot_team_data import TeamReplayWriter
            writer=TeamReplayWriter(team_directory,config['roster'],binding,source_run=source,episode_index=manifest['match_index'],
                allowed_sequences={r['source_sequence'] for r in index_rows if r['run_row']>frontier})
        with writer as team_writer:
            rows,report=replay_agent(exported,binding,reward_config,target,**({'team_writer':team_writer} if team_writer is not None else {}))
        if team_directory.exists():team_datasets.append({'path':str(team_directory),'manifest_sha256':hashlib.sha256((team_directory/'manifest.json').read_bytes()).hexdigest()})
        # Both account views use the original run and local match index for time splitting.
        # This is a segment grouping, not proof that independently restarted devices share a game.
        all_rows=[json.loads(s) for s in target.read_text(encoding='utf-8').splitlines()]
        transitions=[r for r in all_rows if r.get('type')=='transition']
        if len(transitions)!=len(index_rows):raise ValueError('Replay/index row mismatch')
        accepted=[];frontier=state['frontiers'].get(original_key,-1)
        for row,record in zip(transitions,index_rows):
            if row.get('valid'):
                row.update(source_run=str(source),dataset_episode_index=manifest['match_index'])
                if record['run_row']<=frontier:
                    if row.get('outcome_target'):
                        accepted.append({**row,'type':'outcome_credit_patch'});outcome_updates+=1
                    continue
                new_samples+=1
            accepted.append(row)
        accepted.extend(r for r in all_rows if r.get('type')!='transition')
        target.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in accepted),encoding='utf-8')
        files.append({'path':str(target),'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()})
        reports.append({'manifest':str(path.resolve()),'match_index':manifest['match_index'],
                        'coverage_complete':manifest['complete_start_to_end'],**report})
    save(cache/'manifest.json',{'files':files,'source_run':str(source),'match_manifests':reports,'cooperative_datasets':team_datasets})
    save(batch/'reward-replay.json',{'agents':reports})
    # Commit verified caches before fitting, so a short segment still accumulates experience.
    state['caches'].append(str(cache))
    for path,manifest in pending:
        key=str(path.resolve());state['frontiers'][key]=manifest['last_run_row']
        state['learned_counts'][manifest['slot']]=reward_count(source,manifest['slot'])
        if manifest['status']=='closed':
            state['processed'][key]=str(batch);state['outcome_versions'][key]=supplement_version(path)
    save(output/'state.json',state)
    if not new_samples and not outcome_updates:
        save(batch/'training-skipped.json',{'reason':'no_new_valid_transitions','duplicate_transitions_excluded':True})
        return True
    streams,provenance=combined_caches([*history,*state['caches']])
    cooperative=cooperative_if_due([*history,*state['caches']],batch,number,config.get('team_training') or {},source,device)
    try:
        report=fit(streams,batch/'candidate',device=device,epochs=epochs)
        save(batch/'candidate/cache-provenance.json',{'caches':provenance})
        common=[[row for row in rows if row.get('policy_feature_schema')==RICH_SCHEMA] for rows in streams]
        expanded=None
        if sum(map(len,common))>=64:
            try:
                compared=compare_streams(common,batch/'feature-comparison',device=device,epochs=epochs,
                    seeds=(20261019,),provenance=provenance)
                expanded={'samples':compared['samples'],'summary':compared['summary'],
                    'preferred_features_by_validation':compared['preferred_features_by_mean_validation'],
                    'comparison_uses_only_rich_annotated_rows':True,'deployment':'shadow_only'}
            except ValueError as exc:
                if 'Insufficient shared-time' not in str(exc):raise
                expanded={'status':'waiting_for_more_expanded_samples'}
        save(output/'latest-training.json',{'status':'trained','batch':str(batch),'samples':report['samples'],
            'rejection_reasons':report['rejection_reasons'],'deployment':'shadow_only','controls_device':False,
            'expanded_feature_comparison':expanded,
            'recurrent_candidate':recurrent_if_due(streams,batch,number,recurrent_every,source,device,epochs),
            'cooperative_candidate':cooperative,
            'completed_utc_unix_s':time.time()})
    except ValueError as exc:
        if 'Insufficient shared-time' not in str(exc):raise
        save(output/'latest-training.json',{'status':'waiting_for_more_samples','batch':str(batch),'reason':str(exc),'cooperative_candidate':cooperative})
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--history-cache',type=Path,action='append',default=[])
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--epochs',type=int,default=60);parser.add_argument('--once',action='store_true')
    parser.add_argument('--recurrent-every',type=int,default=0,help='Train a shadow GRU every N batches; 0 disables')
    args=parser.parse_args();device=training_device(args.device)
    if not 0<=args.recurrent_every<=100:raise ValueError('Invalid recurrent candidate interval')
    args.output.mkdir(parents=True,exist_ok=True)
    save(args.output/'resource-policy.json',{'priority':lower_training_priority(),
        'minimum_host_available_GiB':2,'minimum_gpu_free_GiB':1,'pause_new_batches_on_recent_emulator_failure':True})
    state_path=args.output/'state.json'
    state=json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {'processed':{},'caches':[]}
    stop=args.output/'STOP_TRAINING'
    while not stop.exists():
        try:
            budget=training_budget(args.source,device)
            if not budget['ready']:
                save(args.output/'worker-status.json',{'status':'resource_pressure_paused',**budget})
                if args.once:break
                time.sleep(10);continue
            save(args.output/'worker-status.json',{'status':'checking_or_processing_match_data','checked_unix_s':time.time()})
            changed=process_batch(args.source,args.output,state,args.history_cache,device=args.device,epochs=args.epochs,
                recurrent_every=args.recurrent_every)
            if not changed:save(args.output/'worker-status.json',{'status':'waiting_for_new_match_data','checked_unix_s':time.time(),
                          'processed_matches':len(state['processed']),'caches':len(state['caches'])})
        except Exception as exc:
            save(args.output/'worker-status.json',{'status':'error','error':f'{type(exc).__name__}: {exc}','checked_unix_s':time.time()})
            if args.once:raise
        if args.once:break
        if worker_done(args.source,state):break
        time.sleep(10)


if __name__=='__main__':main()
