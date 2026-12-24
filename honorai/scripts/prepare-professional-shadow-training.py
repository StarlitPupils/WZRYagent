"""Train an isolated candidate only from closed segments passing every scheduled audit."""
import argparse,hashlib,json,os,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.bot_storage import open_binary
from hok_ai.service_process import launch
from hok_ai.observer_training_recipe import recipe,seed_replay_policy,seed_reclassification

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--initial-checkpoint',type=Path)
    parser.add_argument('--history-checkpoint',type=Path,help='Replay provenance independent of starting weights')
    parser.add_argument('--warm-learning-rate',type=float)
    parser.add_argument('--direction-turn-weight',type=float)
    parser.add_argument('--partition-reclassification',type=Path)
    parser.add_argument('--epochs',type=int,default=3)
    args=parser.parse_args()
    if not 1<=args.epochs<=20:raise ValueError('Expected 1..20 bounded epochs')
    if args.initial_checkpoint and not args.initial_checkpoint.is_file():raise ValueError('Initial checkpoint missing')
    if args.history_checkpoint and not args.history_checkpoint.is_file():raise ValueError('History checkpoint missing')
    if args.warm_learning_rate is not None and not 1e-5<=args.warm_learning_rate<=3e-4:raise ValueError('Learning rate must be 1e-5..3e-4')
    if args.direction_turn_weight is not None and not 1<=args.direction_turn_weight<=3:raise ValueError('Turn weight must be 1..3')
    pointer=ROOT/'.runtime/current-bot-training.json';runtime=json.loads(pointer.read_text(encoding='utf-8'))
    source=args.source or Path(runtime['control']['source']);agent=source/'observer'
    from hok_ai.observer_selection import optimizer_intake
    config=json.loads((source/'config.json').read_text(encoding='utf-8'))
    reclassification=None
    if args.partition_reclassification:
        from hok_ai.observer_reclassification import load_receipt
        reclassification={'path':str(args.partition_reclassification.resolve()),
            'sha256':hashlib.sha256(args.partition_reclassification.read_bytes()).hexdigest()}
        receipt=load_receipt(ROOT,reclassification)
        if receipt['group']!=config.get('spectator_training_group'):raise ValueError('Receipt group does not match source')
    if not optimizer_intake(config) and reclassification is None:
        save(ROOT/'.runtime/professional-training-preparation.json',{'status':'heldout_capture_evaluation_only',
            'source':str(source),'optimizer_updates_allowed':False,'capture_continues':True,'checked_unix_s':time.time()})
        return
    # This inherited receipt applies to its previously authorized historical
    # group only. It cannot grant training intake to the new holdout above.
    inherited=seed_reclassification(ROOT,args.history_checkpoint or args.initial_checkpoint)
    if inherited:
        if reclassification and reclassification!=inherited:raise ValueError('Explicit and inherited reclassification receipts differ')
        reclassification=reclassification or inherited
    alerts={}
    for line in (agent/'capture-integrity-events.jsonl').read_text(encoding='utf-8').splitlines():
        row=json.loads(line);alerts[row['alert_id']]=row
    excluded={row['match_id'] for row in alerts.values()}
    from hok_ai.observer_selection import ready_segments
    ready,pending=ready_segments(source)
    selected=[(path,m) for path,m in ready if m.get('observer_match_id') not in excluded]
    if not selected:raise ValueError('No closed >420s segment passed all three audits without integrity alerts')
    save(ROOT/'.runtime/professional-training-preparation.json',{'status':'extracting_verified_closed_segments',
        'source':str(source),'segments':len(selected),'frames':sum(m['records'] for _,m in selected),
        'initial_checkpoint':str(args.initial_checkpoint) if args.initial_checkpoint else None,'checked_unix_s':time.time()})
    stamp=time.strftime('%Y%m%d-%H%M%S');dataset=ROOT/'runs'/('professional-curated-'+stamp);dest=dataset/'observer';dest.mkdir(parents=True)
    output=ROOT/'runs'/('professional-shadow-gpu-'+stamp);output.mkdir()
    training_options,history=recipe(ROOT,args.initial_checkpoint,history_checkpoint=args.history_checkpoint)
    experience=seed_replay_policy(args.history_checkpoint or args.initial_checkpoint)
    if experience:config['experience_replay']=experience
    if args.warm_learning_rate is not None:training_options['warm_learning_rate']=args.warm_learning_rate
    if args.direction_turn_weight is not None:training_options['direction_turn_weight']=args.direction_turn_weight
    config.update(demonstration_history_sources=history,execute_control=False,
        historical_skill_reference={'catalog':'configs/historical/hero_skill_values_250703.json','use':'reference_only_not_training_labels_or_damage_truth'},
        curated_from=str(source),selected_closed_segments=[m['observer_match_id'] for _,m in selected])
    if args.history_checkpoint:config['replay_history_checkpoint']=str(args.history_checkpoint.resolve())
    config.pop('initial_observation_candidate',None)
    if reclassification:config['partition_reclassification']=reclassification
    if args.initial_checkpoint:config['initial_observation_candidate']=str(args.initial_checkpoint.resolve())
    save(dataset/'config.json',config)
    for name in ('observations.jsonl.zst','observations.jsonl.zst.index.jsonl'):
        if name.endswith('.index.jsonl'):shutil.copy2(agent/name,dest/name)
        else:os.link(agent/name,dest/name)
    committed=[]
    for path,m in selected:
        folder=dest/'matches'/path.parent.name;folder.mkdir(parents=True)
        updated={**m,'folder':str(folder),'authoritative_agent_directory':str(dest),'reference_to_original_manifest':str(path)}
        save(folder/'manifest.json',updated);shutil.copy2(path.parent/'index.jsonl',folder/'index.jsonl')
        committed.extend(json.loads(line) for line in (folder/'index.jsonl').read_text(encoding='utf-8').splitlines())
    totals={}
    for key,name in (('demonstrations','demonstrations'),('player_transitions','player-transitions')):
        total=0
        with open_binary(agent/(name+'.jsonl.zst')) as reader,(dest/(name+'.jsonl')).open('xb') as writer:
            for row in committed:
                begin,end=row['offsets'][key]
                if begin==end:continue
                reader.seek(begin);raw=reader.read(end-begin)
                if len(raw)!=end-begin or not raw.endswith(b'\n'):raise ValueError('Training input not committed')
                writer.write(raw);total+=raw.count(b'\n')
        totals[key]=total
        # Training's demonstration path is explicit; store exact bytes in the native block container.
        from hok_ai.bot_storage import open_binary as binary
        rawpath=dest/(name+'.jsonl')
        with rawpath.open('rb') as reader,binary(dest/(name+'.jsonl.zst'),'xb') as writer:
            for block in iter(lambda:reader.read(1024*1024),b''):writer.write(block)
        rawpath.unlink()
    (dest/'capture-integrity-events.jsonl').write_text('',encoding='utf-8')
    evidence={'source':str(source),'dataset':str(dataset),'output':str(output),'selected_matches':config['selected_closed_segments'],
        'record_counts':totals,'all_three_audits_passed':True,'source_unchanged':True,'observations_hardlink_append_only':True,
        'original_index_snapshot':True,'raw_game_inputs_observed':False,'validation_split_available':False,
        'promotion_to_controller_allowed':False,'workbook_numeric_values_used_as_labels':False}
    if args.initial_checkpoint:
        evidence.update(initial_checkpoint=str(args.initial_checkpoint.resolve()),
            initial_checkpoint_sha256=hashlib.sha256(args.initial_checkpoint.read_bytes()).hexdigest())
    if args.history_checkpoint:
        evidence.update(history_checkpoint=str(args.history_checkpoint.resolve()),
            history_checkpoint_sha256=hashlib.sha256(args.history_checkpoint.read_bytes()).hexdigest(),
            history_independent_of_weight_seed=True)
    save(dataset/'selection-evidence.json',evidence)
    cache_checkpoint=args.history_checkpoint or args.initial_checkpoint
    if cache_checkpoint:
        from hok_ai.skill_evidence_cache import seed_evidence
        evidence['skill_evidence_cache']=seed_evidence(cache_checkpoint.resolve().parent,dataset,output)
    save(output/'training-options.json',{'epochs_per_batch':args.epochs,'validation_patience':2,**training_options})
    child=launch([str(ROOT/'.venv-gpu/Scripts/python.exe'),'-m','hok_ai.bot_observer_training','--source',str(dataset),
        '--output',str(output),'--device','cuda','--epochs',str(args.epochs),'--once'],ROOT/'.runtime',output.name,cwd=ROOT)
    evidence['pid']=child.pid;save(output/'selection-evidence.json',evidence)
    fresh=json.loads(pointer.read_text(encoding='utf-8'));fresh['professional_shadow_training']={**evidence,'status':'running_curated_gpu_shadow_only'}
    fresh['training_before_professional_resume']=fresh['training']
    fresh['training']={**fresh['training'],'pid':child.pid,'source':str(dataset),'output':str(output),
        'status':'curated_professional_gpu_shadow_training','controls_device':False,'latest_candidate':str(output/'latest-candidate.pt')}
    fresh['historical_hero_skill_reference']={'path':'D:/honorAI/configs/historical/hero_skill_values_250703.json',
        'as_of_claimed':'2025-07-03','authority':'reference_only','original_workbook_modified':False}
    save(pointer,fresh)
    save(ROOT/'.runtime/professional-training-preparation.json',{'status':'gpu_worker_started',**evidence,'checked_unix_s':time.time()})
    print(json.dumps(evidence,ensure_ascii=False))

if __name__=='__main__':main()
