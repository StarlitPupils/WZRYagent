"""Publish one verified completed experiment; never start device control."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import psutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.observer_completion import reconcile_completed

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--training-pid',type=int,required=True);args=parser.parse_args()
    output=args.output.resolve()
    if not output.is_relative_to(ROOT/'runs'):raise ValueError('Workspace output required')
    began=time.monotonic();last=None
    while time.monotonic()-began<7200 and not (output/'STOP_FINALIZE').exists():
        if not psutil.pid_exists(args.training_pid):break
        stages={}
        for name in ('training-progress-live.json','evidence-extraction-progress.json'):
            try:stages[name]=read(output/name)
            except (OSError,ValueError):pass
        marker=json.dumps(stages,sort_keys=True)
        if marker!=last:
            save(output/'completion-monitor.json',{'stage':'waiting_for_training','controls_device':False,
                'progress':stages,'checked_unix_s':time.time()});last=marker
        time.sleep(5)
    if (output/'STOP_FINALIZE').exists():return
    if psutil.pid_exists(args.training_pid):raise TimeoutError('Training completion wait expired')
    report=read(output/'latest-training.json')
    if report.get('status')!='trained_shadow_only' or report.get('controls_device') is not False:
        raise ValueError('Completed shadow report required')
    h=hashlib.sha256()
    with (output/'latest-candidate.pt').open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    if h.hexdigest()!=report['checkpoint_sha256']:raise ValueError('Final checkpoint hash mismatch')
    pointer=ROOT/'.runtime/current-bot-training.json';runtime=read(pointer)
    if Path(runtime['training']['output']).resolve()==output:reconcile_completed(ROOT,pointer)
    config=read(ROOT/'configs/bot_five_role_latency_ready_20261021.json')
    pairs={tuple(x) for x in report['trained_role_hero_pairs']}
    coverage=[dict(role=a['slot_id'],hero_id=a['hero_id'],vm_index=a['vm_index'],
        trained_specialist_pair=(a['role_id'],a['hero_id']) in pairs) for a in config['agents']]
    summary=dict(status='training_completed_shadow_only_not_full_action_policy',output=str(output),
        checkpoint=str(output/'latest-candidate.pt'),checkpoint_sha256=h.hexdigest(),
        samples=report['samples'],windows=report['windows'],warm_started=report['warm_started'],
        parameters=report['parameters'],epochs=report['epochs'],fixed_roster_coverage=coverage,
        new_observer_model_controls_device=False,independent_improvement_verified=False,
        previous_holdout_group_independence_retired=report.get('previous_holdout_group_independence_retired',False),
        checked_unix_s=time.time())
    save(output/'post-training-review.json',summary)
    planpath=ROOT/'.runtime/five-instance-first-evaluation.json';plan=read(planpath)
    plan.update(status='training_completed_waiting_for_controller_integration_and_user_lobby',
        candidate_checkpoint=summary['checkpoint'],candidate_checkpoint_sha256=h.hexdigest(),
        fixed_roster_coverage=coverage,training_completed=True,new_observer_model_controls_device=False,
        post_training_review=str(output/'post-training-review.json'),checked_unix_s=time.time());save(planpath,plan)
    trainingplan=ROOT/'.runtime/after-match-training-plan.json';plan=read(trainingplan)
    plan.update(status='training_completed_pending_actual_five_instance_evaluation',result=summary,
        checked_unix_s=time.time());save(trainingplan,plan)
    save(output/'completion-monitor.json',{'stage':'completed_verified','result':summary,'controls_device':False})
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':
    try:main()
    except Exception as exc:
        if '--output' in sys.argv:
            target=Path(sys.argv[sys.argv.index('--output')+1]).resolve()
            if target.is_relative_to(ROOT/'runs') and target.exists():
                save(target/'completion-monitor.json',dict(stage='completion_check_failed',
                    error=f'{type(exc).__name__}: {exc}',controls_device=False,checked_unix_s=time.time()))
        raise
