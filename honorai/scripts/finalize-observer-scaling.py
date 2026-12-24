"""Verify finished candidate artifacts and publish local iteration progress."""
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.pipeline_control import owned


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    output=Path(sys.argv[1]).resolve()
    if not output.is_relative_to(ROOT/'runs'):raise ValueError('Workspace output required')
    if any('hok_ai.bot_observer_training' in argv and str(output) in argv for _,argv,_ in owned(ROOT)):
        raise RuntimeError('Training is still running')
    report=read(output/'latest-training.json')
    if report['status']!='trained_shadow_only' or report['controls_device'] is not False:
        raise ValueError('Completed shadow training required')
    if digest(output/'latest-candidate.pt')!=report['checkpoint_sha256']:raise ValueError('Candidate hash mismatch')
    first=ROOT/'runs/observer-interaction-large-20261023-190923'
    proof=read(first/'experiment.json')['source_sha256']
    unchanged=all(digest(path)==sha for path,sha in proof.items())
    if not unchanged:raise ValueError('Historical audited sources changed')
    verification=dict(schema='observer-scaling-final-verification-v1',output=str(output),
        historical_sources_hashes_unchanged=True,candidate_sha256=report['checkpoint_sha256'],
        parameters=report['parameters'],windows=report['windows'],warm_started=report['warm_started'],
        training_seconds=report['training_and_epoch_validation_seconds'],epochs=report['epochs'],
        independent_validation_available=report['windows'].get('validation',0)>0 or report['windows'].get('test',0)>0,
        raw_request_labels_enabled=False,controls_device=False,professional_strength_verified=False,
        verified_unix_s=time.time())
    save(output/'scaling-verification.json',verification)
    from hok_ai.bot_observer_training import publish_checkpoint
    for parent in (first,output):
        frozen=parent/f"batch-{read(parent/'latest-training.json')['batch']:06d}"/'candidate.pt'
        if digest(frozen)!=digest(parent/'latest-candidate.pt'):raise ValueError('Frozen batch/checkpoint differs')
        publish_checkpoint(frozen,parent/'latest-candidate.pt')
        progress=read(parent/'training-progress-live.json')
        progress.update(stage='completed_shadow_only',completed_unix_s=read(parent/'latest-training.json')['completed_unix_s'])
        save(parent/'training-progress-live.json',progress)
    experiment=read(first/'experiment.json');experiment.update(status='completed_shadow_only',pid=None)
    save(first/'experiment.json',experiment)
    budget=read(ROOT/'runs/observer-scaling-20261023/capacity.json')
    reward=read(ROOT/'runs/observer-scaling-20261023/iql-synthetic-verification.json')
    state=dict(schema='native-neural-iteration-v1',observer_teacher=dict(status='trained_shadow_only',
        parameters=report['parameters'],output=str(output),architecture=report['architecture'],
        baseline_parameters=155746,parameter_multiplier=report['parameters']/155746,
        independent_validation_available=verification['independent_validation_available']),
        capacity_benchmark=budget,reward_update=dict(algorithm='offline_role_conditioned_CTDE_IQL',
            kernel_verification_passed=reward['passed'],game_training_started=False,
            blockers=['executed_action_identity_time_alignment','absolute_position_phase_verification','reward_alignment']),
        cooperative_training=dict(CTDE_framework_exists=True,real_game_on_policy_MAPPO_started=False,
            real_game_self_play_completed=False),
        champion_review=dict(implemented=True,minimum_side_swapped_pairs=100,automatic_promotion=False),
        professional_strength_verified=False,controls_device=False,
        document=str(ROOT/'docs/MODEL_SCALING_AND_REWARD_ITERATION_20261023.md'),checked_unix_s=time.time())
    save(ROOT/'.runtime/neural-iteration.json',state)
    pointer=ROOT/'.runtime/current-bot-training.json';runtime=read(pointer)
    runtime['neural_iteration']=state
    if Path(runtime['training']['output']).resolve()==output:
        runtime['training'].update(pid=None,status='completed_scaled_observer_shadow_only',
            schema=report['schema'],architecture=report['architecture'],parameters=report['parameters'],
            latest_candidate=str(output/'latest-candidate.pt'),latest_report=str(output/'PROGRESS.md'),
            latest_completed_batch=f"batch-{report['batch']:06d}",controls_device=False,
            checkpoint_sha256=report['checkpoint_sha256'],samples=report['samples'],
            windows=report['windows'],precision=report['precision'],checked_unix_s=time.time())
    save(pointer,runtime)
    print(json.dumps(verification,ensure_ascii=False))


if __name__=='__main__':main()
