"""User-requested offline reward-weighted CTDE continuation; never controls games."""
import argparse,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.runtime_threads import configure_cpu_threads
configure_cpu_threads(training=True)
from hok_ai.atomic_json import save
from hok_ai.bot_team_data import TeamDataset,digest_file
from hok_ai.service_process import launch

def plan():
    config=json.loads((ROOT/'configs/bot_five_role_latency_ready_20261021.json').read_text(encoding='utf-8'))['team_training']
    return dict(directories=config['history_datasets'],action_exclusions=config['action_exclusions'],initial_checkpoint=config['initial_shadow_candidate'])

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--epochs',type=int,default=30);a=parser.parse_args()
    if a.output.exists():raise ValueError('Use a new training output directory')
    a.output.mkdir(parents=True);started=time.time();settings=plan()
    state=dict(schema='offline-cooperative-reward-training-v1',status='checking_data',pid=__import__('os').getpid(),
        started_unix_s=started,algorithm='offline_team_advantage_weighted_behavior_cloning_with_centralized_critic',
        on_policy_MAPPO_performed=False,real_game_IQL_started=False,
        IQL_blockers=['executed_action_identity_time_alignment','absolute_position_phase_verification','reward_alignment'],
        controls_device=False,observer_15907362_parameter_checkpoint_changed=False)
    save(a.output/'job-status.json',state)
    try:
        dataset=TeamDataset(settings['directories'],action_exclusions=settings['action_exclusions'])
        proof={str(Path(d)/'manifest.json'):digest_file(Path(d)/'manifest.json') for d in settings['directories']}
        for directory in settings['directories']:
            root=Path(directory);manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
            for chunk in manifest['chunks']:
                proof[str(root/chunk['data'])]=chunk['sha256'];proof[str(root/chunk['metadata'])]=chunk['metadata_sha256']
        proof[settings['initial_checkpoint']]=digest_file(settings['initial_checkpoint']);proof[settings['action_exclusions']]=digest_file(settings['action_exclusions'])
        required=('executed_action_identity_time_verified','reward_alignment_verified','coordinates_verified')
        qualified=sum(all(row.get(key) is True for key in required) for row in dataset.metadata)
        save(a.output/'data-eligibility.json',dict(schema='offline-cooperative-data-eligibility-v1',metadata_rows=len(dataset.metadata),
            sources=len(settings['directories']),hashes=proof,action_quarantine=dataset.action_exclusion_provenance,
            includes_professional_demonstrations=False,verified_IQL_samples=qualified,unknown_actions_remain_unknown=True,
            phase_verified_coordinates_not_available=True,on_policy_rollouts=0,**settings))
        del dataset
        from hok_ai.training_resources import lower_training_priority,training_budget
        from hok_ai.torch_device import training_device
        device=training_device('cuda');budget=training_budget(ROOT/'runs/web-five_bot-20261024-185936/capture',device)
        if not budget['ready']:raise RuntimeError('Training resource guard: '+','.join(budget['reasons']))
        save(a.output/'resource-policy.json',dict(priority=lower_training_priority(),budget=budget))
        from hok_ai.bot_team_training import fit_team
        state.update(status='training_cuda',metadata_rows=json.loads((a.output/'data-eligibility.json').read_text())['metadata_rows']);save(a.output/'job-status.json',state)
        report=fit_team(settings['directories'],a.output/'candidate',device='cuda',epochs=a.epochs,batch_size=64,
            action_exclusions=settings['action_exclusions'],initial_checkpoint=settings['initial_checkpoint'])
        if proof!={path:digest_file(path) for path in proof}:raise ValueError('Training provenance changed during fitting')
        candidate=a.output/'candidate/candidate.pt'
        state.update(status='completed_shadow_only',completed_unix_s=time.time(),gradient_updates=report['gradient_updates'],
            checkpoint=str(candidate),checkpoint_sha256=digest_file(candidate),samples=report['samples'],
            parameters=report['parameters'],best_epoch=report['best_epoch'],parameters_changed=report['parameters_changed'],
            before=report['before']['test'],after=report['after']['test'],rejection_reasons=report['rejection_reasons'],
            win_rate_improvement_verified=False,source_files_unchanged=True)
        save(a.output/'job-status.json',state);print(json.dumps(state,ensure_ascii=False))
    except BaseException as error:
        state.update(status='failed',error=f'{type(error).__name__}: {error}',checked_unix_s=time.time());save(a.output/'job-status.json',state);raise

if __name__=='__main__':main()
