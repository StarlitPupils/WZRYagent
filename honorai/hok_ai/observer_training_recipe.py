"""Lightweight recipe propagation; never imports CUDA or loads model tensors."""
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def seed_replay_policy(checkpoint):
    if not checkpoint:return None
    report=read(Path(checkpoint).parent/'latest-training.json')
    sources=report.get('loaded_observation_sources',[])
    if not sources:return None
    from .observer_replay import replay_policy
    return replay_policy(read(Path(sources[0]['source'])/'config.json'))


def seed_reclassification(root,checkpoint):
    """Retain only an existing, hash-pinned user authorization for old history."""
    if not checkpoint:return None
    sources=read(Path(checkpoint).parent/'latest-training.json').get('loaded_observation_sources',[])
    if not sources:return None
    reference=read(Path(sources[0]['source'])/'config.json').get('partition_reclassification')
    if reference:
        from .observer_reclassification import load_receipt
        load_receipt(root,reference)
    return reference


def recipe(root,initial_checkpoint=None,*,history_checkpoint=None):
    path=Path(root)/'configs/observer_training_defaults.json'
    options=read(path) if path.exists() else {}
    allowed={'architecture','precision','batch_size','replay_history_from_seed','validation_patience'}
    if set(options)-allowed:raise ValueError('Unknown observer recipe fields')
    history=[]
    if history_checkpoint is not None and not options.get('replay_history_from_seed',False):
        raise ValueError('Explicit history checkpoint requires replay history enabled')
    history_seed=history_checkpoint if history_checkpoint is not None else initial_checkpoint
    if history_seed and options.pop('replay_history_from_seed',False):
        seed=Path(history_seed);report=read(seed.parent/'latest-training.json')
        primary=read(Path(report['loaded_observation_sources'][0]['source'])/'config.json') if report.get('loaded_observation_sources') else {}
        replay=seed_replay_policy(seed)
        for i,item in enumerate(report.get('loaded_observation_sources',[])):
            source=Path(item['source']);config=read(source/'config.json')
            if i==0:
                output=seed.parent
                metadata=dict(experience_tier=replay['primary_tier'],maximum_teacher_rows=replay.get('primary_teacher_rows',120000),
                    maximum_friendly_rows=replay.get('primary_friendly_rows',60000)) if replay else {}
            else:
                choices=[x for x in primary.get('demonstration_history_sources',[]) if Path(x['source']).resolve()==source.resolve()]
                if len(choices)!=1:raise ValueError('History cache provenance is ambiguous')
                output=Path(choices[0]['output'])
                metadata={k:choices[0][k] for k in ('experience_tier','maximum_teacher_rows','maximum_friendly_rows')} if replay else {}
            history.append(dict(source=str(source),output=str(output),**metadata))
        if len(history)>(32 if replay else 8):raise ValueError('Replay history budget exceeded; explicit consolidation required')
        if replay:
            previous_options=read(seed.parent/'training-options.json')
            for key in ('maximum_teacher_rows_per_source','maximum_friendly_rows_per_source','maximum_prepared_host_bytes',
                    'warm_learning_rate','direction_turn_weight'):
                if key in previous_options:options[key]=previous_options[key]
    else:options.pop('replay_history_from_seed',None)
    return options,history
