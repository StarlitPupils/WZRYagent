"""Bind a five-instance rehearsal to a completed, immutable observer model.

Preparation is read-only with respect to devices and running services. An
observer checkpoint does not become an action policy by naming it in a config.
"""
import hashlib
import json
from pathlib import Path
from .neural_readiness import assess

FIXED_PAIRS={(0,166),(1,107),(2,106),(3,133),(4,175)}

def read(path):return json.loads(Path(path).read_text('utf-8'))

def prepare(root,config,checkpoint,instances):
    root=Path(root).resolve();checkpoint=Path(checkpoint).resolve()
    if not checkpoint.is_relative_to(root/'runs'):raise ValueError('Completed workspace checkpoint required')
    report_path=checkpoint.parent/'latest-training.json';report=read(report_path)
    if report.get('status')!='trained_shadow_only' or report.get('controls_device') is not False:
        raise ValueError('Completed observer report required; in-progress weights cannot be pinned')
    before=report_path.read_bytes()
    with checkpoint.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if digest!=report.get('checkpoint_sha256') or report_path.read_bytes()!=before:raise ValueError('Checkpoint/report changed during preparation')
    agents=[a for a in config.get('agents',[]) if a.get('enabled')]
    if len(agents)!=5 or {(a.get('role_id'),a.get('hero_id')) for a in agents}!=FIXED_PAIRS:
        raise ValueError('Exactly the confirmed fixed five-role roster required')
    if len({a.get('vm_index') for a in agents})!=5 or any(type(a.get('vm_index')) is not int for a in agents):
        raise ValueError('Five distinct integer instance bindings required')
    inventory={i['index']:i for i in instances};trained={tuple(p) for p in report.get('trained_role_hero_pairs',[])};slots=[]
    for agent in agents:
        instance=inventory.get(agent['vm_index'],{});started=bool(instance.get('process_started') and instance.get('android_started'))
        actual_serial=(str(instance['adb_host'])+':'+str(instance['adb_port'])) if instance.get('adb_host') and instance.get('adb_port') else None
        slots.append(dict(slot=agent['slot_id'],vm_index=agent['vm_index'],hero_id=agent['hero_id'],role_id=agent['role_id'],
            instance_started=started,expected_serial=agent['serial'],actual_serial=actual_serial,
            endpoint_matches=actual_serial==agent['serial'],observation_embedding_trained=(agent['role_id'],agent['hero_id']) in trained))
    readiness=assess(report)
    return dict(schema='fixed-five-observer-preparation-v1',checkpoint=str(checkpoint),checkpoint_sha256=digest,
        completed_report_sha256=hashlib.sha256(before).hexdigest(),parameters=report.get('parameters'),architecture=report.get('architecture'),
        samples=report.get('samples'),windows=report.get('windows'),selected_epoch=report.get('selected_epoch'),
        slots=slots,all_instances_ready=all(s['instance_started'] and s['endpoint_matches'] for s in slots),
        all_five_observation_embeddings_trained=all(s['observation_embedding_trained'] for s in slots),
        observer_model_is_own_action_policy=False,own_actor_action_head_available=False,
        readiness=readiness,limited_motion_advice_enabled=False,full_neural_control_enabled=False,
        next_integration='single_observer_inference_service_with_scoped_per_instance_forecasts',
        runtime_configuration_changed=False,starts_instances=False,game_input_dispatches=0,
        minimum_requested_bot_difficulty='lowest',lobby_and_restarts_owned_by_user=True)
