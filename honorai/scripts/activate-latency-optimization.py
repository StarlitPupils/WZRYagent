"""Reload owned workers at an idle boundary; preserve recordings and single GPU ownership."""
import json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import psutil
from hok_ai.atomic_json import save
from hok_ai.service_process import launch as service_launch


def launch(command,directory,name):
    return service_launch(command,directory,name,cwd=ROOT)


def wait_idle():
    pointer=ROOT/'.runtime/current-bot-training.json';original=json.loads(pointer.read_text(encoding='utf-8'))['control']['source']
    path=ROOT/'.runtime/latency-idle-reload.json';consecutive=0
    for _ in range(14400):
        runtime=json.loads(pointer.read_text(encoding='utf-8'))
        if runtime['control']['source']!=original:
            save(path,{'status':'source_changed_no_reload','checked_unix_s':time.time()});return False
        source=Path(original);status=json.loads((source/'observer/live-status.json').read_text(encoding='utf-8'))
        idle=status.get('status') in ('waiting_for_manual_match','waiting_for_spectator_match') and status.get('game_time_s') is None and time.time()-status['checked_unix_s']<5
        open_recording=any(json.loads(p.read_text(encoding='utf-8')).get('status')=='open'
            for p in (source/'observer/matches').glob('*/manifest.json'))
        idle=idle and not open_recording
        consecutive=consecutive+1 if idle else 0
        save(path,{'status':'waiting_for_idle_boundary','source':original,'game_time_s':status.get('game_time_s'),
            'idle_confirmations':consecutive,'checked_unix_s':time.time(),'emulator_restart_allowed':False})
        if consecutive>=3:return True
        time.sleep(2)
    save(path,{'status':'idle_boundary_timeout_no_reload','checked_unix_s':time.time()});return False


def finish_gpu(source,output,old_output):
    pointer=ROOT/'.runtime/current-bot-training.json'
    for _ in range(1800):
        runtime=json.loads(pointer.read_text(encoding='utf-8'))
        if Path(runtime['control']['source'])!=source:return
        if runtime.get('position_backend_compatibility',{}).get('new_gpu_training_held'):
            save(ROOT/'.runtime/position-training-gate-hold.json',{'status':'position_verification_hold_preserved',
                'source':str(source),'gpu_launched':False,'checked_unix_s':time.time()});return
        owners=[p.pid for p in psutil.process_iter(['cmdline']) if 'hok_ai.bot_observer_training' in (p.info['cmdline'] or [])]
        if not owners:break
        time.sleep(2)
    else:raise RuntimeError('GPU owner did not finish its current batch')
    runtime=json.loads(pointer.read_text(encoding='utf-8'))
    if runtime.get('position_backend_compatibility',{}).get('new_gpu_training_held'):return
    output.mkdir(parents=True,exist_ok=True)
    for name in ('latest-candidate.pt','latest-training.json','state.json','progress.json','PROGRESS.md','training-options.json'):
        path=old_output/name
        if path.exists():(output/name).write_bytes(path.read_bytes())
    save(output/'initial-checkpoint-provenance.json',{'source_output':str(old_output),'continued_after_previous_worker_exit':True,
        'copied_training_partitions':True,'checked_unix_s':time.time(),'latency_change_did_not_retrain_policy_architecture':True})
    child=launch([str(ROOT/'.venv-gpu/Scripts/python.exe'),'-m','hok_ai.bot_observer_training','--source',str(source),
        '--output',str(output),'--device','cuda','--epochs','6'],output,'worker')
    runtime=json.loads(pointer.read_text(encoding='utf-8'));runtime['training'].update(pid=child.pid,source=str(source),
        output=str(output),status='running_role_balanced_multimetric',checked_unix_s=time.time(),previous_output=str(old_output))
    save(pointer,runtime)


def main():
    spectator_hz=None
    if '--spectator-capture-hz' in sys.argv:
        from hok_ai.capture_cadence import capture_hz
        if '--read-only-spectator' not in sys.argv:raise ValueError('Capture-only rate change requires spectator mode')
        spectator_hz=capture_hz({'observation_mode':'spectator','capture_hz':float(sys.argv[sys.argv.index('--spectator-capture-hz')+1])})
    if '--finish-gpu' in sys.argv:
        at=sys.argv.index('--finish-gpu');finish_gpu(*map(Path,sys.argv[at+1:at+4]));return
    if '--wait-idle' in sys.argv and not wait_idle():return
    pointer=ROOT/'.runtime/current-bot-training.json';runtime=json.loads(pointer.read_text(encoding='utf-8'))
    old=Path(runtime['control']['source']);status=json.loads((old/'observer/live-status.json').read_text(encoding='utf-8'))
    if status['status'] not in ('capture_gap','waiting_for_manual_match','waiting_for_spectator_match'):raise RuntimeError('Wait for an idle match boundary before reloading')
    try:process=psutil.Process(runtime['control']['pid'])
    except psutil.NoSuchProcess:process=None
    if process and 'hok_ai.bot_observer' not in process.cmdline():raise RuntimeError('Unexpected capture owner')
    completed=(old/'summary.json').exists() and process is None
    if time.time()-status['checked_unix_s']>15 and not completed:raise RuntimeError('Capture status is stale without a completed summary')
    save(ROOT/'.runtime/before-latency-optimization-20261021.json',runtime)
    if process:
        (old/'STOP_OBSERVER').write_text('Idle-boundary equivalent-latency reload; preserve complete records.\n',encoding='utf-8')
        process.wait(timeout=20)
    config=json.loads((old/'config.json').read_text(encoding='utf-8'));config.pop('resume_observed_match',None)
    config.get('consistency_audit',{}).pop('resume_by_slot',None)
    config['continuation_of_source']=str(old);config['initial_observation_candidate']=str(Path(runtime['training']['output'])/'latest-candidate.pt')
    config['continuation_snapshot']={'reason':'latency_equivalence_idle_boundary','handoff_unix_s':time.time(),
        'previous_frames':status['frames'],'last_game_time_s':status.get('game_time_s'),'gap_retained':True}
    histories=config.setdefault('demonstration_history_sources',[])
    if not any(Path(h['source'])==old for h in histories):histories.append({'source':str(old),'output':runtime['training']['output']})
    model=old/'observer/latest-control-model.npz'
    if model.exists():config['observer_binding']['model']=str(model)
    name='nine-hero-latency-'+time.strftime('%Y%m%d-%H%M%S');source=ROOT/'runs'/name
    if '--read-only-spectator' in sys.argv:
        config.update(execute_control=False,observation_mode='spectator',teacher_roles_user_confirmed=False)
        config.update(mode='spectator_observation',difficulty='unknown_spectated_match_type')
        config.setdefault('spectator_training_group',str(old) if config.get('observation_mode')=='spectator' else str(source))
        config['neural_enemy_motion_advice']={'enabled':False}
        config.pop('end_screen',None)
        if spectator_hz is not None:
            config['capture_hz']=spectator_hz
            config.setdefault('performance_notes',{}).update(target_capture_hz=spectator_hz,
                all_four_channels_retained=True,all_decoded_fields_retained=True)
    if '--enable-neural-advice' in sys.argv:
        if config.get('observation_mode')=='spectator':raise ValueError('Spectator mode cannot enable device advice')
        metrics=Path(runtime['learning_metrics']['output'])
        config['neural_enemy_motion_advice']={'enabled':True,'source':str(source),
            'shadow_status':str(metrics/'shadow-status.json'),'promotion_gates':str(metrics/'neural-promotion-gates.json'),
            'scope':'enemy_motion_movement_assist_only','maximum_correction_degrees':10,
            'own_hero_embedding_override':False}
    elif config.get('neural_enemy_motion_advice',{}).get('enabled'):
        config['neural_enemy_motion_advice']['source']=str(source)
    if '--configuration-patch' in sys.argv:
        patch_path=Path(sys.argv[sys.argv.index('--configuration-patch')+1]).resolve()
        patch_config=json.loads(patch_path.read_text(encoding='utf-8'))
        if set(patch_config)!={'mechanics_version','observer_binding','collector_recovery'} or patch_config['mechanics_version']!=11:
            raise ValueError('Unsupported collector configuration patch')
        if set(patch_config['observer_binding'])!={'collector_directory'} or set(patch_config['collector_recovery'])!={'binary_sha256'}:
            raise ValueError('Collector patch must preserve binding, port and recovery policy')
        config['mechanics_version']=11
        config['observer_binding'].update(patch_config['observer_binding'])
        config['collector_recovery'].update(patch_config['collector_recovery'])
    config_path=ROOT/'configs'/(name+'.json');save(config_path,config)
    child=launch(['E:/miniconda/python.exe','-m','hok_ai.bot_observer','--config',str(config_path),'--output',str(source),
        '--seconds','28800'],ROOT/'.runtime',name)
    runtime=json.loads(pointer.read_text(encoding='utf-8'));runtime['control'].update(pid=child.pid,source=str(source),config=str(config_path))
    runtime['observation'].update(pid=child.pid,source=str(source),previous_source=str(old))
    runtime['control_status_paths']={'observer':str(source/'observer/live-status.json')}
    if config.get('observation_mode')=='spectator':
        runtime['control'].update(execute=False,input_owner='none_spectator_read_only')
        runtime['observation']['read_only_game_input']=True
        runtime['native_policy']='Spectator capture and offline learning; no game input'
        runtime['neural_adoption']={'stage':'spectator_read_only','enabled':False,
            'own_hero_neural_policy_controls_device':False,'skill_controls_device':False}
        runtime['status']='spectator_read_only_waiting_for_capture_verification'
        if spectator_hz is not None:
            runtime['observation']['target_capture_hz']=spectator_hz
            runtime['spectator_capture_rate']={'target_hz':spectator_hz,'status':'loaded_waiting_for_measurement',
                'source':str(source),'controls_device':False,'all_four_channels_retained':True}
    if config.get('neural_enemy_motion_advice',{}).get('enabled'):
        runtime['native_policy']='Rules and online imitation with gated bounded neural enemy-motion advice'
        runtime['neural_adoption']={'stage':'limited_enemy_motion_advice_with_fallback','enabled':True,
            'own_hero_neural_policy_controls_device':False,'skill_controls_device':False,
            'application_requires_current_checkpoint_and_readiness_gates':True}
    output=ROOT/'runs'/name.replace('nine-hero-latency','nine-hero-latency-gpu')
    held=runtime.get('position_backend_compatibility',{}).get('new_gpu_training_held',False)
    runtime['training'].update(status=runtime['training'].get('status') if held else 'draining_previous_source_before_serial_gpu_handoff',next_source=str(source),next_output=str(output),
        history_observation_sources=histories)
    runtime.setdefault('latency_optimization',{}).update({'status':'loaded_waiting_for_live_measurement','target_ms':150,'all_instances_verified':False,
        'target_endpoint':'guest_pre_input_command_boundary_notification_received','gesture_duration_included_in_target':False,
        'gesture_durations_unchanged':True,'decision_frequency_unchanged':True,'code_equivalence_report':str(ROOT/'runs/latency-equivalence-20261021/equivalence-replay.json')})
    save(pointer,runtime)
    if held:
        runtime['training']['gate_pid']=None;save(pointer,runtime)
        print(json.dumps({'capture_pid':child.pid,'source':str(source),'gpu_gate_pid':None,
            'gpu_training_hold_preserved':True,'emulator_restarted':False}));return
    gate=launch(['E:/miniconda/python.exe',__file__,'--finish-gpu',str(source),str(output),runtime['training']['output']],ROOT/'.runtime',name+'-gpu-gate')
    runtime=json.loads(pointer.read_text(encoding='utf-8'));runtime['training']['gate_pid']=gate.pid;save(pointer,runtime)
    print(json.dumps({'capture_pid':child.pid,'source':str(source),'gpu_gate_pid':gate.pid,'emulator_restarted':False,'live_latency_verified':False}))


if __name__=='__main__':main()
