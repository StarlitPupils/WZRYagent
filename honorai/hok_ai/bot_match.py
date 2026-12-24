"""Two-to-five Android accounts vs official bots: capture, learn, label and touch."""
from __future__ import annotations

import argparse
import gzip
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import json
import math
import subprocess
from pathlib import Path
import threading
import time

from .runtime_threads import configure_cpu_threads
CPU_THREAD_CONFIG=configure_cpu_threads()

from .background_touch import AdbTouch,DeviceLease
from .bot_learning import OpponentLearner
from .bot_policy import BotPolicy
from .bot_navigation import MovementGraph
from .bot_team import TeamCoordinator
from .bot_episode import EndScreenDetector, EpisodeTracker, ManualRestartGate,EndEvidenceWindow
from .bot_observation import identity, position, features, context,actors
from .bot_reward import NativeReward
from .bot_utility import UtilityLearner,UtilityControl
from .bot_recording import MatchRecorder,FrameEvidence
from .bot_reconnect import ReconnectingClient,CollectorRecovery
from .bot_training_gate import FreshMatchGate
from .bot_storage import open_text,open_binary
from .bot_health_controls import InputBackoff
from .bot_consistency_audit import ConsistencyAuditor,windows_notice
from .atomic_json import save as atomic_json_save
from .game_stream import GameClient
from .pipeline_latency import measured
from .position_health import assess_positions

ROOT = Path(__file__).resolve().parents[1]


def hero_binding_status(frame,binding):
    own=[e for e in actors(frame) if e['kind']=='heroes' and e.get('relation_to_self')=='self']
    observed=own[0]['presentation_config_id'] if len(own)==1 else None
    return {'expected_hero_id':binding['hero_id'],'observed_hero_id':observed,
            'status':'unknown' if observed is None else 'matched' if observed==binding['hero_id'] else 'mismatched'}


def live_control_status(armed,waiting,hero):
    if not armed:return 'armed_waiting_for_match'
    if waiting:return 'waiting_for_manual_restart'
    if hero['status']=='mismatched':return 'waiting_for_matching_hero'
    return 'running'


def action_feedback(previous,frame):
    """Observed response to the preceding attempt; temporal association is not acceptance."""
    if previous is None or previous['frame']['session_id']!=frame['session_id']:
        return None
    before=previous['frame']
    old=next((e for e in before['entities'] if e.get('relation_to_self')=='self'),None)
    new=next((e for e in frame['entities'] if e.get('relation_to_self')=='self'),None)
    if not old or not new or identity(old)!=identity(new):return None
    if not before.get('match_clock') or not frame.get('match_clock') or before['match_clock']['source_identity']!=frame['match_clock']['source_identity']:
        return None
    dt=frame['match_clock']['logic_tick_ms']-before['match_clock']['logic_tick_ms']
    if not 0<dt<=2000:return None
    cooldowns={s['core_slot']:s['cooldown_ms'] for s in old.get('client_skills') or [] if s}
    transitions=[{'core_slot':s['core_slot'],'before_ms':cooldowns[s['core_slot']],'after_ms':s['cooldown_ms']}
                 for s in new.get('client_skills') or [] if s and s['core_slot'] in cooldowns and
                 cooldowns[s['core_slot']]<=0<s['cooldown_ms']]
    displacement = [b-a for a,b in zip(old['position_raw'],new['position_raw'])] if position(old) and position(new) else None
    return {'prior_action':previous['label']['action'],'prior_sequence':before['sequence'],'elapsed_game_ms':dt,
            'self_displacement_raw':displacement,'cooldown_start_observations':transitions,
            'game_acceptance_verified':False,'causal_attribution_verified':False}


def validate_config(config):
    if 'position_guard' in config:
        guard=config['position_guard']
        if not isinstance(guard,dict) or set(guard)!={'enabled'} or type(guard['enabled']) is not bool:
            raise ValueError('Position guard requires an explicit boolean enabled flag')
    for key in ('readonly_configurations','readonly_skill_evidence_cache'):
        if key in config and type(config[key]) is not bool:raise ValueError('Control capture cache flags must be boolean')
    duties=(config.get('team_coordination') or {}).get('role_duties') or {}
    if duties.get('enabled'):
        if (config.get('navigation') or {}).get('map_key')!=duties.get('map_key'):raise ValueError('Role-duty map differs from configured navigation map')
        if not config['team_coordination'].get('apply_rule_intents'):raise ValueError('Role duties require active rule intent enforcement')
        if duties.get('farm_side_hint') is not None:
            reference=(ROOT/duties.get('orientation_evidence','')).resolve()
            if not reference.is_relative_to(ROOT/'runs') or not reference.is_file():raise ValueError('Role-duty orientation evidence missing')
            evidence=json.loads(reference.read_text(encoding='utf-8'))
            if evidence.get('passed') is not True or evidence.get('map_key')!=duties.get('map_key') or evidence.get('farm_side_hint')!=duties['farm_side_hint']:
                raise ValueError('Role-duty orientation evidence differs')
    roster=config['roster']; agents=[a for a in config['agents'] if a.get('enabled')]
    if len(roster)!=5 or {a['role_id'] for a in roster}!=set(range(5)):
        raise ValueError('Five-role roster required')
    if not 1<=len(agents)<=5 or any(len({a[k] for a in agents})!=len(agents) for k in ('slot_id','vm_index','serial','port','role_id')):
        raise ValueError('Active agents require distinct device/role/collector bindings')
    roles={a['role_id']:a for a in roster}
    for a in agents:
        if a['hero_id']!=roles[a['role_id']]['hero_id'] or not 1024<=a['port']<=65535:
            raise ValueError('Hero/role/port binding mismatch')
    if config['mode']!='official_bot_match' or config['difficulty']!='lowest':
        raise ValueError('This configuration is for the initial lowest-difficulty bot experiment')
    if (config.get('neural_motion_trial') or {}).get('enabled'):
        from .live_motion_advice import validate_trial
        validate_trial(config['neural_motion_trial'])
        if len(agents)!=5:raise ValueError('Neural movement trial requires the confirmed five-instance roster')
    return agents


def write_json(path,value):
    atomic_json_save(path,value)


def dispatch_with_recovery(touch,action,execute):
    """Drop an uncertain input attempt; never retry the same potentially stale label."""
    try:return touch.dispatch(action,execute=execute)
    except (TimeoutError,ConnectionError,subprocess.TimeoutExpired) as exc:
        if not execute:raise
        return {'status':'input_transport_error','executed':False,'input_outcome_unknown':True,
                'error':f'{type(exc).__name__}: {exc}', 'retry_requires_new_observation':True,
                'pointer_release_verified':False}


def neural_dispatch_evidence(action,result):
    """Count a model correction only if it survives guards and reaches input."""
    advice=action.get('neural_motion_advice')
    if not advice or not advice.get('applied'):return False
    original=advice.get('original_world_vector');final=action.get('world_direction')
    angle=None
    if original and final:
        a=math.hypot(*original);b=math.hypot(*final)
        if a*b>0:angle=math.degrees(math.acos(max(-1.,min(1.,sum(x*y for x,y in zip(original,final))/(a*b)))))
    dispatched=bool(action.get('operation')=='JOYSTICK' and result.get('executed') and angle is not None and angle>=.01)
    advice.update(final_world_direction=final,final_correction_degrees=angle,
                  corrected_movement_dispatched=dispatched,game_acceptance_verified=False)
    return dispatched


def control_capture_client(config,binding,profile):
    """Share immutable configuration only; every live observation stays fresh."""
    readonly=config.get('readonly_configurations',True)
    evidence=config.get('readonly_skill_evidence_cache',True)
    if type(readonly) is not bool or type(evidence) is not bool:raise ValueError('Control capture cache flags must be boolean')
    client=GameClient(port=binding['port'],timeout=3,viewport=profile['resolution'],readonly_configurations=readonly)
    client.readonly_skill_evidence_cache=evidence
    return client


def run_agent(config,binding,output,seconds,execute,stop):
    output.mkdir()
    profile=config['touch_profiles'][binding['touch_profile']]
    learner=OpponentLearner.load(ROOT/binding['model']) if binding.get('model') else OpponentLearner()
    focus_role=binding.get('opponent_focus_role')
    if focus_role:
        if focus_role!={0:'clash',1:'jungle',2:'mid',3:'farm',4:'roam'}.get(binding['role_id']):raise ValueError('Opponent focus must match controlled role')
        if learner.focus is None:
            if binding.get('model'):raise ValueError('Mixed-role model cannot seed a focused learner')
            learner=OpponentLearner(focus_role=focus_role)
        elif learner.focus.role!=focus_role:raise ValueError('Opponent model focus role differs from binding')
        learner.focus.settings=dict(config.get('opponent_role_identification') or {})
        if binding.get('opponent_role_resume'):learner.focus.set_resume(binding['opponent_role_resume'])
    learner.confirmed_bot_camp=config.get('confirmed_bot_camp') if config.get('bot_match_confirmed') else None
    learner.save(output/'initial-opponent-model.npz')
    nav_config=config.get('navigation')
    navigation=MovementGraph.load(ROOT/binding.get('navigation_graph',nav_config['graph']),nav_config['map_key']) if nav_config else None
    if navigation:navigation.save(output/'initial-navigation.json')
    utility=UtilityLearner.load(ROOT/binding['utility_model']) if binding.get('utility_model') else UtilityLearner()
    utility.save(output/'initial-utility-model.npz')
    team_config=config.get('team_coordination') or {}
    team=TeamCoordinator(config['roster'],team_config) if team_config.get('enabled') else None
    policy=BotPolicy(binding,profile,learner,navigation,utility,team,config.get('position_guard'))
    neural=None;neural_dispatched=0
    if (config.get('neural_motion_trial') or {}).get('enabled'):
        from .live_motion_advice import LiveMotionAdvice
        neural=LiveMotionAdvice(config['neural_motion_trial'],binding);policy.enemy_motion_advice=neural
    touch=AdbTouch(config['adb'],binding['serial'],profile)
    reward_config=json.loads((ROOT/config.get('native_reward_config','configs/native_reward.json')).read_text(encoding='utf-8'))
    if reward_config['schema']=='native-reward-v2-role':
        reward_config['role_id']=binding['role_id']
        reward_config['income_weight']=.35 if binding['role_id']==4 else 1.
    reward=NativeReward(reward_config)
    write_json(output/'reward-config.json',reward.config)
    shadow=None
    if config.get('native_candidate'):
        from .bot_reward_training import NativeShadow
        candidate=output/'initial-reward-candidate.pt'
        candidate.write_bytes((ROOT/config['native_candidate']).read_bytes())
        shadow=NativeShadow(candidate)
        if reward.config_hash not in shadow.reward_hashes:raise ValueError('Candidate reward version differs from live reward')
    end_config=config.get('end_screen')
    detector=EndScreenDetector(ROOT/end_config['defeat_reference'],end_config['sha256'],
                variants=[(ROOT/v['path'],v['sha256']) for v in end_config.get('variants',[])],
                victory_variants=[(ROOT/v['path'],v['sha256']) for v in end_config.get('victory_variants',[])]) if end_config else None
    episodes=EpisodeTracker()
    restart=ManualRestartGate()
    start_gate=FreshMatchGate(config.get('require_fresh_match_start',False),resume_scope=binding.get('resume_match_scope'))
    keep_waiting=config.get('wait_for_manual_restart',False)
    end_evidence=[]
    end_window=EndEvidenceWindow(timeout_s=(end_config or {}).get('evidence_timeout_s',30),
        probe_interval_s=(end_config or {}).get('probe_interval_s',1))
    end_unclassified=0
    count, dispatched, failures=0,0,0
    role_task_counts=Counter()
    position_health_counts=Counter();last_position_blocked=False
    transport_failures=0;consecutive_transport_failures=0
    input_backoff=InputBackoff(config.get('recover_input_transport',False))
    status, error='completed',None
    started=time.monotonic()
    previous=None
    reported_hero_mismatches=set()
    stop_path=ROOT/config.get('stop_file','runs/STOP_BOTS')
    compressed=config.get('journal_compression')=='gzip'
    compact=config.get('journal_compression')=='zstd_seekable'
    journal_path=output/('observations.jsonl.zst' if compact else 'observations.jsonl.gz' if compressed else 'observations.jsonl')
    journal_open=lambda:open_text(journal_path,'xt')
    text_open=lambda name:open_text(output/(name+('.zst' if compact else '')),'xt')
    last_checkpoint=started
    recorder=MatchRecorder(output,binding['slot_id'])
    auditor=ConsistencyAuditor(output,binding['slot_id'],config.get('consistency_audit'))
    recovery=CollectorRecovery(config,binding,output)
    try:
        with ReconnectingClient(lambda:control_capture_client(config,binding,profile)) as client, \
                journal_open() as observations, \
                text_open('operations.jsonl') as operations, \
                text_open('opponent-labels.jsonl') as labels, \
                text_open('rewards.jsonl') as rewards, \
                text_open('utility-events.jsonl') as utility_events, \
                text_open('pipeline-timing.jsonl') as pipeline_journal:
            wires=[open_binary(output/('frames.'+ext+('.zst' if compact else '')),'xb') if compact else
                   (output/('frames.'+ext)).open('xb') for ext in ('hks','hke','hkv','hkm')]
            journals={'observations':observations,'operations':operations,'rewards':rewards,
                      'opponent_labels':labels,'utility_events':utility_events,
                      **dict(zip(('hks','hke','hkv','hkm'),wires))}
            try:
                while not stop.is_set() and time.monotonic()-started<seconds:
                    if stop_path.exists():
                        stop.set()
                        status='stopped_by_file'
                        break
                    began=time.monotonic()
                    cycle_started_ns=time.monotonic_ns()
                    starts={key:stream.tell() for key,stream in journals.items()}
                    try:
                        frame,raws=client.pull_with_core(config.get('core_effects_version',5),include_vision=True,vision_version=5,bundle=True,
                                                       include_mechanics=True,mechanics_version=config.get('mechanics_version',9))
                    except (OSError,ValueError) as exc:
                        if not config.get('recover_collector_disconnects',False):raise
                        detail=f'{type(exc).__name__}: {exc}'
                        if recorder.gap(detail):
                            if episodes.current:episodes.current['capture_gap_count']=episodes.current.get('capture_gap_count',0)+1
                            if execute:
                                try:touch.close()
                                except Exception:pass
                            previous=None;learner.previous.clear();utility.reset()
                            if navigation:navigation.previous.clear()
                            policy.last_tick=None;policy.channel_until=0;policy.progress.clear()
                            if neural:neural.reset()
                            policy.utility=UtilityControl(profile,utility)
                        restored=recovery.ensure()
                        write_json(output/'live-status.json',{'status':'waiting_for_collector','frames':count,
                            'input_dispatches':dispatched,'learning_updates':learner.updates,'execute':execute,
                            'error':detail,'capture_gaps':recorder.gap_count,'collector_recovery':restored,
                            'elapsed_s':time.monotonic()-started,'reward':reward.report()})
                        stop.wait(2);continue
                    capture_reset=recorder.active_gap is not None
                    recorder.recovered()
                    bundle_ready_ns=time.monotonic_ns()
                    with FrameEvidence(observations,wires,frame,raws) as evidence, auditor.defer_passed_evidence():
                        if restart.consider(frame):
                            route=touch.route()
                            screenshot=touch.command('exec-out','screencap','-d',route['physical_display'],'-p')
                            if not detector or detector.classify(screenshot)['result'] is None:
                                restart.resume();policy=BotPolicy(binding,profile,learner,navigation,utility,team,config.get('position_guard'))
                                if neural:neural.reset();policy.enemy_motion_advice=neural
                                utility.reset()
                                learner.previous.clear()
                                if navigation:navigation.previous.clear()
                                previous=None;end_window.reset();end_unclassified=0
                        armed=start_gate.consider(frame)
                        recording_active=armed and not restart.waiting
                        hero_binding=hero_binding_status(frame,binding)
                        learning_active=recording_active and hero_binding['status']=='matched'
                        position_health=assess_positions(frame,config.get('position_guard'))
                        position_health_counts[position_health['status']]+=1
                        position_blocked=position_health['enabled'] and position_health['blocked']
                        if position_blocked:
                            learning_active=False;previous=None
                            learner.previous.clear();utility.reset()
                            if navigation:navigation.previous.clear()
                        # Transition-only warnings: paused replays and settlement are not read faults.
                        bad=recording_active and position_health['status']=='blocked_incomplete_positions'
                        if bad and not last_position_blocked:
                            write_json(output/'position-health-alert.json',{'unix_s':time.time(),**position_health,
                                'slot':binding['slot_id'],'input_blocked':True,'online_learning_blocked':True})
                            if config.get('consistency_audit',{}).get('desktop_notifications'):
                                windows_notice(f"实例 {binding.get('vm_index')}：局内英雄坐标不完整，已拦截后续操作及在线学习，正在释放轮盘。原始数据继续保存，请查看网页坐标状态。")
                        last_position_blocked=bad
                        mismatch_key=(frame['session_id'],(frame.get('match_clock') or {}).get('source_identity'),hero_binding['observed_hero_id'])
                        if recording_active and hero_binding['status']=='mismatched' and mismatch_key not in reported_hero_mismatches:
                            reported_hero_mismatches.add(mismatch_key)
                            write_json(output/'hero-binding-alert.json',{'sequence':frame['sequence'],'unix_s':time.time(),
                                'vm_index':binding.get('vm_index'),'slot':binding['slot_id'],**hero_binding,
                                'input_blocked':True,'role_learning_blocked':True})
                            if config.get('consistency_audit',{}).get('desktop_notifications'):
                                windows_notice(f"实例 {binding.get('vm_index')} 英雄不匹配：配置 {binding['hero_id']}，实读 {hero_binding['observed_hero_id']}。已停止该路操作与专项学习，继续记录。")
                        if not learning_active:learner.previous.clear()
                        audit_report=auditor.check(frame,raws,active=recording_active)
                        if audit_report and audit_report['status']!='passed':
                            learning_active=False
                            learner.previous.clear();utility.reset()
                            if navigation:navigation.previous.clear()
                        if recording_active:episodes.observe(frame)
                        if learning_active:
                            if navigation:navigation.observe(frame)
                            if config.get('infer_bot_camp_from_self') and config.get('bot_match_confirmed') and frame.get('self_camp') in (1,2):
                                learner.confirmed_bot_camp=3-frame['self_camp']
                        for label in learner.observe(frame) if learning_active else ():
                            labels.write(json.dumps(label,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
                        if learner.focus:
                            selected={learner.focus.assignment} if learner.focus.assignment else set()
                            selected.update(identity(a) for a in actors(frame) if a.get('relation_to_self')=='self')
                            utility.learning_identities=selected
                        for event in utility.observe(frame) if learning_active else ():
                            utility_events.write(json.dumps(event,ensure_ascii=False,allow_nan=False)+'\n')
                            if learner.focus and tuple(event['actor_identity'])==learner.focus.assignment and event.get('used_for_learning'):
                                learner.habits['utility_events'][event['action']]+=1
                        if neural:
                            if learning_active:neural.update(frame,learner.focus.report() if learner.focus else None)
                            else:neural.reset()
                        if audit_report and audit_report['status']!='passed':
                            policy.channel_until=0
                            action={'schema':'native-touch-label-v1','agent':binding['slot_id'],
                                'session_id':frame['session_id'],'source_sequence':frame['sequence'],
                                'source_tick':frame.get('source_tick'),
                                'deadline_host_ns':frame['host_receive_perf_ns']+750_000_000,
                                'action':'NOOP','operation':'NOOP','reason':'capture_consistency_audit_error' if audit_report['status']=='error' else 'capture_consistency_audit_unverified',
                                'game_acceptance_verified':False}
                        else:action=policy.decide(frame)
                        if position_blocked:
                            policy.last_tick=None;policy.locked_target=None;policy.channel_until=0
                            policy.last_move_position=None;policy.last_move_target=None;policy.progress.clear()
                            if policy.jungle:policy.jungle.reset()
                            action.update(action='NOOP',operation='NOOP',reason='global_hero_positions_unavailable',
                                decision_source='position_completeness_guard',position_health=position_health)
                        if frame.get('match_clock') is None:
                            action.update(action='NOOP',operation='NOOP',reason='clock_unknown_wait_for_result_evidence')
                        if restart.waiting:action.update(action='NOOP',operation='NOOP',reason='waiting_for_manual_restart')
                        if not armed:action.update(action='NOOP',operation='NOOP',reason='armed_waiting_for_fresh_match_start')
                        if audit_report and audit_report['status']!='passed':
                            action.update(action='NOOP',operation='NOOP',reason='capture_consistency_audit_error' if audit_report['status']=='error' else 'capture_consistency_audit_unverified',
                                          consistency_audit_evidence=audit_report['evidence_directory'])
                        feedback=action_feedback(previous,frame)
                        if stop.is_set() or stop_path.exists():
                            stop.set()
                            action.update(action='NOOP',operation='NOOP',reason='stop_requested')
                        dispatch_started_ns=time.monotonic_ns()
                        if input_backoff.blocked(time.monotonic()):
                            policy.utility.after_dispatch(action,{'executed':False})
                            policy.channel_until=0
                            action.update(action='NOOP',operation='NOOP',reason='input_transport_backoff_requires_fresh_observation')
                            result={'status':'input_backoff','executed':False,'retry_requires_new_observation':True}
                        else:result=dispatch_with_recovery(touch,action,execute)
                        dispatch_finished_ns=time.monotonic_ns()
                        neural_dispatched+=int(neural_dispatch_evidence(action,result))
                        if neural:neural.record_control_result(action,result)
                        if action.get('role_task'):role_task_counts[action['role_task']]+=1
                    input_backoff.observe(result,time.monotonic())
                    if result.get('status')=='input_transport_error':
                        transport_failures+=1;consecutive_transport_failures+=1
                    elif result.get('executed'):
                        consecutive_transport_failures=0
                    policy.utility.after_dispatch(action,result)
                    reward_row=reward.transition(previous,frame,active=learning_active)
                    rewards.write(json.dumps({'type':'transition','source_sequence':frame['sequence'],**reward_row},ensure_ascii=False,allow_nan=False)+'\n')
                    shadow_prediction=None
                    if shadow and learning_active:
                        shadow_own,shadow_problem=context(frame,binding['hero_id'])
                        if not shadow_problem:shadow_prediction=shadow.predict_frame(frame,shadow_own,binding['role_id'])
                    pipeline_timing={
                        'bundle_to_dispatch_start':(dispatch_started_ns-bundle_ready_ns)/1e6,
                        'dispatch':(dispatch_finished_ns-dispatch_started_ns)/1e6,
                        'bulk_evidence_after_input':evidence.record_ms,
                        'observation_to_dispatch_start':(dispatch_started_ns-frame['host_receive_perf_ns'])/1e6,
                        'observation_to_dispatch_end':(dispatch_finished_ns-frame['host_receive_perf_ns'])/1e6}
                    pipeline_budget=measured(frame,action,result,bundle_ready_ns=bundle_ready_ns,
                        decision_start_ns=bundle_ready_ns,dispatch_end_ns=dispatch_finished_ns,record_ms=evidence.record_ms)
                    if execute and not frame.get('match_clock'):
                        try:touch.prepare_idle()
                        except (OSError,RuntimeError,subprocess.SubprocessError):pass
                    if frame.get('bundle_request_start_perf_ns') is not None:
                        pipeline_timing.update(
                            request_to_dispatch_start=(dispatch_started_ns-frame['bundle_request_start_perf_ns'])/1e6,
                            request_to_dispatch_end=(dispatch_finished_ns-frame['bundle_request_start_perf_ns'])/1e6)
                    operations.write(json.dumps({'label':action,'dispatch':result,'prior_action_feedback':feedback,
                                                 'hero_binding':hero_binding,
                                                 'learning_active':learning_active,'capture_reset':capture_reset,
                                                 'position_health':position_health,
                                                 'reward_candidate_shadow':shadow_prediction,
                                                 'consistency_audit':auditor.status() if audit_report else None,
                                                 'pipeline_timing_ms':pipeline_timing,'pipeline_latency':pipeline_budget},ensure_ascii=False,allow_nan=False)+'\n')
                    previous={'label':action,'frame':frame,'dispatch':result} if learning_active else None
                    flush_started_ns=time.monotonic_ns()
                    observations.flush();operations.flush();labels.flush();rewards.flush();utility_events.flush()
                    for stream in wires:stream.flush()
                    flush_finished_ns=time.monotonic_ns()
                    count+=1;dispatched+=int(result['executed'])
                    recorder.commit(frame,count-1,{key:[starts[key],stream.tell()] for key,stream in journals.items()},active=recording_active)
                    commit_finished_ns=time.monotonic_ns()
                    if audit_report and config.get('consistency_audit',{}).get('save_screenshot',False):
                        evidence=Path(audit_report['evidence_directory'])
                        try:
                            route=touch.route()
                            screenshot=touch.command('exec-out','screencap','-d',route['physical_display'],'-p')
                            (evidence/'screen-after-audit.png').write_bytes(screenshot)
                            write_json(evidence/'screenshot-timing.json',{'host_perf_ns':time.monotonic_ns(),
                                'snapshot_receive_perf_ns':frame['host_receive_perf_ns'],
                                'atomic_with_snapshot':False,'automatic_visual_match_verified':False})
                        except (OSError,RuntimeError,ValueError,subprocess.TimeoutExpired) as exc:
                            write_json(evidence/'screenshot-error.json',{'error':f'{type(exc).__name__}: {exc}'})
                    if consecutive_transport_failures>=3 and not input_backoff.enabled:
                        raise RuntimeError('Three input transport failures without a confirmed successful dispatch')
                    end_window.observe(frame.get('match_clock') is None,time.monotonic())
                    if detector and end_window.probe_due(time.monotonic()) and armed and not restart.waiting:
                        screenshot=None
                        try:
                            route=touch.route()
                            screenshot=touch.command('exec-out','screencap','-d',route['physical_display'],'-p')
                            detected=detector.classify(screenshot)
                        except (OSError,RuntimeError,ValueError,subprocess.TimeoutExpired) as exc:
                            detected={'result':None,'source':'end_screen_probe_failed','error':f'{type(exc).__name__}: {exc}'}
                            write_json(output/'end-screen-probe-error.json',{'sequence':frame['sequence'],**detected})
                        confirmed=end_window.detected(detected['result'],time.monotonic())
                        if screenshot is not None and end_unclassified<2 and detected['result'] is None:
                            name='unclassified-end-'+str(frame['sequence'])+'.png';(output/name).write_bytes(screenshot)
                            end_evidence.append({'image':name,**detected})
                            end_unclassified+=1
                        if detected['result'] in ('defeat','victory'):
                            name='end-screen-'+str(len(end_evidence)+1)+'.png';(output/name).write_bytes(screenshot)
                            end_evidence.append({'image':name,**detected})
                        if confirmed:
                            finished=episodes.finish('visual_match_end',detected['result'])
                            outcome={'type':'outcome',**reward.terminal(finished)}
                            rewards.write(json.dumps(outcome,ensure_ascii=False,allow_nan=False)+'\n');rewards.flush()
                            recorder.finish('visual_match_end',finished,outcome,end_evidence)
                            if keep_waiting:restart.hold();previous=None;learner.previous.clear()
                            else:status='match_ended';break
                    if keep_waiting and end_window.expired(time.monotonic()) and armed and not restart.waiting:
                        finished=episodes.finish('telemetry_unavailable')
                        recorder.finish('telemetry_unavailable',finished,evidence=end_evidence)
                        restart.hold();previous=None;learner.previous.clear()
                    if count%10==0:
                        write_json(output/'live-status.json',{'status':live_control_status(armed,restart.waiting,hero_binding),
                            'frames':count,'input_dispatches':dispatched,'learning_updates':learner.updates,
                            'game_time_s':frame.get('match_clock_seconds'),'last_action':action['action'],
                            'last_action_reason':action.get('reason'),'hero_binding':hero_binding,
                            'position_health':position_health,'position_health_counts':dict(position_health_counts),
                            'elapsed_s':time.monotonic()-started,'execute':execute,'reward':reward.report(),'utilities':utility.report(),
                            'opponent_role_focus':learner.focus.report() if learner.focus else None,
                            'role_duty':{'assigned':action.get('role_duty') or action.get('team_intent'),
                                'task':action.get('role_task'),'decision_source':action.get('decision_source'),
                                'action_reason':action.get('reason'),'task_counts':dict(role_task_counts)},
                            'input_transport_failures':transport_failures,'capture_gaps':recorder.gap_count,
                            'input_backoff':input_backoff.report(time.monotonic()),
                            'end_evidence_window':end_window.report(time.monotonic()),
                            'consistency_audit':auditor.status(),
                            'decision_hz':config.get('decision_hz',2),'cpu_thread_environment':CPU_THREAD_CONFIG,
                            'neural_motion_trial':{'enabled':True,'checkpoint_sha256':neural.settings['checkpoint_sha256'],
                                'experimental_user_authorized':True,'offline_promotion_gate_passed':False,
                                'requests':neural.requests,'proposed_corrections':neural.applied,
                                'decision_counts':dict(neural.decisions),'last_control_step':neural.last_control_step,
                                'corrected_movement_dispatches':neural_dispatched,'last':neural.last} if neural else {'enabled':False},
                            'last_pipeline_timing_ms':pipeline_timing,
                            'game_paused':(frame.get('match_clock') or {}).get('paused')})
                        write_json(output/'episodes.json',{'end_screen_evidence':end_evidence,**episodes.report()})
                        if learner.focus:write_json(output/'opponent-role-habits.json',learner.habit_report())
                    if time.monotonic()-last_checkpoint>=60:
                        temp=output/('checkpoint-'+str(count)+'.npz.tmp')
                        learner.save(temp);temp.replace(output/'latest-model.npz')
                        if navigation:
                            temp=output/('navigation-'+str(count)+'.json.tmp')
                            navigation.save(temp);temp.replace(output/'latest-navigation.json')
                        temp=output/('utility-'+str(count)+'.npz.tmp');utility.save(temp);temp.replace(output/'latest-utility-model.npz')
                        last_checkpoint=time.monotonic()
                    work_finished_ns=time.monotonic_ns()
                    period=1/config.get('decision_hz',2)
                    planned_wait=max(0,period-(time.monotonic()-began))
                    pipeline_journal.write(json.dumps({'source_sequence':frame['sequence'],
                        'host_cycle_start_ns':cycle_started_ns,'operation':action['operation'],
                        'executed':result.get('executed',False),'decision_hz':config.get('decision_hz',2),
                        'timing_ms':{**pipeline_timing,
                            'capture_bundle':(bundle_ready_ns-cycle_started_ns)/1e6,
                            'journal_flush':(flush_finished_ns-flush_started_ns)/1e6,
                            'index_commit':(commit_finished_ns-flush_finished_ns)/1e6,
                            'cycle_work':(work_finished_ns-cycle_started_ns)/1e6,
                            'planned_wait':planned_wait*1000},
                        'pipeline_latency':pipeline_budget,'game_effect_latency_verified':False},separators=(',',':'),allow_nan=False)+'\n')
                    pipeline_journal.flush()
                    stop.wait(max(0,period-(time.monotonic()-began)))
            finally:
                for stream in wires:stream.close()
    except Exception as exc:
        status,error='failed',f'{type(exc).__name__}: {exc}'
        failures+=1
        stop.set()
    finally:
        cleanup_error=None;cleanup_events=[]
        auditor.finish()
        try:cleanup_events=touch.close()
        except Exception as exc:
            cleanup_error=f'{type(exc).__name__}: {exc}'
            status='failed';error=error or cleanup_error;failures+=1;stop.set()
        learner.save(output/'opponent-model.npz')
        if learner.focus:write_json(output/'opponent-role-habits.json',learner.habit_report())
        utility.save(output/'utility-model.npz')
        if navigation:navigation.save(output/'navigation.json')
        finished=episodes.finish(status)
        recorder.finish(status,finished,evidence=end_evidence)
        write_json(output/'episodes.json',{'end_screen_evidence':end_evidence,**episodes.report()})
        report={'status':status,'error':error,'frames':count,'input_dispatches':dispatched,
                'neural_motion_trial':{'enabled':True,'checkpoint_sha256':neural.settings['checkpoint_sha256'],
                    'requests':neural.requests,'proposed_corrections':neural.applied,'corrected_movement_dispatches':neural_dispatched,
                    'decision_counts':dict(neural.decisions),'last_control_step':neural.last_control_step,
                    'experimental_user_authorized':True,'offline_promotion_gate_passed':False} if neural else {'enabled':False},
                'learning_updates':learner.updates,'class_counts':dict(learner.counts),'execute':execute,
                'role_duty_task_counts':dict(role_task_counts),
                'position_health_counts':dict(position_health_counts),
                'input_transport_failures':transport_failures,
                'capture_gaps':recorder.gap_count,
                'consistency_audit':auditor.status(),
                'elapsed_s':time.monotonic()-started,'full_game_learning_complete':False,
                'opponent_intent_observed':False,'server_acceptance_verified':False,
                'episodes':episodes.finished,'navigation_nodes':len(navigation.points) if navigation else 0,
                'end_screen_evidence':end_evidence,'pointer_cleanup_error':cleanup_error,
                'pointer_cleanup_events':cleanup_events,'reward':reward.report(),'utilities':utility.report(),'reward_candidate_shadow_enabled':shadow is not None}
        write_json(output/'report.json',report)
        write_json(output/'live-status.json',{'status':status,'frames':count,'input_dispatches':dispatched,
                    'learning_updates':learner.updates,'execute':execute,'elapsed_s':time.monotonic()-started,'error':error})
    return {'agent':binding['slot_id'],**report}


def run(config,output,seconds=10,execute=False):
    agents=validate_config(config)
    if not math.isfinite(seconds) or not 0<seconds<=86400:
        raise ValueError('Choose a finite run duration up to 24 hours')
    if not .2<=config.get('decision_hz',2)<=10:
        raise ValueError('Decision frequency outside supported bounds')
    if config.get('journal_compression') not in (None,'gzip','zstd_seekable'):
        raise ValueError('Unsupported observation journal compression')
    if config.get('agent_execution','thread') not in ('thread','process'):
        raise ValueError('Unknown account execution backend')
    if execute and not config.get('bot_match_confirmed'):
        raise ValueError('Confirm both accounts are in the intended bot match before executing')
    output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    write_json(output/'config.json',config)
    source_dir=output/'source';source_dir.mkdir()
    for name in ('bot_match.py','bot_policy.py','bot_learning.py','bot_observation.py','background_touch.py',
                 'game_stream.py','core_stream.py','mechanics_stream.py','buff_catalog.py','bot_navigation.py','bot_episode.py','persistent_touch.py','bot_reward.py','bot_role_reward.py','bot_outcome_credit.py','bot_training_gate.py','bot_roles.py','bot_reward_training.py','bot_rich_features.py','bot_utility.py','torch_device.py','bot_tower_guard.py','bot_jungle_tactics.py','bot_consistency_audit.py','bot_aim.py','atomic_json.py','bot_storage.py','bot_replay_view.py','bot_recording.py','bot_reconnect.py','bot_health_controls.py','runtime_threads.py','cooldown_quality.py','observation_views.py','bot_team.py','bot_team_data.py','bot_cooperative.py','bot_team_training.py'):
        (source_dir/name).write_bytes((ROOT/'hok_ai'/name).read_bytes())
    (source_dir/'pipeline_latency.py').write_bytes((ROOT/'hok_ai/pipeline_latency.py').read_bytes())
    (source_dir/'agent_processes.py').write_bytes((ROOT/'hok_ai/agent_processes.py').read_bytes())
    for name in ('live_motion_inputs.py','live_motion_advice.py','live_motion_server.py','motion_protocol.py','frozen_observer.py',
                 'bot_observer.py','bot_skill_effects.py','observer_networks.py','compact_samples.py','frozen_json.py','indexed_buff_catalog.py','role_duties.py','position_health.py'):
        (source_dir/name).write_bytes((ROOT/'hok_ai'/name).read_bytes())
    (source_dir/'bot-pointer.sh').write_bytes((ROOT/'native/bot-pointer.sh').read_bytes())
    item_catalog=ROOT/'configs/official_support_items_20261020.json'
    if item_catalog.is_file():(source_dir/item_catalog.name).write_bytes(item_catalog.read_bytes())
    buff_catalog=ROOT/'configs/native_buff_catalog.json'
    if buff_catalog.is_file():(source_dir/buff_catalog.name).write_bytes(buff_catalog.read_bytes())
    stop=threading.Event()
    reports=[]
    try:
        if config.get('agent_execution')=='process':
            from .agent_processes import run_isolated
            reports=run_isolated(run_agent,config,agents,output,seconds,execute,ROOT/'.runtime/bot-control')
            return reports
        with ExitStack() as leases:
            for agent in sorted(agents,key=lambda a:a['serial']):
                leases.enter_context(DeviceLease(ROOT/'.runtime/bot-control',agent['serial']))
            with ThreadPoolExecutor(max_workers=len(agents)) as pool:
                futures=[pool.submit(run_agent,config,a,output/a['slot_id'],seconds,execute,stop) for a in agents]
                try:
                    for future in as_completed(futures):reports.append(future.result())
                finally:
                    stop.set()
    finally:
        write_json(output/'summary.json',{'agents':reports,'execute':execute,'five_account_match_verified':False,
                                         'requested_difficulty':config['difficulty'],
                                         'difficulty_level_independently_verified':config.get('difficulty_verified',False)})
    return reports


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/bot_match.json')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=10)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    config=json.loads(args.config.read_text(encoding='utf-8'))
    reports=run(config,args.output,args.seconds,args.execute)
    print(json.dumps(reports,ensure_ascii=False,indent=2))
    if any(r['status']=='failed' for r in reports):raise SystemExit(1)


if __name__=='__main__':main()
