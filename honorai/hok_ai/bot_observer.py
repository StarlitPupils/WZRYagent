"""Exclusive match capture; optional explicitly authorized Zhong Kui control."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from contextlib import ExitStack,nullcontext
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from .runtime_threads import configure_cpu_threads
configure_cpu_threads()
from .atomic_json import save
from .background_touch import DeviceLease
from .bot_consistency_audit import ConsistencyAuditor, windows_notice
from .bot_episode import EpisodeTracker, EndEvidenceWindow, EndScreenDetector
from .bot_learning import OpponentLearner
from .bot_observation import actors, identity, active,sorted_heroes
from .bot_recording import MatchRecorder, FrameEvidence
from .bot_reconnect import CollectorRecovery, ReconnectingClient
from .bot_rich_features import rich_features
from .bot_storage import open_text, open_binary
from .bot_utility import UtilityLearner
from .cooldown_quality import usable,observed_skill
from .game_stream import GameClient
from .capture_stagnation import EnemyStagnationGuard,current_alert_notice
from .wire_capture import ArchiveIdle
from .android_capture import AndroidCapture
from .pipeline_latency import measured,LatencyWindow
from .capture_cadence import capture_hz,CaptureCadence

ROOT=Path(__file__).resolve().parents[1]
ROLES=('clash','jungle','mid','farm','roam')
HEROES=(166,107,106,133,175)
SLOTS=(0,1,2,3,5,6,7)


def skill_observations(actor):
    result={}
    for slot in SLOTS:
        rows=[s for s in actor.get('client_skills') or [] if s and s.get('core_slot')==slot]
        if len(rows)==1 and usable(actor,slot):result[slot]=dict(observed_skill(actor,rows[0]))
    return result


def player_context(frame,own):
    """Ten player tokens, with value masks and ego/camp-normalized geometry."""
    players=sorted_heroes(frame)
    tokens=[];sign=1 if own['camp']==1 else -1
    for a in players[:10]:
        hp,maximum=a.get('hp'),a.get('max_hp');level=(a.get('client_values') or {}).get('level')
        battle=(a.get('client_control') or {}).get('is_in_battle')
        dx=a['position_raw'][0]-own['position_raw'][0];dz=a['position_raw'][2]-own['position_raw'][2]
        values=[sign*dx/60000,sign*dz/60000,hp/maximum if hp is not None and maximum else None,
                a['presentation_config_id']/1000,float(a['camp']==own['camp']),
                level/15 if level is not None else None,float(battle) if type(battle) is bool else None,
                math.hypot(dx,dz)/60000]
        known=[type(v) in (int,float) and math.isfinite(v) for v in values]
        tokens.append([max(-4,min(4,v)) if k else 0 for v,k in zip(values,known)]+[int(k) for k in known])
    mask=[True]*len(tokens)
    while len(tokens)<10:tokens.append([0]*16);mask.append(False)
    return tokens,mask


class DemonstrationTracker:
    """Infer interval events conservatively; never call cooldown a verified cast."""
    def __init__(self):
        self.previous={};self.scope=None;self.last_tick=None;self.recent=deque();self.counts=Counter()
        self.player_transitions=[]
        self.history_segment=0

    def reset(self):
        self.previous.clear();self.scope=None;self.last_tick=None;self.recent.clear()
        self.player_transitions=[]
        self.history_segment+=1

    def observe(self,frame,role_by_identity,*,identities_to_track=None):
        self.player_transitions=[]
        clock=frame.get('match_clock')
        if not clock or clock.get('paused'):self.reset();return [],[]
        tick=clock['logic_tick_ms'];scope=(frame['session_id'],clock['source_identity'])
        if scope!=self.scope or self.last_tick is not None and tick<self.last_tick:
            self.reset();self.scope=scope
        self.last_tick=tick
        while self.recent and tick-self.recent[0]['to_tick_ms']>3000:self.recent.popleft()
        following={};samples=[];events=[]
        for a in actors(frame):
            if a['kind']!='heroes' or not active(a):continue
            key=identity(a)
            if identities_to_track is not None and key not in identities_to_track:continue
            old=self.previous.get(key)
            # The original accumulation path retains exactly this old context
            # for repeated/short ticks. Avoid building features it discards.
            if old is not None and 0<=tick-old['tick']<80:
                following[key]=old;continue
            slots=skill_observations(a)
            context,context_mask=player_context(frame,a)
            current={'tick':tick,'features':rich_features(frame,a).tolist(),'slots':slots,
                     'players':context,'player_mask':context_mask,
                     'position':list(a['position_raw']),'control':dict(a.get('client_control') or {}),
                     'role_id':role_by_identity.get(key),'camp':a['camp']}
            following[key]=current
            if old is None:continue
            dt=tick-old['tick']
            if dt==0:following[key]=old;continue
            # Native logic advances in 66ms increments. Accumulate short intervals
            # instead of dropping them and breaking every recurrent sequence.
            if 0<dt<80:following[key]=old;continue
            if not 80<=dt<=1500:continue
            labels=[0]*len(SLOTS);known=[False]*len(SLOTS)
            for i,slot in enumerate(SLOTS):
                # Basic attack and recall are not reliably identified by a CD jump.
                # Their absence of a jump must not become a negative action label.
                if slot not in (1,2,3,5,6):continue
                b,c=old['slots'].get(slot),slots.get(slot)
                if not b or not c or b.get('config_id')!=c.get('config_id'):continue
                cd=c.get('cooldown_ms')
                if b.get('cooldown_ms')!=0 or b.get('is_cd_ready') is not True:continue
                if not isinstance(cd,(int,float)) or not math.isfinite(cd):continue
                positive=cd>100
                negative=cd==0 and c.get('is_cd_ready') is True
                if not (positive or negative):continue
                known[i]=True;labels[i]=int(positive)
                if positive:
                    e={'type':'skill_cooldown_transition_proxy','actor_identity':list(key),
                       'camp':a['camp'],'role_id':current['role_id'],'core_slot':slot,'config_id':c.get('config_id'),
                       'from_tick_ms':old['tick'],'to_tick_ms':tick,'source_sequence':frame['sequence'],
                       'reported_target_object_id':c.get('target_object_id'),
                       'target_intent_verified':False,'actual_input_observed':False,
                       'game_acceptance_verified':False,'hit_verified':False}
                    for prior in self.recent:
                        if prior['camp']!=a['camp']:continue
                        same_actor=prior['actor_identity']==list(key)
                        same_target=(c.get('target_object_id') not in (None,0) and
                                     prior['reported_target_object_id']==c['target_object_id'])
                        if same_actor or same_target:
                            events.append({'type':'skill_sequence_proxy' if same_actor else 'same_target_coordination_proxy',
                                'first':prior,'second':e,'order_known':prior['to_tick_ms']<=old['tick'],
                                'causal_coordination_verified':False})
                    events.append(e);self.recent.append(e);self.counts[str(slot)]+=1
            role=current['role_id']
            control=old['control'];other=current['control']
            dx=a['position_raw'][0]-old['position'][0];dz=a['position_raw'][2]-old['position'][2]
            length=math.hypot(dx,dz);direction=None
            if (length<=12000 and not any(c.get(k) for c in (control,other) for k in ('no_move','frozen'))):
                sign=1 if a['camp']==1 else -1
                direction=16 if length<80 else round(math.atan2(sign*dz,sign*dx)/(2*math.pi)*16)%16
            row={'schema':'native-observer-demonstration-v1','scope':list(scope),
                'actor_identity':list(key),'role_id':role,'hero_id':a['presentation_config_id'],
                'source_sequence':frame['sequence'],'from_tick_ms':old['tick'],'to_tick_ms':tick,
                'features':old['features'],'direction_proxy':direction,'skill_transition_labels':labels,
                'players':old['players'],'player_mask':old['player_mask'],
                'skill_transition_known':known,'slot_order':list(SLOTS),'actual_input_observed':False,
                'skill_success_verified':False,'movement_may_include_forced_displacement':True,
                'relation_to_observer':'spectated' if frame.get('spectator_observation') else
                    'enemy' if a['camp']!=frame.get('self_camp') else 'friendly'}
            if frame.get('spectator_observation'):
                row.update(observation_mode='spectator',
                    training_split_group=frame['spectator_observation']['training_split_group'])
                partition=frame['spectator_observation'].get('prospective_training_partition')
                if partition is not None:row['prospective_training_partition']=partition
            row['history_segment']=self.history_segment
            self.player_transitions.append({**row,'schema':'native-observer-player-transition-v1',
                'used_for_specialized_training':role is not None and old['role_id']==role})
            if role is not None and old['role_id']==role:samples.append(row)
        self.previous=following
        return samples,events


def run(config,output,seconds):
    spectator_mode=config.get('observation_mode')=='spectator'
    if spectator_mode and config.get('execute_control'):raise ValueError('Spectator mode cannot enable game input')
    frequency=capture_hz(config);cadence=CaptureCadence(frequency)
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    save(output/'config.json',config)
    binding=config['observer_binding'];profile=config['touch_profiles'][binding['touch_profile']]
    teacher_heroes=tuple(config.get('teacher_hero_ids',HEROES))
    if len(teacher_heroes)!=5 or len(set(teacher_heroes))!=5:raise ValueError('Five distinct teacher heroes required')
    agent=output/'observer';agent.mkdir();source=output/'source';source.mkdir()
    for name in ('bot_observer.py','bot_learning.py','bot_roles.py','bot_rich_features.py','cooldown_quality.py',
                 'bot_recording.py','bot_storage.py','game_stream.py','bot_consistency_audit.py','capture_stagnation.py',
                 'observer_control.py','bot_observer_training.py','bot_skill_effects.py','android_capture.py',
                 'pipeline_latency.py','observation_views.py','bot_observation.py','compact_samples.py','neural_motion_advice.py','prepared_training.py',
                 'core_stream.py','mechanics_stream.py','bot_utility.py','spectator_observation.py','capture_cadence.py',
                 'buff_catalog.py','frozen_json.py','strict_json_guard.py','spectator_partitions.py','archive_prefetch.py'):
        (source/name).write_bytes((ROOT/'hok_ai'/name).read_bytes())
    if config.get('wire_capture_source'):
        (source/'wire_capture.py').write_bytes((ROOT/'hok_ai/wire_capture.py').read_bytes())
        (source/'parallel_bundle.h').write_bytes((ROOT/'native/parallel_bundle.h').read_bytes())
    for name in ('bot_policy.py','background_touch.py','persistent_touch.py','bot_aim.py','bot_tower_guard.py','atomic_json.py'):
        (source/name).write_bytes((ROOT/'hok_ai'/name).read_bytes())
    (source/'bot-pointer.sh').write_bytes((ROOT/'native/bot-pointer.sh').read_bytes())
    for name in ('game_collector.c','state_collector.c','position_backend_guard.h','core_vision_reader.h',
                 'core_mechanics_reader.h','core_effect_reader.h','core_buff_handle_rule.h','strict_json_guard.c'):
        (source/name).write_bytes((ROOT/'native'/name).read_bytes())
    from .bot_recording import _json_guard
    if _json_guard is not None:
        guard_path=Path(_json_guard.BINARY_PATH);(source/guard_path.name).write_bytes(guard_path.read_bytes())
    recorder=MatchRecorder(agent,'observer');episodes=EpisodeTracker();tracker=DemonstrationTracker()
    auditor=ConsistencyAuditor(agent,'observer',config.get('consistency_audit'))
    learners={r:OpponentLearner(focus_role=r) for r in ROLES}
    for l in learners.values():l.focus.settings=dict(config.get('opponent_role_identification') or {})
    utility=UtilityLearner();recovery=CollectorRecovery(config,binding,agent);stagnation=EnemyStagnationGuard()
    from .spectator_observation import SpectatorObservation,analysis_view
    spectator=SpectatorObservation(config.get('spectator_training_group',str(output)),
        user_confirmed_pause=config.get('spectator_user_confirmed_pause'),
        partition=(config.get('spectator_partition_reservation') or {}).get('partition')) if spectator_mode else None
    screenshots=AndroidCapture(config['adb'],binding['serial'],profile['resolution'])
    controller=None
    if config.get('execute_control'):
        from .observer_control import ZhongKuiControl
        controller=ZhongKuiControl(config)
    end=config.get('end_screen');detector=None
    if end:
        detector=EndScreenDetector(ROOT/end['defeat_reference'],end['sha256'],
            variants=[(ROOT/v['path'],v['sha256']) for v in end.get('variants',[])],
            victory_variants=[(ROOT/v['path'],v['sha256']) for v in end.get('victory_variants',[])])
    end_window=EndEvidenceWindow();frames=0;samples_count=0;started=time.monotonic();error=None
    position_backend_alert=False
    evidence=[];last_scope=None;last_tick=None;closed_scope=None;last_save=started;match_serial=0
    roster_alerts=set();pattern_counts=Counter()
    active_integrity_alert=None;latencies=LatencyWindow()
    def checkpoint():
        if spectator:spectator.save_models(agent)
        for role,l in learners.items():
            temp=agent/(role+'-model.tmp.npz');l.save(temp);temp.replace(agent/(role+'-latest-model.npz'))
        temp=agent/'utility-model.tmp.npz';utility.save(temp);temp.replace(agent/'latest-utility-model.npz')
        if controller:
            temp=agent/'control-model.tmp.npz';controller.learner.save(temp);temp.replace(agent/'latest-control-model.npz')
    try:
        # Archive consumers never open the collector or dispatch input. Multiple
        # immutable segments may drain without competing for a device lease.
        lease=nullcontext() if config.get('wire_capture_source') and spectator_mode and not config.get('execute_control') else DeviceLease(ROOT/'.runtime/bot-control',binding['serial'])
        with lease, ExitStack() as stack:
            compression_pool=None
            if config.get('overlap_observation_compression',False):
                from concurrent.futures import ThreadPoolExecutor
                compression_pool=stack.enter_context(ThreadPoolExecutor(max_workers=1,thread_name_prefix='observation-compression'))
            if config.get('wire_capture_source'):
                if not spectator_mode or config.get('execute_control'):raise ValueError('Archive acquisition is read-only spectator mode')
                from .wire_capture import ArchiveGameClient
                client=ArchiveGameClient(config['wire_capture_source'],viewport=profile['resolution'],timeout=30,
                    start_index_offset=config.get('wire_capture_start_index_offset',0),
                    expected_run_row=config.get('wire_capture_start_run_row'))
                client.readonly_skill_evidence_cache=config.get('readonly_skill_evidence_cache',False)
                if config.get('archive_prefetch',False):
                    from .archive_prefetch import ArchivePrefetchClient
                    client=ArchivePrefetchClient(client)
                client=stack.enter_context(client)
            else:
                client=stack.enter_context(ReconnectingClient(lambda:GameClient(port=binding['port'],timeout=3,viewport=profile['resolution'],readonly_configurations=True)))
            journals={n:stack.enter_context(open_text(agent/(f+'.zst'),'xt')) for n,f in
                {'observations':'observations.jsonl','opponent_labels':'opponent-labels.jsonl',
                 'utility_events':'utility-events.jsonl','demonstrations':'demonstrations.jsonl','events':'events.jsonl',
                 'player_transitions':'player-transitions.jsonl','integrity':'capture-integrity.jsonl',
                 'operations':'operations.jsonl'}.items()}
            integrity_events=stack.enter_context((agent/'capture-integrity-events.jsonl').open('x',encoding='utf-8'))
            wires=[stack.enter_context(open_binary(agent/('frames.'+ext+'.zst'),'xb')) for ext in ('hks','hke','hkv','hkm')]
            journals.update(dict(zip(('hks','hke','hkv','hkm'),wires)))
            while time.monotonic()-started<seconds and not (output/'STOP_OBSERVER').exists():
                began=time.monotonic();starts={k:s.tell() for k,s in journals.items()}
                try:
                    frame,raws=client.pull_with_core(config.get('core_effects_version',5),include_vision=True,vision_version=5,bundle=True,include_mechanics=True,mechanics_version=config.get('mechanics_version',9))
                    bundle_ready_ns=time.monotonic_ns()
                except ArchiveIdle:
                    if episodes.current:
                        recorder.finish('spectator_capture_idle',episodes.finish('spectator_capture_idle'),evidence=evidence)
                    tracker.reset();utility.reset();stagnation.break_continuity()
                    if spectator:spectator.reset_transitions()
                    for learner in learners.values():learner.previous.clear()
                    idle={'session_id':0,'sequence':0,'match_clock':None,'entities':[]}
                    integrity=spectator.integrity(idle,active=False) if spectator else stagnation.check(idle,active=False)
                    if active_integrity_alert:
                        resolved={**active_integrity_alert,'active':False,'resolution_reason':'spectator_capture_idle'}
                        integrity_events.write(json.dumps(resolved,ensure_ascii=False)+'\n');integrity_events.flush()
                        save(agent/'capture-integrity-alert.json',resolved);active_integrity_alert=None
                    save(agent/'capture-integrity-status.json',{**integrity,'checked_unix_s':time.time()})
                    save(agent/'episodes.json',episodes.report())
                    save(agent/'live-status.json',{'status':'waiting_for_spectator_match','frames':frames,
                        'game_time_s':None,'input_dispatches':0,'execute':False,'capture_gaps':recorder.gap_count,
                        'capture_integrity':integrity,'control_status':'spectator_read_only',
                        'idle_recording_suspended':True,'checked_unix_s':time.time()})
                    time.sleep(.5);continue
                except EOFError:break
                except (OSError,ValueError) as exc:
                    if recorder.gap(f'{type(exc).__name__}: {exc}'):
                        windows_notice('只读采集连接中断，已标记记录缺口并暂停观察学习：'+str(exc))
                        if episodes.current:episodes.current['capture_gap_count']=episodes.current.get('capture_gap_count',0)+1
                    tracker.reset();utility.reset();stagnation.break_continuity()
                    if controller:controller.close()
                    for l in learners.values():l.previous.clear()
                    if spectator:spectator.reset_transitions()
                    restored={'status':'waiting_for_raw_acquisition_owner'} if config.get('wire_capture_source') else recovery.ensure()
                    save(agent/'live-status.json',{'status':'capture_gap','error':str(exc),'recovery':restored,
                        'frames':frames,'input_dispatches':0,'execute':False,'checked_unix_s':time.time()})
                    time.sleep(.5);continue
                wire_frame=frame
                epoch=(wire_frame.get('source_capture') or {}).get('recording_epoch')
                if epoch is not None and epoch!=getattr(recorder,'recording_epoch',None):
                    recorder.finish('spectator_capture_epoch_changed',episodes.finish('spectator_capture_epoch_changed'))
                    recorder.recording_epoch=epoch;last_scope=None;last_tick=None;closed_scope=None
                    tracker.reset();utility.reset()
                    if spectator:spectator.reset_transitions()
                if spectator:
                    spectator.annotate(wire_frame);frame=analysis_view(wire_frame)
                backend_unverified=any(a.get('kind')=='heroes' and
                    a.get('position_read_status')=='backend_unverified_or_changed' for a in wire_frame.get('entities',()))
                if backend_unverified!=position_backend_alert:
                    alert={'active':backend_unverified,'sequence':wire_frame['sequence'],
                        'session_id':wire_frame['session_id'],'checked_unix_s':time.time(),
                        'reason':'position_backend_unverified_or_changed','raw_capture_preserved':True}
                    save(agent/'position-backend-alert.json',alert)
                    with (agent/'position-backend-events.jsonl').open('a',encoding='utf-8') as notices:
                        notices.write(json.dumps(alert,ensure_ascii=False)+'\n')
                    if backend_unverified:
                        print(json.dumps({'event':'POSITION_BACKEND_UNVERIFIED',**alert}),file=sys.stderr,flush=True)
                        windows_notice('坐标读取后端未知或发生变化，位置已标记不可用，观战学习已阻断；原始证据继续保存。\n'+str(agent/'position-backend-alert.json'))
                    position_backend_alert=backend_unverified
                recorder.recovered();clock=frame.get('match_clock');tick=clock['logic_tick_ms'] if clock else None
                scope=(frame['session_id'],clock['source_identity']) if clock else None
                # Exception-safe evidence follows input; all raw fields/wires remain intact.
                with FrameEvidence(journals['observations'],wires,wire_frame,raws,compression_pool=compression_pool) as frame_evidence:
                    if clock and (scope!=last_scope or last_tick is not None and tick<last_tick):
                        finished=episodes.finish('clock_domain_or_match_changed')
                        recorder.finish('clock_domain_or_match_changed',finished)
                        closed_scope=None;end_window.reset();evidence=[]
                        last_scope=scope;match_serial+=1
                    if clock:last_tick=tick
                    match_id=str(output)+':'+str(match_serial)
                    resume=config.get('resume_observed_match') or {}
                    if match_serial==1 and list(scope or ())==resume.get('scope') and tick is not None:
                        if not hasattr(recorder,'resume_match_accepted'):
                            recorder.resume_match_accepted=0<=tick-resume['last_tick_ms']<=2000
                        if recorder.resume_match_accepted:match_id=resume['match_id']
                    active_match=bool(clock and scope!=closed_scope)
                    integrity=spectator.integrity(frame,active=active_match) if spectator else stagnation.check(frame,active=active_match)
                    if integrity['new_alert']:
                        notify=current_alert_notice(frame,active=active_match)
                        active_integrity_alert={'alert_id':match_id+':'+str(frame['sequence']),'match_id':match_id,
                            'notification_scope':'current_capture' if notify else 'historical_analysis_only',
                            'from_tick_ms':integrity['from_tick_ms'],'to_tick_ms':tick,'active':True,'evidence':integrity}
                        integrity_events.write(json.dumps(active_integrity_alert,ensure_ascii=False)+'\n');integrity_events.flush()
                        save(agent/'capture-integrity-alert.json',active_integrity_alert)
                        print(json.dumps({'event':'ENEMY_CAPTURE_STAGNATION_ERROR',**active_integrity_alert},ensure_ascii=False),file=sys.stderr,flush=True)
                        if notify:
                            windows_notice('采集停滞警报：至少三名敌方英雄的位置或正数技能冷却连续 20 秒不变。已暂停专项学习并保留证据。\n'+str(agent/'capture-integrity-alert.json'))
                        # Online proxies may already have consumed the preceding 20s.
                        learners={r:OpponentLearner(focus_role=r) for r in ROLES}
                        for l in learners.values():l.focus.settings=dict(config.get('opponent_role_identification') or {})
                        utility=UtilityLearner();checkpoint()
                        if spectator:
                            spectator.reset_transitions()
                            for l in spectator.learners.values():l.focus.reset()
                    if active_integrity_alert and integrity['learning_blocked'] and active_integrity_alert['match_id']==match_id:
                        active_integrity_alert['to_tick_ms']=tick
                    if active_integrity_alert and integrity['alert_resolved']:
                        end_tick=max(active_integrity_alert['to_tick_ms'],tick if match_id==active_integrity_alert['match_id'] and tick is not None else 0)
                        resolved={**active_integrity_alert,'to_tick_ms':end_tick,'active':False,'recovered_source_sequence':frame['sequence']}
                        integrity_events.write(json.dumps(resolved,ensure_ascii=False)+'\n');integrity_events.flush()
                        save(agent/'capture-integrity-recovery.json',resolved)
                        save(agent/'capture-integrity-alert.json',resolved)
                        active_integrity_alert=None
                    integrity.update(match_id=match_id,checked_unix_s=time.time())
                    journals['integrity'].write(json.dumps(integrity,ensure_ascii=False,separators=(',',':'))+'\n')
                    save(agent/'capture-integrity-status.json',integrity)
                    if active_match or not clock and episodes.current:episodes.observe(frame)
                    enemy_camp=3-frame['self_camp'] if frame.get('self_camp') in (1,2) else None
                    roster=[a for a in actors(frame) if a['kind']=='heroes' and (spectator or a['camp']==enemy_camp)]
                    observed_ids=sorted(a['presentation_config_id'] for a in roster)
                    roster_ok=frame['spectator_observation']['learning_ready'] if spectator else observed_ids==sorted(teacher_heroes)
                    roster_key=(match_serial,tuple(observed_ids))
                    if not spectator and len(roster)==5 and not roster_ok and roster_key not in roster_alerts:
                        roster_alerts.add(roster_key)
                        save(agent/'enemy-roster-alert.json',{'observed_hero_ids':observed_ids,'expected_hero_ids':list(teacher_heroes),
                            'match_serial':match_serial,'source_sequence':frame['sequence'],'specialized_training_blocked':True})
                        windows_notice('敌方五英雄与固定阵容不一致，已保留完整采集并暂停专项训练。实读英雄 ID：'+str(observed_ids))
                    with auditor.defer_passed_evidence():
                        audit=auditor.check(frame,raws,active=active_match)
                        reading_ok=active_match and not integrity['learning_blocked'] and not clock.get('paused') and (audit is None or audit['status']=='passed') and (not spectator or roster_ok)
                        decision_start_ns=time.monotonic_ns()
                        dispatch=controller.step(frame,reading_ok) if controller else {'status':'spectator_read_only' if spectator else 'human_input_only','executed':False,'label':None}
                        dispatch_end_ns=time.monotonic_ns()
                    roles={};role_bindings={};labels=[];events=[];samples=[];utility_events=[]
                    if reading_ok:
                        if spectator:roles,role_bindings,labels=spectator.roles_and_labels(frame)
                        for i,role in (() if spectator else enumerate(ROLES)):
                            l=learners[role];l.confirmed_bot_camp=3-frame['self_camp']
                            # Track by observed position/equipment/smite, never by name alone.
                            selected=l.focus.observe(frame)
                            chosen=next((a for a in roster if identity(a) in selected),None)
                            declared=None
                            if config.get('teacher_roles_user_confirmed') and role in ('clash','mid','farm'):
                                candidates=[a for a in roster if a['presentation_config_id']==teacher_heroes[i]]
                                if len(candidates)==1:
                                    chosen=candidates[0];declared=identity(chosen)
                            if roster_ok and chosen is not None and chosen['presentation_config_id']==teacher_heroes[i]:
                                roles[identity(chosen)]=i
                                role_bindings[role]={'actor_identity':list(identity(chosen)),
                                    'basis':'user_confirmed_teacher_room_role' if declared else l.focus.basis,
                                    'behavior_role_independently_verified':False}
                                labels.extend(l.observe(frame,declared_identity=declared))
                            else:l.previous.clear()
                        samples,events=tracker.observe(frame,roles)
                        macros={(tuple(l['actor_identity']),l['from_tick_ms']):l['macro_proxy'] for l in labels}
                        for sample in samples:
                            sample['macro_proxy']=macros.get((tuple(sample['actor_identity']),sample['from_tick_ms']))
                            sample['student_hero_id']=sample['hero_id'] if spectator else HEROES[sample['role_id']]
                            sample['cross_hero_teacher']=sample['hero_id']!=sample['student_hero_id']
                            sample['skill_semantics_transfer_authorized']=False
                        utility.learning_identities={identity(a) for a in roster} if spectator else set(roles)
                        utility_events=utility.observe(frame)
                    else:
                        tracker.reset();utility.reset()
                        if spectator:spectator.reset_transitions()
                        for l in learners.values():l.previous.clear()
                pipeline=measured(frame,dispatch.get('label'),dispatch,bundle_ready_ns=bundle_ready_ns,
                    decision_start_ns=decision_start_ns,dispatch_end_ns=dispatch_end_ns,record_ms=frame_evidence.record_ms)
                latencies.observe(pipeline)
                journals['operations'].write(json.dumps({'source_sequence':frame['sequence'],**dispatch,
                    'pipeline_latency':pipeline},ensure_ascii=False,separators=(',',':'))+'\n')
                for name,rows in (('opponent_labels',labels),('demonstrations',samples),('utility_events',utility_events),('events',events),
                                  ('player_transitions',tracker.player_transitions)):
                    for row in rows:
                        row.update(source_sequence=frame['sequence'],match_id=match_id)
                        journals[name].write(json.dumps(row,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
                for event in events:
                    if event['type'] in ('skill_sequence_proxy','same_target_coordination_proxy'):
                        a,b=event['first'],event['second']
                        pattern_counts[f"{event['type']}:{a['actor_identity'][2]}:{a['core_slot']}->{b['actor_identity'][2]}:{b['core_slot']}:order_known={event['order_known']}"]+=1
                for stream in journals.values():stream.flush()
                recorder.commit(frame,frames,{k:[starts[k],s.tell()] for k,s in journals.items()},active=active_match)
                if recorder.current:
                    recorder.current['observer_match_id']=match_id
                    if recorder.current['records']==1:save(Path(recorder.current['folder'])/'manifest.json',recorder.current)
                frames+=1;samples_count+=len(samples)
                if audit and config.get('consistency_audit',{}).get('save_screenshot') and not config.get('wire_capture_source'):
                    try:
                        screenshot,screen_timing=screenshots.capture()
                        folder=Path(audit['evidence_directory']);(folder/f'screen-{frames}.png').write_bytes(screenshot)
                        save(folder/f'screen-{frames}-timing.json',{**screen_timing,'host_perf_ns':time.monotonic_ns(),
                            'snapshot_receive_perf_ns':frame['host_receive_perf_ns'],'atomic_with_snapshot':False})
                    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
                        save(agent/'audit-screen-error.json',{'error':str(exc)})
                end_window.observe(not clock,time.monotonic())
                if detector and episodes.current and end_window.probe_due(time.monotonic()):
                    try:
                        screenshot,screen_timing=screenshots.capture()
                        detected=detector.classify(screenshot)
                        save(agent/'latest-end-screen-timing.json',screen_timing)
                        confirmed=end_window.detected(detected['result'],time.monotonic())
                        if detected['result']:
                            name=f'end-{frames}.png';(agent/name).write_bytes(screenshot);evidence.append({'image':name,**detected})
                        if confirmed:
                            finished=episodes.finish('visual_match_end',detected['result'])
                            recorder.finish('visual_match_end',finished,evidence=evidence);closed_scope=last_scope
                    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
                        save(agent/'end-screen-error.json',{'error':str(exc),'checked_unix_s':time.time()})
                if episodes.current and end_window.expired(time.monotonic()):
                    recorder.finish('telemetry_unavailable',episodes.finish('telemetry_unavailable'),evidence=evidence)
                cadence.observe(frame,int(began*1e9),time.monotonic_ns())
                if frames%3==0:
                    save(agent/'live-status.json',{'status':'position_backend_unverified' if backend_unverified else
                        ('observing_spectator_match' if active_match else 'waiting_for_spectator_match') if spectator else 'observing_match' if active_match else 'waiting_for_manual_match',
                        'frames':frames,'demonstration_samples':samples_count,'game_time_s':tick/1000 if tick is not None else None,
                        'wire_game_time_s':wire_frame.get('match_clock_seconds'),
                        'position_backend_unverified':backend_unverified,
                        'execute':controller is not None,'input_dispatches':controller.dispatches if controller else 0,'capture_gaps':recorder.gap_count,
                        'control_status':dispatch['status'],'input_transport_blocked':controller.blocked if controller else False,
                        'neural_motion_advice':{'enabled':bool(controller and controller.policy.enemy_motion_advice),
                            'evaluated_movement_requests':getattr(controller,'neural_advice_requests',0),
                            'applied_movement_requests':getattr(controller,'neural_advice_applied',0),
                            'latest':dispatch.get('label',{}).get('neural_motion_advice') if dispatch.get('label') else None,
                            'own_hero_neural_policy_controls_device':False,'skill_prediction_controls_device':False},
                        'pipeline_latency':latencies.report(),'latest_pipeline_timing':pipeline,
                        'observation_mode':'spectator' if spectator else 'player_match',
                        'spectator_observation':wire_frame.get('spectator_observation'),
                        'enemy_hero_ids':[] if spectator else observed_ids,'expected_enemy_roster_matched':None if spectator else roster_ok,
                        'teacher_hero_ids':list(teacher_heroes),'student_hero_ids':list(HEROES),
                        'difficulty_requested':None if spectator else 'advanced','difficulty_independently_verified':False,
                        'target_capture_hz':frequency,'capture_cadence':cadence.report(),
                        'capture_performance':{'readonly_configuration_cache':True,'native_json_guard_enabled':_json_guard is not None},
                        'analysis_queue_delay_ms':wire_frame.get('analysis_queue_delay_ms'),
                        'source_capture':wire_frame.get('source_capture'),
                        'capture_integrity':integrity,
                        'self_hero_ids':[a['presentation_config_id'] for a in actors(frame) if a.get('relation_to_self')=='self'],
                        'role_assignments':{r:l.focus.report() for r,l in learners.items()},
                        'role_binding_evidence':role_bindings,
                        'learning_updates':{r:l.updates for r,l in learners.items()},
                        'spectator_learning_updates':{f'{c}:{r}':l.updates for (c,r),l in spectator.learners.items()} if spectator else None,
                        'skill_transition_counts':dict(tracker.counts),
                        'consistency_audit':auditor.status(),'checked_unix_s':time.time()})
                    save(agent/'episodes.json',episodes.report())
                    save(agent/'skill-sequence-summary.json',{'patterns':dict(pattern_counts),
                        'causal_coordination_verified':False,'actual_enemy_inputs_observed':False})
                if time.monotonic()-last_save>=60:checkpoint();last_save=time.monotonic()
                if controller and not clock:
                    try:controller.touch.prepare_idle()
                    except (OSError,RuntimeError,subprocess.SubprocessError) as exc:
                        save(agent/'input-prepare-status.json',{'status':'waiting_for_idle_transport','error':str(exc),
                            'touch_sent':False,'checked_unix_s':time.time()})
                # Acquisition already owns cadence. An archive consumer must
                # drain backlog, rather than artificially wait after each row.
                if not config.get('wire_capture_source'):
                    time.sleep(max(0,1/frequency-(time.monotonic()-began)))
    except BaseException as exc:
        error=f'{type(exc).__name__}: {exc}';raise
    finally:
        if controller:controller.close()
        auditor.finish();checkpoint();recorder.finish('observer_stopped',episodes.finish('observer_stopped'),evidence=evidence)
        save(agent/'episodes.json',episodes.report())
        save(output/'summary.json',{'frames':frames,'samples':samples_count,'error':error,'execute':controller is not None,
            'input_dispatches':controller.dispatches if controller else 0,'capture_gaps':recorder.gap_count,'all_game_fields_complete':False})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seconds',type=float,default=28800)
    args=parser.parse_args()
    if not math.isfinite(args.seconds) or not 0<args.seconds<=86400:parser.error('Duration must be <=24h')
    run(json.loads(args.config.read_text(encoding='utf-8')),args.output,args.seconds)


if __name__=='__main__':main()
