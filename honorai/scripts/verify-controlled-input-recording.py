"""Replay all four raw channels around a control-triggered touchscreen input.

This verifies the recorded control/input/no-cooldown observation. It does not
invent an explicit game input rejection event or server acknowledgement.
"""
import argparse
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai import game_stream,core_stream


def frames(path,module):
    with path.open('rb') as source:
        while h:=source.read(96):
            if len(h)!=96:raise ValueError('Truncated header')
            body=source.read(module.frame_size(h)-96)
            yield module.decode_frame(h+body)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    summary=json.loads((a.source/'summary.json').read_text(encoding='utf8'));identity=summary['identity']
    samples=[json.loads(l) for l in (a.source/'samples.jsonl').read_text(encoding='utf8').splitlines() if l.strip()]
    taps=[e for e in summary['events'] if e['type']=='tap' and e.get('triggered_by_control')]
    if len(taps)!=1:raise ValueError('Expected one control-triggered input')
    tap=taps[0];native=tap['native_before'];slot=tap['client_slot_before']
    if not(native['success'] and native['value'] is False and slot['is_cd_ready'] is True and
           slot['cooldown_ms']==0 and slot['level']>0 and not slot['is_unloaded'] and
           tap['core_control_buffs_before']['has_hard_control_buff'] is True and tap['returncode']==0):
        raise ValueError('Input preconditions do not establish the recorded control case')
    def same(e):
        return (e.get('game_object_id')==identity['game_object_id'] and
            e.get('managed_core_sequence')==identity['core_sequence'] and e.get('camp')==identity['camp'] and
            e.get('presentation_config_id')==identity['config_id'])
    streams=[frames(a.source/('frames.'+s),game_stream if s=='hks' else core_stream)
             for s in ('hks','hke','hkv','hkm')]
    comparisons=hard_frames=ready_control_frames=0;cases=[];known_after=[]
    for index,items in enumerate(zip_longest(*streams,fillvalue=None)):
        if any(f is None for f in items) or index>=len(samples):raise ValueError('Raw channel lengths differ')
        game,effects,vision,mechanics=items;sample=samples[index]
        if game['sequence']!=sample['sequence'] or len({f['session_id'] for f in items})!=1:
            raise ValueError('Raw/sample sequence or session mismatch')
        if not all(items[i]['sequence']<items[i+1]['sequence'] for i in range(3)):
            raise ValueError('Raw channels out of order')
        entity=next((e for e in game['entities'] if same(e)),None)
        actor=next((e for e in effects['actors'] if e['game_object_id']==identity['game_object_id'] and
            e['core_sequence']==identity['core_sequence'] and e['camp']==identity['camp'] and
            e['config_id']==identity['config_id']),None)
        observed=sample['client_slot']
        actual=next((s for s in (entity or {}).get('client_skills') or [] if s and s['core_slot']==summary['core_slot']),None)
        if (observed is None)!=(actual is None):raise ValueError('Client slot join differs from raw HKS')
        if observed:
            for key in ('config_id','level','cooldown_ms','is_cd_ready','is_unloaded'):
                if observed[key]!=actual[key]:raise ValueError('Client slot value differs from raw HKS: '+key)
            comparisons+=1
        expected_hard=actor['has_hard_control_buff'] if actor and entity else None
        recorded_hard=(sample.get('core_control_buffs') or {}).get('has_hard_control_buff')
        if recorded_hard!=expected_hard:raise ValueError('Control category differs from raw HKE')
        query=sample['native']
        if query.get('success'):
            if (not query['vm']['completed'] or query['vm']['value'] not in (0,1) or
                query['value']!=bool(query['vm']['value'])):raise ValueError('Invalid native boolean observation')
        hard_frames+=expected_hard is True
        ready_case=bool(expected_hard is True and actual and actual['is_cd_ready'] is True and
                        query.get('success') and query.get('value') is False)
        ready_control_frames+=ready_case
        delta=(query['observed_host_end_ns']-tap['host_start_ns'])/1e6
        if actual and 0<delta<=2000:known_after.append(dict(relative_ms=delta,cd_ready=actual['is_cd_ready'],cooldown_ms=actual['cooldown_ms']))
        if ready_case:
            state=next((r['mechanics'] for r in mechanics['actors'] if r['game_object_id']==identity['game_object_id'] and
                r['core_sequence']==identity['core_sequence'] and r['mechanics']),None)
            cases.append(dict(index=index,sequence=game['sequence'],relative_to_input_ms=delta,
                active_control_effect_ids=[e['config_id'] for e in actor['effects'] or [] if
                    e['source_list']=='holder_list_48' and e['control_effect_type']=='hard'],
                active_control_effect_timers=[dict(config_id=e['config_id'],instance_id=e['instance_id'],
                    configured_duration_ms=(e.get('native_configuration') or {}).get('configured_duration_ms'),
                    actual_action_duration_ms=e['actual_action_duration_ms'],remaining_ms=e['remaining_ms'],
                    timer_read_tick_ms=e['timer_read_tick_ms']) for e in actor['effects'] or [] if
                    e['source_list']=='holder_list_48' and e['control_effect_type']=='hard'],
                skill_counter_observation=state['skill_restrictions']['slots'][summary['core_slot']] if state else None))
    if index+1!=len(samples) or len(samples)!=summary['samples']:raise ValueError('Sample count differs')
    if not ready_control_frames or not known_after:raise ValueError('No replayable control/input window')
    no_cd=all(r['cd_ready'] and r['cooldown_ms']==0 for r in known_after)
    out=dict(frames=len(samples),client_slot_comparisons=comparisons,hard_control_frames=hard_frames,
        native_false_with_control_and_cd_ready_frames=ready_control_frames,triggered_inputs=1,
        input_post_two_seconds_known_slot_observations=known_after,
        no_cooldown_activation_observed_in_known_post_input_samples=no_cd,
        control_case_observation_verified=True,explicit_game_input_rejection_event_verified=False,
        server_input_acknowledgement_verified=False,all_blocking_causes_verified=False,
        atomic_snapshot=False,target_writes=False,cases=cases,
        source_files={name:hashlib.sha256((a.source/name).read_bytes()).hexdigest() for name in
            ('summary.json','samples.jsonl','frames.hks','frames.hke','frames.hkv','frames.hkm','after-tap-0.png')},
        runtime_source_sha256={s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in
            ('hok_ai/game_stream.py','hok_ai/core_stream.py','hok_ai/mechanics_stream.py')})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in out.items() if k not in ('cases','input_post_two_seconds_known_slot_observations')}))


if __name__=='__main__':main()
