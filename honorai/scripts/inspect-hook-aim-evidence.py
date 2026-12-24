"""Extract recorded hook attempts and subsequent target motion, without live input."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.bot_storage import open_binary,open_text
from hok_ai.bot_observation import identity
from hok_ai.bot_recording import save
from hok_ai.game_stream import project_position
from hok_ai.training_resources import lower_training_priority


def find(frame,key):
    return next((e for e in frame['entities'] if list(identity(e))==key),None)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();lower_training_priority()
    directory=a.source/'roam';config=json.loads((a.source/'config.json').read_text(encoding='utf-8'))
    binding=next(b for b in config['agents'] if b['slot_id']=='roam')
    profile=config['touch_profiles'][binding['touch_profile']];width,height=profile['resolution']
    rows=[]
    for path in sorted((directory/'matches').glob('*/index.jsonl')):
        rows.extend(json.loads(s) for s in path.read_text(encoding='utf-8').splitlines())
    by_sequence={r['source_sequence']:i for i,r in enumerate(rows)};attempts=[]
    with open_text(directory/'operations.jsonl') as stream:
        for line in stream:
            r=json.loads(line)
            if r['label']['action']=='SKILL_2' and r['dispatch'].get('executed') and r['label']['source_sequence'] in by_sequence:
                attempts.append(r)
    result=[]
    with open_binary(directory/'observations.jsonl') as stream:
        def read(row):
            start,end=row['offsets']['observations'];stream.seek(start);return json.loads(stream.read(end-start))
        for op in attempts:
            label=op['label'];index=by_sequence[label['source_sequence']];first=read(rows[index])
            caster=find(first,label['actor_identity']);target=find(first,label['target_identity'])
            if not caster or not target:continue
            points=[];start_tick=first['match_clock']['logic_tick_ms'];release=op['dispatch'].get('host_end_ns')
            start,end=label['start'],label['end'];drag=[(end[0]-start[0])*(width-1),(end[1]-start[1])*(height-1)]
            drag_length=math.hypot(*drag);cd_start=None
            for row in rows[index:min(len(rows),index+14)]:
                f=read(row);clock=f.get('match_clock')
                if not clock or f['session_id']!=first['session_id'] or clock['source_identity']!=first['match_clock']['source_identity']:break
                elapsed=clock['logic_tick_ms']-start_tick
                if elapsed>4000 or elapsed<0:break
                own=find(f,label['actor_identity']);enemy=find(f,label['target_identity'])
                if not own or not enemy:break
                skill=next((s for s in own.get('client_skills') or [] if s and s['core_slot']==2),{})
                if elapsed>0 and (skill.get('cooldown_ms') or 0)>0 and cd_start is None:cd_start=elapsed
                before=project_position(own['position_raw'],first['camera_matrix_raw'],width,height)
                after=project_position(enemy['position_raw'],first['camera_matrix_raw'],width,height)
                angle=None
                if before and after and drag_length>0:
                    vector=[after['x']-before['x'],after['y']-before['y']];length=math.hypot(*vector)
                    if length>=1:angle=math.degrees(math.acos(max(-1,min(1,sum(x*y for x,y in zip(drag,vector))/(drag_length*length)))))
                points.append({'sequence':f['sequence'],'elapsed_game_ms':elapsed,
                    'host_receive_after_dispatch_end_ms':(f['host_receive_perf_ns']-release)/1e6 if release else None,
                    'self_position_raw':own['position_raw'],'target_position_raw':enemy['position_raw'],
                    'target_hp':enemy.get('hp'),'target_hard_control':(enemy.get('core_control_buffs') or {}).get('has_hard_control_buff'),
                    'self_slot_2_cooldown_ms':skill.get('cooldown_ms'),
                    'fixed_drag_vs_later_target_angle_deg':angle,
                    'authoritative_offsets':row['offsets']})
            after_release=next((v for v in points if v['host_receive_after_dispatch_end_ms'] is not None and v['host_receive_after_dispatch_end_ms']>=0),None)
            result.append({'label':label,'dispatch':op['dispatch'],'initial_target_kind':target['kind'],
                'first_observed_slot_2_cooldown_positive_ms':cd_start,
                'first_sample_after_dispatch_end':after_release,'trajectory':points,
                'input_causality_verified':False,'actual_projectile_direction_verified':False,'hit_verified':False})
    report={'schema':'native-hook-motion-evidence-v1','source':str(a.source.resolve()),'read_only':True,
        'snapshot_index_records':len(rows),'attempts':result,'server_acceptance_verified':False,
        'sample_after_dispatch_is_not_exact_release_time':True}
    save(a.output,report)
    print(json.dumps([{'sequence':c['label']['source_sequence'],
        'distance_raw':c['label'].get('target_distance_raw'),
        'initial_projection_cosine':(c['label'].get('aim_check') or {}).get('direction_cosine'),
        'first_sample_after_dispatch_angle_deg':(c['first_sample_after_dispatch_end'] or {}).get('fixed_drag_vs_later_target_angle_deg'),
        'cooldown_positive_after_ms':c['first_observed_slot_2_cooldown_positive_ms']} for c in result],ensure_ascii=False))


if __name__=='__main__':main()
