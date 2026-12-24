"""Counterfactual role-planner replay on fixed archived observations, no input IO."""
from collections import Counter
import copy,hashlib,importlib.util,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.bot_storage import open_binary
from hok_ai.learning_metrics import decode_frame
from hok_ai.bot_observation import actors,identity
from hok_ai.role_duties import lane_of
from hok_ai.bot_team import TeamCoordinator
from hok_ai.bot_policy import BotPolicy
from hok_ai.bot_learning import OpponentLearner
from hok_ai.observation_views import NativeFrame
OUT=ROOT/'runs/role-duty-repair-20261024'

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def main():
    config=json.loads((ROOT/'configs/bot_five_role_latency_ready_20261021.json').read_text(encoding='utf-8'))
    old_policy=load('hok_ai.old_role_policy',OUT/'baseline-source/bot_policy.py').BotPolicy
    old_team=load('hok_ai.old_role_team',OUT/'baseline-source/bot_team.py').TeamCoordinator
    source=ROOT/'runs/web-five_bot-20261024-185936/capture';reports=[]
    with (OUT/'paired-decisions-final.jsonl').open('x',encoding='utf-8') as evidence:
        for slot in ('clash','jungle','mid','farm','roam'):
            binding=next(b for b in config['agents'] if b['slot_id']==slot);profile=config['touch_profiles'][binding['touch_profile']]
            # Same empty online learner and no navigation in both paths, isolating
            # role-selection behavior; not a reproduction of executed historical AI.
            policies={'baseline':old_policy(binding,profile,OpponentLearner(),team_coordinator=old_team(config['roster'],config['team_coordination'])),
                'repaired':BotPolicy(binding,profile,OpponentLearner(),team_coordinator=TeamCoordinator(config['roster'],config['team_coordination']))}
            index=source/slot/'matches/000001/index.jsonl';rows=[json.loads(line) for line in index.read_text(encoding='utf-8').splitlines()][:260]
            counts={name:Counter() for name in policies};tasks=Counter();times={name:[] for name in policies};hashed=hashlib.sha256();duties_seen=0
            with open_binary(source/slot/'observations.jsonl.zst') as stream:
                for row in rows:
                    start,end=row['offsets']['observations'];stream.seek(start);raw=stream.read(end-start)
                    if len(raw)!=end-start:raise ValueError('Incomplete original frame')
                    hashed.update(raw);decoded=decode_frame(raw)
                    results={}
                    for name,policy in policies.items():
                        frame=NativeFrame(decoded);frame['host_receive_perf_ns']=time.monotonic_ns()
                        began=time.perf_counter_ns();label=policy.decide(frame);times[name].append((time.perf_counter_ns()-began)/1e6)
                        counts[name]['frames']+=1;counts[name]['action:'+label['action']]+=1;counts[name]['source:'+str(label.get('decision_source'))]+=1
                        target=next((a for a in actors(frame) if list(identity(a))==label.get('target_identity')),None)
                        if target is not None:
                            counts[name]['targets']+=1
                            if binding['role_id'] in (0,2,3) and target.get('actor_type_raw')==1:
                                if target['camp']==0:counts[name]['lane_role_neutral_target']+=1
                                elif target['camp']==3-frame['self_camp']:
                                    observed=lane_of(target,1)
                                    if observed is not None and observed!=slot:counts[name]['other_lane_minion_target']+=1
                        if name=='repaired':
                            tasks[label.get('role_task','before_role_target_selection')]+=1;duties_seen+=int(bool(label.get('role_duty')))
                        results[name]={k:label.get(k) for k in ('action','operation','macro','reason','decision_source','target_identity','role_task','target_position_raw','team_intent','world_direction')}
                    evidence.write(json.dumps(dict(slot=slot,source_sequence=decoded['sequence'],game_time_s=decoded.get('match_clock_seconds'),labels=results),ensure_ascii=False,allow_nan=False)+'\n')
            def stats(values):
                ordered=sorted(values);return dict(p50_ms=ordered[len(ordered)//2],p95_ms=ordered[int(.95*(len(ordered)-1))],max_ms=max(ordered))
            reports.append(dict(slot=slot,frames=len(rows),source_sha256=hashed.hexdigest(),counts={k:dict(v) for k,v in counts.items()},
                repaired_tasks=dict(tasks),duty_labeled_frames=duties_seen,timing={k:stats(v) for k,v in times.items()}))
    passed=all(r['counts']['repaired'].get('lane_role_neutral_target',0)==0 and r['counts']['repaired'].get('other_lane_minion_target',0)==0 for r in reports)
    result=dict(schema='role-duty-counterfactual-replay-v1',source=str(source),reports=reports,frames=sum(r['frames'] for r in reports),
        empty_online_learner_both_paths=True,navigation_not_included=True,coordinates_are_archived_not_independently_verified=True,
        passed=passed,real_match_performance_verified=False,raw_archives_changed=False,device_inputs=0)
    save(OUT/'replay-review.json',result);print(json.dumps(result,ensure_ascii=False))
    if not passed:raise SystemExit(1)

if __name__=='__main__':main()
