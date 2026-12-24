"""Compare control labels on complete archived frames with and without the guard."""
import copy,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.bot_policy import BotPolicy
from hok_ai.bot_learning import OpponentLearner
from hok_ai.bot_team import TeamCoordinator
from hok_ai.bot_storage import open_binary
from hok_ai.learning_metrics import decode_frame
from hok_ai.observation_views import NativeFrame


def main():
    out=ROOT/'runs/position-health-20261026';config=json.loads((ROOT/'configs/bot_five_role_latency_ready_20261021.json').read_text('utf-8'))
    source=ROOT/'runs/web-five_bot-20261024-185936/capture';samples=[json.loads(s) for s in (out/'samples.jsonl').read_text('utf-8').splitlines()]
    checks=0;differences=[];timings=[]
    for slot in ('clash','jungle','mid','farm','roam'):
        binding=next(b for b in config['agents'] if b['slot_id']==slot);profile=config['touch_profiles'][binding['touch_profile']]
        rows=[json.loads(s) for s in (source/slot/'matches/000001/index.jsonl').read_text('utf-8').splitlines()]
        with open_binary(source/slot/'observations.jsonl.zst') as stream:
            for sample in samples:
                if sample['slot']!=slot or sample['health']['status']!='complete_not_accuracy_verified':continue
                row=rows[sample['index_row']];a,b=row['offsets']['observations'];stream.seek(a);decoded=decode_frame(stream.read(b-a));decoded['host_receive_perf_ns']=time.monotonic_ns()
                labels=[]
                for enabled in (False,True):
                    policy=BotPolicy(binding,profile,OpponentLearner(),team_coordinator=TeamCoordinator(config['roster'],config['team_coordination']),position_settings={'enabled':enabled})
                    before=NativeFrame(decoded);before['match_clock']=dict(decoded['match_clock'],logic_tick_ms=decoded['match_clock']['logic_tick_ms']-33)
                    policy.decide(before);began=time.perf_counter_ns();label=policy.decide(NativeFrame(decoded));timings.append((time.perf_counter_ns()-began)/1e6)
                    label.pop('position_health',None);labels.append(label)
                checks+=1
                if labels[0]!=labels[1]:differences.append({'slot':slot,'source_sequence':decoded['sequence']})
    result=dict(schema='coordinate-guard-valid-frame-label-equivalence-v1',checked_complete_frames=checks,
        differing_labels=differences,passed=checks>0 and not differences,raw_archives_changed=False,device_inputs=0,
        scope='fresh policy, empty online learner, no navigation; one preceding synthetic tick for warmup; exact labels excluding added health metadata',
        absolute_position_accuracy_verified=False)
    save(out/'valid-label-equivalence.json',result);print(json.dumps(result,ensure_ascii=False))
    if not result['passed']:raise SystemExit(1)

if __name__=='__main__':main()
