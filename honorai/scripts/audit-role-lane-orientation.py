"""Read-only lane-anchor evidence from committed five-account match archives."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.bot_storage import open_binary
from hok_ai.learning_metrics import decode_frame
from hok_ai.bot_observation import actors
from hok_ai.atomic_json import save

def main():
    source=ROOT/'runs/web-five_bot-20261024-185936/capture';proof=[];sides=set();sampled=0
    for slot in ('clash','jungle','mid','farm','roam'):
        index=source/slot/'matches/000001/index.jsonl';rows=[json.loads(v) for v in index.read_text(encoding='utf-8').splitlines()]
        with open_binary(source/slot/'observations.jsonl.zst') as stream:
            for i in range(0,min(len(rows),340),20):
                start,end=rows[i]['offsets']['observations'];stream.seek(start);raw=stream.read(end-start)
                if len(raw)!=end-start:raise ValueError('Incomplete original frame')
                frame=decode_frame(raw);sampled+=1
                for actor in actors(frame):
                    if (actor.get('config_id')!=164101 and actor.get('presentation_config_id')!=164101) or actor.get('camp')!=0:continue
                    delta=actor['position_raw'][0]-actor['position_raw'][2]
                    if abs(delta)<=10000:continue
                    side=1 if delta>0 else -1;sides.add(side)
                    proof.append(dict(slot=slot,source_sequence=frame['sequence'],tick_ms=frame['match_clock']['logic_tick_ms'],
                        position=actor['position_raw'],side=side,frame_sha256=hashlib.sha256(raw).hexdigest()))
    report=dict(schema='role-lane-orientation-evidence-v1',source=str(source),map_key='kings-canyon-5v5-12.1.1.1',
        sampled_frames=sampled,anchor_observations=len(proof),sides=sorted(sides),farm_side_hint=next(iter(sides)) if len(sides)==1 else None,
        evidence=proof,orientation_inherits_existing_anchor_semantics=True,independent_visual_lane_labels_verified=False,
        raw_data_changed=False,device_inputs=0,passed=bool(proof) and len(sides)==1)
    save(ROOT/'runs/role-duty-repair-20261024/lane-orientation.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='evidence'}))
    if not report['passed']:raise SystemExit(1)

if __name__=='__main__':main()
