"""Inspect committed five-instance action evidence without touching devices."""
import json,math,statistics,sys,time
from collections import Counter,deque
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.bot_storage import open_binary

def load(p):return json.loads(p.read_text('utf-8'))
def distribution(values):
    values=sorted(values)
    return dict(samples=len(values),p50_ms=statistics.median(values) if values else None,
        p95_ms=values[math.ceil(.95*len(values))-1] if values else None,max_ms=max(values) if values else None,
        over_150ms=sum(x>=150 for x in values))

runtime=load(ROOT/'.runtime/current-bot-training.json');source=Path(runtime['control']['source']);trial=runtime['neural_motion_trial']
config=load(source/'config.json');slots={};examples=[];violations=[]
for binding in (b for b in config['agents'] if b.get('enabled')):
    slot=binding['slot_id'];directory=source/slot;live=load(directory/'live-status.json');indices=[]
    manifests=sorted((directory/'matches').glob('*/manifest.json'))
    if manifests:
        path=manifests[-1].parent/'index.jsonl'
        if path.exists():
            with path.open('rb') as stream:indices=[json.loads(x) for x in deque((x for x in stream if x.endswith(b'\n')),maxlen=900)]
    applied=0;executed=0;reasons=Counter();latencies=[];neural_latencies=[];neural=[];net=live.get('neural_motion_trial',{})
    if indices:
        with open_binary(directory/'operations.jsonl.zst') as stream:
            for index in indices:
                begin,end=index['offsets']['operations'];stream.seek(begin);record=json.loads(stream.read(end-begin))
                label=record['label'];advice=label.get('neural_motion_advice') or {};dispatch=record['dispatch'];latency=record.get('pipeline_latency',{}).get('request_to_input_start_upper_bound_ms')
                if label['source_sequence']!=index['source_sequence']:raise ValueError('Committed operation sequence differs')
                if dispatch.get('executed'):
                    executed+=1
                    if latency is not None:latencies.append(latency)
                if advice:
                    reasons[advice.get('status','unknown')]+=1
                if not advice.get('corrected_movement_dispatched'):continue
                applied+=1
                if not (dispatch.get('executed') and label['operation']=='JOYSTICK' and advice.get('applied') and
                    advice.get('checkpoint_sha256')==trial['checkpoint_sha256'] and
                    advice.get('source_sequence')==label['source_sequence'] and
                    label['actor_identity'][2]==binding['hero_id'] and advice['target_identity'][3]!=label['actor_identity'][3]):
                    violations.append(dict(slot=slot,sequence=label['source_sequence'],error='Neural correction dispatch binding differs'))
                if latency is not None:neural_latencies.append(latency)
                neural.append(dict(slot=slot,source_sequence=label['source_sequence'],actor_identity=label['actor_identity'],
                    target_identity=advice['target_identity'],confidence=advice['confidence'],
                    original_world_vector=advice['original_world_vector'],corrected_world_vector=advice['corrected_world_vector'],
                    final_world_direction=advice.get('final_world_direction'),final_correction_degrees=advice.get('final_correction_degrees'),
                    request_to_reply_ms=advice['request_to_reply_ms'],capture_to_input_start_ms=latency,
                    dispatch_status=dispatch['status'],checkpoint_sha256=advice['checkpoint_sha256'],game_acceptance_verified=False))
    examples.extend(neural[:2]+neural[-2:] if len(neural)>4 else neural)
    slots[slot]=dict(status=live['status'],game_time_s=live.get('game_time_s'),hero_binding=live.get('hero_binding'),
        lifetime_trial_counters={k:net.get(k) for k in ('requests','proposed_corrections','corrected_movement_dispatches')},
        inspected_committed_records=len(indices),inspected_executed_inputs=executed,inspected_neural_dispatches=applied,
        advice_status_counts=dict(reasons),capture_to_input_start=distribution(latencies),
        neural_capture_to_input_start=distribution(neural_latencies),unknown_input_start_samples=executed-len(latencies))
report=dict(schema='five-neural-actual-dispatch-acceptance-v1',source=str(source),checkpoint_sha256=trial['checkpoint_sha256'],
    checked_unix_s=time.time(),slots=slots,actual_neural_dispatches_inspected=sum(s['inspected_neural_dispatches'] for s in slots.values()),
    violations=violations,examples=examples,game_acceptance_verified=False,offline_promotion_gate_passed=False,
    measurement_endpoint='host receipt of guest pre-input-command notification; actual motion-event start unverified')
save(ROOT/'runs/five-neural-preparation-20261024/live-actual-dispatch-verification.json',report)
print(json.dumps({**{k:v for k,v in report.items() if k not in ('slots','examples')},'slots':slots},ensure_ascii=False))
