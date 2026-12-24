"""Bounded localhost GPU IPC load check. Sends no game input."""
import sys,json,time,statistics
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))
from test_live_motion_trial import history
from hok_ai.live_motion_advice import SCHEMA,exchange
from hok_ai.live_motion_inputs import payload_digest
from hok_ai.bot_observation import identity
from hok_ai.atomic_json import save

cfg=json.loads((ROOT/'runs/five-neural-preparation-20261024/motion-trial-config.json').read_text('utf-8'))
settings=cfg['neural_motion_trial'];advice,frame=history();payload=advice.inputs.query(frame['entities'][1]);digest=payload_digest(payload)
def request(item):
    n,slot=item
    value=dict(schema=SCHEMA,run_id=settings['run_id'],slot=slot,checkpoint_sha256=settings['checkpoint_sha256'],
        scope=[1,99],source_sequence=n,actor_identity=list(identity(frame['entities'][1])),from_tick_ms=2344,target_tick_ms=2476,
        deadline_perf_ns=time.perf_counter_ns()+40_000_000,payload=payload,payload_sha256=digest)
    began=time.perf_counter()
    try:reply=exchange(settings['port'],value);return dict(reply,slot=slot,sequence=n,elapsed_ms=(time.perf_counter()-began)*1000)
    except Exception as error:return dict(slot=slot,sequence=n,elapsed_ms=(time.perf_counter()-began)*1000,status='client_rejected',error=str(error))
slots=[b['slot_id'] for b in cfg['agents'] if b.get('enabled')];results=[]
with ThreadPoolExecutor(5) as pool:
    for i in range(10):
        results.extend(pool.map(request,[(i*5+j,slot) for j,slot in enumerate(slots)]));time.sleep(.1)
elapsed=sorted(r['elapsed_ms'] for r in results);inferences=[r['inference_ms'] for r in results if r.get('inference_ms') is not None]
report=dict(schema='live-motion-ipc-timing-verification-v1',synthetic_input_timing_only=True,device_input_dispatches=0,
    checkpoint_sha256=settings['checkpoint_sha256'],concurrent_clients=5,requests=len(results),
    predicted=sum(r['status']=='predicted' for r in results),roundtrip_p50_ms=statistics.median(elapsed),
    roundtrip_p95_ms=elapsed[int(.95*(len(elapsed)-1))],roundtrip_max_ms=max(elapsed),
    gpu_prediction_p50_ms=statistics.median(inferences) if inferences else None,
    full_game_chain_latency_verified=False,results=results)
save(ROOT/'runs/five-neural-preparation-20261024/live-gpu-load-check.json',report)
print(json.dumps({k:v for k,v in report.items() if k!='results'},ensure_ascii=False))
