"""Reproducible five-client inference/input preparation benchmark; no ADB."""
import argparse,json,statistics,sys,time,tracemalloc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from hok_ai.atomic_json import save
from hok_ai.bot_observation import identity
from hok_ai.live_motion_inputs import LiveMotionInputs,payload_digest
from hok_ai.live_motion_advice import SCHEMA,exchange
from test_bot_match import frame,entity

def fixture(i):
    f=frame(100+i*132);f['entities']=[]
    for camp in (1,2):
        for j,hero in enumerate((166,107,106,133,175)):
            a=entity((camp-1)*5+j+1,camp,(-5000 if camp==1 else 7000)+j*1100,100*i+j*900,hero)
            if camp==1 and j:a['relation_to_self']='friendly'
            f['entities'].append(a)
    return f

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--pid',type=int,required=True);p.add_argument('--packed',action='store_true');p.add_argument('--wave-ms',type=float,default=20);a=p.parse_args()
    cfg=json.loads(a.config.read_text('utf-8'));settings=cfg['neural_motion_trial'];binding=dict(slot_id='clash',role_id=0,hero_id=166)
    h=LiveMotionInputs(binding)
    for i in range(18):
        f=fixture(i);target=f['entities'][5];h.update(f,dict(status='identified_proxy',actor_identity=list(identity(target))))
    payload=h.query(target)
    if a.packed:
        from hok_ai.motion_protocol import PackedInput
        payload=PackedInput.pack(payload)
    digest=payload_digest(payload);slots=[b['slot_id'] for b in cfg['agents'] if b.get('enabled')]
    def call(item):
        n,slot=item;began=time.perf_counter_ns()
        request=dict(schema=SCHEMA,run_id=settings['run_id'],slot=slot,checkpoint_sha256=settings['checkpoint_sha256'],scope=[1,99],
            source_sequence=n,actor_identity=list(identity(target)),from_tick_ms=2344,target_tick_ms=2476,
            deadline_perf_ns=began+40_000_000,payload=payload,payload_sha256=digest)
        try:return dict(exchange(settings['port'],request),elapsed_ms=(time.perf_counter_ns()-began)/1e6)
        except Exception as e:return dict(status='client_rejected',reason=str(e),elapsed_ms=(time.perf_counter_ns()-began)/1e6)
    results=[]
    with ThreadPoolExecutor(5) as pool:
        for wave in range(40):
            results.extend(pool.map(call,[(wave*5+j,slot) for j,slot in enumerate(slots)]));time.sleep(a.wave_ms/1000)
    # Memory of five independent ten-player histories, excluding source archive.
    histories=[LiveMotionInputs(binding) for _ in range(5)];tracemalloc.start();updates=[];queries=[]
    for i in range(95):
        for history in histories:
            f=fixture(i);target=f['entities'][5];focus=dict(status='identified_proxy',actor_identity=list(identity(target)))
            began=time.perf_counter_ns();history.update(f,focus);updates.append((time.perf_counter_ns()-began)/1e6)
            if i>16:
                began=time.perf_counter_ns();history.query(target);queries.append((time.perf_counter_ns()-began)/1e6)
    used,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    def stats(values):
        values=sorted(values);return dict(p50_ms=statistics.median(values),p95_ms=values[int(.95*(len(values)-1))],max_ms=max(values))
    proc=psutil.Process(a.pid);processes=[proc,*proc.children(recursive=True)]
    memories=[dict(pid=p.pid,rss=p.memory_info().rss,private_bytes=getattr(p.memory_info(),'private',None),peak_rss=getattr(p.memory_info(),'peak_wset',None)) for p in processes]
    report=dict(schema='motion-link-performance-comparison-v1',synthetic_ten_player_inputs=True,game_input_dispatches=0,
        requests=len(results),wave_interval_ms=a.wave_ms,predicted=sum(r['status']=='predicted' for r in results),roundtrip=stats([r['elapsed_ms'] for r in results]),
        five_history_retained_bytes=used,five_history_peak_bytes=peak,update_with_tracemalloc=stats(updates),query_with_tracemalloc=stats(queries),
        service_processes=memories,service_rss_bytes=sum(p['rss'] for p in memories),
        payload_encoding='packed_f32le' if a.packed else 'legacy_json',results=results)
    save(a.output,report);print(json.dumps({k:v for k,v in report.items() if k!='results'},ensure_ascii=False))

if __name__=='__main__':main()
