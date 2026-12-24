"""Interleave old/new five-client requests against identical frozen weights."""
import importlib.util,json,socket,statistics,sys,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from hok_ai.atomic_json import save
from hok_ai.service_process import launch
from hok_ai.live_motion_advice import SCHEMA,exchange
from hok_ai.live_motion_inputs import LiveMotionInputs,payload_digest
from hok_ai.motion_protocol import PackedInput,encode_request

def main():
    out=ROOT/'runs/motion-link-optimization-20261024';cfg=json.loads((out/'config.json').read_text('utf-8'));settings=cfg['neural_motion_trial']
    old=json.loads(json.dumps(cfg));old['neural_motion_trial']['port']=18892;save(out/'paired-baseline-config.json',old)
    with socket.socket() as check:check.bind(('127.0.0.1',18892))
    legacy_output=out/'paired-baseline-service';legacy_output.mkdir(exist_ok=True)
    for name in ('STOP_NEURAL_INFERENCE','status.json'):(legacy_output/name).unlink(missing_ok=True)
    code="import importlib.util;from pathlib import Path;p=Path('runs/motion-link-optimization-20261024/baseline-source/live_motion_server.py');s=importlib.util.spec_from_file_location('hok_ai._baseline_perf',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.__file__=str(Path('hok_ai/live_motion_server.py').resolve());m.main()"
    child=launch([str(ROOT/'.venv-gpu/Scripts/python.exe'),'-c',code,'--config',str(out/'paired-baseline-config.json'),
        '--output',str(out/'paired-baseline-service')],out,'paired-baseline-service',cwd=ROOT)
    try:
        until=time.monotonic()+35
        while not (out/'paired-baseline-service/status.json').exists():
            if child.poll() is not None:raise RuntimeError('Baseline did not initialize')
            if time.monotonic()>until:raise TimeoutError('Baseline did not warm up')
            time.sleep(.1)
        spec=importlib.util.spec_from_file_location('motion_benchmark_fixture',ROOT/'scripts/benchmark-motion-link.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        h=LiveMotionInputs(dict(slot_id='clash',role_id=0,hero_id=166))
        from hok_ai.bot_observation import identity
        for i in range(18):
            f=module.fixture(i);target=f['entities'][5];h.update(f,dict(status='identified_proxy',actor_identity=list(identity(target))))
        payload=h.query(target);packed=PackedInput.pack(payload);cases={'baseline':(18892,payload),'optimized':(18891,packed)}
        slots=[a['slot_id'] for a in cfg['agents'] if a.get('enabled')];results={k:[] for k in cases};sizes={}
        def call(item):
            name,sequence,slot=item;port,payload=cases[name];began=time.perf_counter_ns()
            request=dict(schema=SCHEMA,run_id=settings['run_id'],slot=slot,checkpoint_sha256=settings['checkpoint_sha256'],scope=[1,99],
                source_sequence=sequence,actor_identity=list(identity(target)),from_tick_ms=2344,target_tick_ms=2476,
                deadline_perf_ns=began+40_000_000,payload=payload,payload_sha256=payload_digest(payload))
            sizes[name]=len(encode_request(request))
            try:return dict(exchange(port,request),elapsed_ms=(time.perf_counter_ns()-began)/1e6)
            except Exception as error:return dict(status='client_rejected',reason=str(error),elapsed_ms=(time.perf_counter_ns()-began)/1e6)
        with ThreadPoolExecutor(5) as pool:
            for wave in range(24):
                for name in (('baseline','optimized') if wave%2==0 else ('optimized','baseline')):
                    results[name].extend(pool.map(call,[(name,wave*5+j,slot) for j,slot in enumerate(slots)]))
                time.sleep(.1)
        def summary(rows):
            elapsed=sorted(r['elapsed_ms'] for r in rows)
            return dict(requests=len(rows),predicted=sum(r['status']=='predicted' for r in rows),p50_ms=statistics.median(elapsed),
                p95_ms=elapsed[int(.95*(len(elapsed)-1))],max_ms=max(elapsed),rejections=dict(Counter(r.get('reason') for r in rows if r['status']!='predicted')))
        report=dict(schema='paired-five-client-link-benchmark-v1',synthetic_ten_player_inputs=True,device_input_dispatches=0,
            alternated_order=True,concurrent_clients=5,input_values_and_checkpoint_preserved=True,
            checkpoint_sha256=settings['checkpoint_sha256'],wire_bytes=sizes,summary={k:summary(v) for k,v in results.items()},results=results)
        save(out/'paired-comparison.json',report);print(json.dumps({k:v for k,v in report.items() if k!='results'},ensure_ascii=False))
    finally:
        (out/'paired-baseline-service/STOP_NEURAL_INFERENCE').write_text('Paired comparison complete',encoding='utf-8')
        try:child.wait(5)
        except Exception:
            import psutil
            try:
                proc=psutil.Process(child.pid)
                for descendant in proc.children(recursive=True):descendant.terminate()
                proc.terminate()
            except psutil.Error:pass

if __name__=='__main__':main()
