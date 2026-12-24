"""Replay four authoritative wire channels through GameClient; no live devices."""
import argparse,cProfile,gc,hashlib,io,json,pstats,statistics,subprocess,sys,time,tracemalloc
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.game_stream import GameClient
from hok_ai.bot_storage import open_binary
from hok_ai.bot_policy import BotPolicy
from hok_ai.bot_learning import OpponentLearner
from hok_ai.bot_observation import actors,identity
from hok_ai.bot_rich_features import rich_features
from hok_ai.bot_recording import encode_frame_evidence
OUT=ROOT/'runs/control-loop-optimization-20261024'
TIMING={'host_receive_perf_ns','request_round_trip_ms','receiver_processing_ms','request_to_ready_ms',
        'bundle_request_start_perf_ns','bundle_timing_ms','deadline_host_ns'}

def normalize(value):
    if isinstance(value,dict):return {k:normalize(v) for k,v in value.items() if k not in TIMING}
    if isinstance(value,list):return [normalize(v) for v in value]
    return value

class ReplaySocket:
    def __init__(self,raws):
        self.request=b'BND9' if raws[0][1][:4]==b'HKE4' else b'BND7'
        self.raws=iter(raws);self.pending=memoryview(b'');self.requests=0
    def setsockopt(self,*args):pass
    def sendall(self,request):
        if request!=self.request:raise ValueError('Unexpected request while replaying original bundle')
        if self.pending:raise ValueError('Previous wire bundle not fully consumed')
        self.pending=memoryview(b''.join(next(self.raws)));self.requests+=1
    def recv(self,n):
        result=self.pending[:n].tobytes();self.pending=self.pending[n:];return result
    def close(self):pass

def frames():
    source=ROOT/'runs/web-five_bot-20261024-185936/capture/clash'
    with (source/'matches/000001/index.jsonl').open(encoding='utf-8') as stream:indices=[json.loads(next(stream)) for _ in range(64)]
    raws=[]
    from contextlib import ExitStack
    with ExitStack() as stack:
        channels={k:stack.enter_context(open_binary(source/('frames.'+k+'.zst'))) for k in ('hks','hke','hkv','hkm')}
        for row in indices:
            sample=[]
            for key,stream in channels.items():
                start,end=row['offsets'][key];stream.seek(start);raw=stream.read(end-start)
                if len(raw)!=end-start:raise ValueError('Truncated authoritative wire')
                sample.append(raw)
            raws.append(tuple(sample))
    return source,raws

def run(raws,readonly,*,memory=False):
    cfg=json.loads((ROOT/'configs/bot_five_role_latency_ready_20261021.json').read_text(encoding='utf-8'))
    binding=next(a for a in cfg['agents'] if a['slot_id']=='clash');profile=cfg['touch_profiles'][binding['touch_profile']]
    policy=BotPolicy(binding,profile,OpponentLearner());sock=ReplaySocket(raws)
    # The only network constructor is replaced by an in-memory, wire-exact socket.
    with patch('hok_ai.game_stream.socket.create_connection',return_value=sock):client=GameClient(viewport=profile['resolution'],readonly_configurations=readonly)
    client.readonly_skill_evidence_cache=readonly;times=[];encoding=[];hashes=[];actions=[];vectors=[];retained=[]
    if memory:gc.collect()
    if memory is True:tracemalloc.start()
    for i in range(len(raws)):
        version=12 if raws[i][1][:4]==b'HKE4' else 5
        start=time.perf_counter_ns();frame,returned=client.pull_with_core(version,include_vision=True,vision_version=5,bundle=True,include_mechanics=True,mechanics_version=11)
        elapsed=(time.perf_counter_ns()-start)/1e6
        if returned!=raws[i]:raise AssertionError('Original wire bytes changed')
        if i>=3:times.append(elapsed)
        if memory:
            retained.append(frame)
            if len(retained)>5:retained.pop(0)
            continue
        normalized=normalize(frame);hashes.append(hashlib.sha256(json.dumps(normalized,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest())
        action=policy.decide(frame);actions.append(normalize(action))
        vectors.append([(identity(actor),rich_features(frame,actor).tobytes().hex()) for actor in actors(frame) if actor['kind']=='heroes'])
        start=time.perf_counter_ns();encoded=encode_frame_evidence(frame);encoding.append((time.perf_counter_ns()-start)/1e6)
        if json.loads(encoded)!=frame:raise AssertionError('Journal serialization changed an observation')
    if memory:
        if memory=='rss':
            import psutil
            from hok_ai.buff_catalog import catalog,_indexed_catalog,_readonly_configuration
            gc.collect();info=psutil.Process().memory_info()
            return dict(rss_bytes=info.rss,private_bytes=getattr(info,'private',None),held_frames=len(retained),
                full_catalog_loaded=bool(catalog.cache_info().currsize),indexed_catalog_used=_indexed_catalog() is not None if readonly else False,
                cached_readonly_definitions=_readonly_configuration.cache_info().currsize)
        used,peak=tracemalloc.get_traced_memory();tracemalloc.stop();return dict(retained_bytes=used,peak_bytes=peak,held_frames=len(retained))
    def stats(values):
        v=sorted(values);return dict(p50_ms=statistics.median(v),p95_ms=v[int(.95*(len(v)-1))],max_ms=max(v))
    return dict(capture=stats(times),encoding=stats(encoding),frame_hashes=hashes,actions=actions,hero_vectors=vectors)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--profile',action='store_true');parser.add_argument('--worker-readonly',type=int,choices=(0,1));a=parser.parse_args();source,raws=frames()
    if a.worker_readonly is not None:
        print(json.dumps(run(raws,bool(a.worker_readonly),memory='rss')));return
    # Warm catalog/template imports equally before taking timings or allocations.
    run(raws[:4],False);run(raws[:4],True)
    rounds=[];passed=True
    for repeat in range(4):
        pair={}
        for name,readonly in ([('baseline',False),('optimized',True)] if repeat%2==0 else [('optimized',True),('baseline',False)]):pair[name]=run(raws,readonly)
        for key in ('frame_hashes','actions','hero_vectors'):
            if pair['baseline'][key]!=pair['optimized'][key]:raise AssertionError(key+' differs')
        rounds.append({n:{k:v for k,v in r.items() if k in ('capture','encoding')} for n,r in pair.items()})
    memory={name:run(raws,flag,memory=True) for name,flag in [('baseline',False),('optimized',True)]}
    if a.profile:
        profiler=cProfile.Profile();profiler.enable();run(raws,False);profiler.disable();stream=io.StringIO()
        pstats.Stats(profiler,stream=stream).sort_stats('cumulative').print_stats(25);(OUT/'capture-profile.txt').write_text(stream.getvalue(),encoding='utf-8')
    workers={'baseline':[],'optimized':[]}
    for repeat in range(3):
        for name,flag in ([('baseline',0),('optimized',1)] if repeat%2==0 else [('optimized',1),('baseline',0)]):
            result=subprocess.run([sys.executable,__file__,'--worker-readonly',str(flag)],cwd=ROOT,capture_output=True,text=True,check=True,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),timeout=60)
            workers[name].append(json.loads(result.stdout))
    report=dict(schema='five-control-capture-replay-optimization-v1',source=str(source),frames_per_round=len(raws),rounds=rounds,isolated_worker_memory=workers,
        five_retained_frames=memory,wire_frame_action_and_features_identical=True,raw_archive_changed=False,device_inputs=0,passed=passed)
    save(OUT/'capture-comparison.json',report);print(json.dumps(report))

if __name__=='__main__':main()
