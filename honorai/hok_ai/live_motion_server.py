"""One local GPU predictor for an explicitly authorized bounded movement trial.

The service has no ADB or touch transport. Controllers independently check
identity, freshness, confidence, correction size and tower safety before input.
"""
import argparse,json,math,os,queue,socket,struct,threading,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .atomic_json import save
from .live_motion_advice import SCHEMA,MAX_PACKET,exact,validate_trial
from .live_motion_inputs import payload_digest
from .motion_protocol import PackedInput,decode_request

ECHO=('run_id','slot','checkpoint_sha256','scope','source_sequence','actor_identity',
      'from_tick_ms','target_tick_ms','payload_sha256')

def validate_request(request,settings,slots,trained_pairs):
    if not isinstance(request,dict) or request.get('schema')!=SCHEMA:raise ValueError('Wrong request schema')
    for key in ('run_id','checkpoint_sha256'):
        if request.get(key)!=settings[key]:raise ValueError('Wrong inference run/model')
    if request.get('slot') not in slots:raise ValueError('Unknown instance slot')
    if type(request.get('deadline_perf_ns')) is not int or not 0<request['deadline_perf_ns']-time.perf_counter_ns()<=40_000_000:
        raise ValueError('Expired or excessive inference deadline')
    scope=request.get('scope');actor=request.get('actor_identity')
    if not isinstance(scope,list) or len(scope)!=2 or any(type(x) is not int or x<=0 for x in scope):raise ValueError('Invalid match scope')
    if not isinstance(actor,list) or len(actor)!=4 or any(type(x) is not int or x<=0 for x in actor) or actor[3] not in (1,2):raise ValueError('Invalid actor identity')
    for key in ('source_sequence','from_tick_ms','target_tick_ms'):
        if type(request.get(key)) is not int or request[key]<0:raise ValueError('Invalid source clock/sequence')
    if request['target_tick_ms']!=request['from_tick_ms']+132:raise ValueError('Wrong prediction interval')
    payload=request.get('payload')
    if not isinstance(payload,(dict,PackedInput)) or payload_digest(payload)!=request.get('payload_sha256'):raise ValueError('Payload digest mismatch')
    import numpy as np
    roles=payload.get('roles')
    if not isinstance(roles,list) or len(roles)!=2 or any(type(x) is not int for x in roles) or tuple(roles) not in trained_pairs or roles[1]!=actor[2]:
        raise ValueError('Untrained or mismatched role/hero')
    features=np.asarray(payload.get('features'),dtype=np.float32);players=np.asarray(payload.get('players'),dtype=np.float32)
    mask=np.asarray(payload.get('player_mask'))
    if features.shape!=(16,144) or players.shape!=(16,10,16) or mask.shape!=(16,10) or mask.dtype!=np.bool_:
        raise ValueError('Input dimensions/mask type differ from trained schema')
    if not np.isfinite(features).all() or not np.isfinite(players).all():raise ValueError('Nonfinite model inputs')
    validity=features[:,64:128]
    if not np.isin(validity,[0.,1.]).all() or np.any(features[:,:64][validity==0]!=0):raise ValueError('Unknown feature values must retain explicit masks')
    return payload

def answer(request,settings,slots,trained_pairs,predict):
    payload=validate_request(request,settings,slots,trained_pairs)
    began=time.perf_counter_ns();direction,confidence=predict(payload);elapsed=(time.perf_counter_ns()-began)/1e6
    if time.perf_counter_ns()>=request['deadline_perf_ns']:raise ValueError('Inference exceeded source deadline')
    if type(direction) is not int or not 0<=direction<=16 or not math.isfinite(confidence) or not 0<=confidence<=1:
        raise ValueError('Invalid prediction output')
    return dict(status='predicted',direction_class=direction,direction_confidence=confidence,inference_ms=elapsed,
                payload_encoding=getattr(payload,'encoding','legacy-json'),
                **{key:request[key] for key in ECHO})

def handle(sock,settings,slots,trained_pairs,predict):
    sock.settimeout(.04);sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    try:
        size=struct.unpack('<I',exact(sock,4))[0]
        if not 1<=size<=MAX_PACKET:raise ValueError('Inference packet exceeds bound')
        request=decode_request(exact(sock,size));result=answer(request,settings,slots,trained_pairs,predict)
    except (OSError,ValueError,TypeError,KeyError,OverflowError) as exc:
        result=dict(status='rejected',reason=str(exc)[:250])
    raw=json.dumps(result,separators=(',',':'),allow_nan=False).encode()
    try:sock.sendall(struct.pack('<I',len(raw))+raw)
    except OSError:pass
    return result

class Predictor:
    def __init__(self,checkpoint,settings):
        from .runtime_threads import configure_cpu_threads
        configure_cpu_threads()
        import torch
        from .frozen_observer import FrozenObserver
        self.torch=torch;torch.set_num_threads(1);self.shadow=FrozenObserver('cuda');self.shadow.load(checkpoint)
        if self.shadow.sha!=settings['checkpoint_sha256']:raise ValueError('Loaded checkpoint differs from pinned experiment')
        from .motion_protocol import PACKED_SIZE
        self.host_inputs=torch.empty((5,PACKED_SIZE),dtype=torch.uint8,pin_memory=True)
        self.host_array=self.host_inputs.numpy()
        self.device_inputs=torch.empty((5,PACKED_SIZE),dtype=torch.uint8,device=self.shadow.device)
        self.graphs={};self.graph_results={}
        # Initialize CUDA kernels before controllers can connect. No cold-start
        # latency is allowed to reach a movement command.
        pair=sorted(self.shadow.trained_pairs)[0]
        warm=dict(features=[[0.]*144 for _ in range(16)],roles=list(pair),
                  players=[[[0.]*16 for _ in range(10)] for _ in range(16)],player_mask=[[True]*10 for _ in range(16)])
        for _ in range(3):self(warm)
    def __call__(self,payload):
        return self.batch([payload])[0]
    def inputs(self,size):
        torch=self.torch;raw=self.device_inputs[:size]
        return (raw[:,:9216].view(torch.float32).reshape(size,16,144),
            raw[:,9216:9232].view(torch.int64).reshape(size,2),
            raw[:,9232:19472].view(torch.float32).reshape(size,16,10,16),
            raw[:,19472:].view(torch.bool).reshape(size,16,10))
    def scored(self,size):
        torch=self.torch;probability=self.shadow.model(*self.inputs(size))[0].softmax(-1)
        confidence,direction=probability.max(-1)
        return torch.stack((direction.to(torch.float32),confidence),-1)
    def enable_graphs(self):
        """Exact-size graphs reuse one allocator pool; one GPU worker replays."""
        torch=self.torch;stream=torch.cuda.Stream(device=self.shadow.device)
        stream.wait_stream(torch.cuda.current_stream(self.shadow.device));pool=torch.cuda.graph_pool_handle()
        with torch.inference_mode(),torch.cuda.stream(stream):
            for size in range(1,6):
                for _ in range(3):self.scored(size)
                stream.synchronize();graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,pool=pool,stream=stream):result=self.scored(size)
                self.graphs[size]=graph;self.graph_results[size]=result
        torch.cuda.current_stream(self.shadow.device).wait_stream(stream)
    def batch(self,payloads):
        import numpy as np
        torch=self.torch;device=self.shadow.device
        size=len(payloads)
        if not 1<=size<=5:raise ValueError('Live inference batch must contain 1..5 requests')
        # One reusable pinned transfer replaces four allocating/blocking uploads.
        # Byte views retain the exact FP32/INT64/Boolean model tensor values.
        for i,payload in enumerate(payloads):
            packed=payload if isinstance(payload,PackedInput) else PackedInput.pack(payload)
            np.copyto(self.host_array[i],np.frombuffer(packed.data,dtype=np.uint8))
        with torch.inference_mode():
            raw=self.device_inputs[:size];raw.copy_(self.host_inputs[:size],non_blocking=True)
            if size in self.graphs:self.graphs[size].replay();scored=self.graph_results[size]
            else:scored=self.scored(size)
            result=scored.cpu().tolist()
            return [(int(direction),probability) for direction,probability in result]

class Batcher:
    """At most five pending clients share one inference, waiting up to 1 ms."""
    def __init__(self,predict_batch,warmup=None):
        self.predict_batch=predict_batch;self.jobs=queue.Queue(5);self.stop=threading.Event();self.error=None
        self.precise_wait=os.name=='nt'
        self.warmup=warmup;self.ready=threading.Event()
        self.worker=threading.Thread(target=self.work,daemon=True);self.worker.start()
        if not self.ready.wait(45) or self.error:raise RuntimeError(self.error or 'CUDA worker warmup timed out')
    def __call__(self,payload):
        job={'payload':payload,'done':threading.Event(),'cancelled':False}
        try:self.jobs.put_nowait(job)
        except queue.Full:raise ValueError('Inference queue is full')
        if not self.wait_done(job['done'],.035):job['cancelled']=True;raise TimeoutError('Batched inference budget expired')
        if 'error' in job:raise ValueError(job['error'])
        return job['result']
    def wait_done(self,event,timeout):
        if not self.precise_wait:return event.wait(timeout)
        # Windows condition waits round tiny timeouts to a ~15.6 ms tick on
        # this host. Python sleep uses a high-resolution waitable timer instead.
        deadline=time.perf_counter()+timeout
        while not event.is_set():
            remaining=deadline-time.perf_counter()
            if remaining<=0:return event.is_set()
            time.sleep(min(.001,remaining))
        return True
    def next_job(self,timeout):
        if not self.precise_wait:return self.jobs.get(timeout=timeout)
        deadline=time.perf_counter()+timeout
        while True:
            try:return self.jobs.get_nowait()
            except queue.Empty:
                remaining=deadline-time.perf_counter()
                if remaining<=0:raise
                time.sleep(min(.00025,remaining))
    def work(self):
        try:
            if self.warmup:self.warmup()
        except Exception as error:self.error=f'{type(error).__name__}: {error}';self.ready.set();return
        self.ready.set()
        while not self.stop.is_set():
            try:first=self.jobs.get(timeout=.1)
            except queue.Empty:continue
            group=[first];until=time.perf_counter()+.001
            while len(group)<5:
                remaining=until-time.perf_counter()
                if remaining<=0:break
                try:group.append(self.next_job(remaining))
                except queue.Empty:break
            group=[job for job in group if not job['cancelled']]
            if not group:continue
            try:
                results=self.predict_batch([job['payload'] for job in group])
                if len(results)!=len(group):raise ValueError('Batched output count differs')
                for job,result in zip(group,results):job['result']=result
            except Exception as error:
                self.error=f'{type(error).__name__}: {error}'
                for job in group:job['error']=self.error
            finally:
                for job in group:job['done'].set()
    def close(self):self.stop.set();self.worker.join(1)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    cfg=json.loads(a.config.read_text('utf-8'));settings=cfg['neural_motion_trial'];validate_trial(settings)
    from .pipeline_session import neural_trial_spec
    neural_trial_spec(Path(__file__).resolve().parents[1],cfg)
    a.output.mkdir(parents=True,exist_ok=True);predict=Predictor(Path(settings['checkpoint']),settings)
    slots={b['slot_id'] for b in cfg['agents'] if b.get('enabled')};count=0;accepted=0;last_save=0
    base=dict(schema=SCHEMA,checkpoint=settings['checkpoint'],checkpoint_sha256=settings['checkpoint_sha256'],
        run_id=settings['run_id'],shared_model_copies=1,parameters=sum(x.numel() for x in predict.shadow.model.parameters()),
        device='cuda',port=settings['port'],experimental_user_authorized=True,offline_promotion_gate_passed=False,
        scope=settings['scope'],server_dispatches_input=False,input_encoding='observer-f32le-v1',
        inference_loader='mapped_weights_standard_layout')
    def warm_worker():
        pair=sorted(predict.shadow.trained_pairs)[0]
        warm=dict(features=[[0.]*144 for _ in range(16)],roles=list(pair),
            players=[[[0.]*16 for _ in range(10)] for _ in range(16)],player_mask=[[True]*10 for _ in range(16)])
        for size in range(1,6):predict.batch([warm]*size)
        predict.enable_graphs()
    batcher=Batcher(predict.batch,warmup=warm_worker)
    base.update(cuda_graphs=len(predict.graphs),cuda_graph_pool_shared=True,
        cuda_allocated_bytes=predict.torch.cuda.memory_allocated(predict.shadow.device),
        cuda_reserved_bytes=predict.torch.cuda.memory_reserved(predict.shadow.device))
    with socket.socket() as server,(a.output/'predictions.jsonl').open('a',encoding='utf-8') as journal,ThreadPoolExecutor(5) as clients:
        server.bind(('127.0.0.1',settings['port']));server.listen(5);server.settimeout(.05)
        save(a.output/'status.json',dict(base,status='ready',requests=0,predictions=0,checked_unix_s=time.time()))
        pending=set()
        def serve(connection):
            with connection:return handle(connection,settings,slots,predict.shadow.trained_pairs,batcher)
        while not (a.output/'STOP_NEURAL_INFERENCE').exists():
            completed={f for f in pending if f.done()};pending-=completed
            for future in completed:
                result=future.result();count+=1;accepted+=int(result['status']=='predicted')
                journal.write(json.dumps(dict(result,checked_unix_s=time.time()),separators=(',',':'),allow_nan=False)+'\n');journal.flush()
            try:
                connection,_=server.accept()
                if sum(not future.done() for future in pending)>=5:connection.close()
                else:pending.add(clients.submit(serve,connection))
            except socket.timeout:pass
            if time.monotonic()-last_save>=1:
                save(a.output/'status.json',dict(base,status='ready',requests=count,predictions=accepted,batching_maximum_wait_ms=1,
                    gpu_error=batcher.error,checked_unix_s=time.time()));last_save=time.monotonic()
        for future in pending:
            result=future.result();count+=1;accepted+=int(result['status']=='predicted')
            journal.write(json.dumps(dict(result,checked_unix_s=time.time()),separators=(',',':'),allow_nan=False)+'\n')
        batcher.close()
        save(a.output/'status.json',dict(base,status='stopped',requests=count,predictions=accepted,checked_unix_s=time.time()))

if __name__=='__main__':main()
