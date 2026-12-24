"""Profile the real observer against recorded wire bundles; never connect to a device."""
import argparse,cProfile,gc,io,json,pstats,sys,time
from contextlib import nullcontext,ExitStack
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.bot_storage import open_binary
from hok_ai.game_stream import GameClient
from hok_ai.bot_observer import run


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--without-cyclic-gc',action='store_true');parser.add_argument('--frames',type=int,default=32)
    parser.add_argument('--mutable-config',action='store_true');parser.add_argument('--no-profile',action='store_true');parser.add_argument('--end-row',type=int)
    parser.add_argument('--timings',action='store_true',help='Low overhead stage wall-clock timers')
    parser.add_argument('--source',type=Path,help='Explicit previously recorded source')
    parser.add_argument('--archive-replay',action='store_true',help='Drain bounded recorded bundles without a second cadence')
    parser.add_argument('--readonly-skill-evidence',action='store_true')
    parser.add_argument('--prefetch',action='store_true')
    parser.add_argument('--overlap-compression',action='store_true')
    args=parser.parse_args()
    runtime=json.loads((ROOT/'.runtime/current-bot-training.json').read_text(encoding='utf-8'))
    source=args.source or Path(runtime['control']['source']);config=json.loads((source/'config.json').read_text(encoding='utf-8'))
    candidates=[(p,json.loads(p.read_text(encoding='utf-8'))) for p in (source/'observer/matches').glob('*/manifest.json')]
    path,m=next((p,m) for p,m in reversed(candidates) if m['records']>=max(args.frames+40,args.end_row or 0))
    end=args.end_row or m['records']-40
    rows=[json.loads(x) for x in (path.parent/'index.jsonl').read_text(encoding='utf-8').splitlines()[:m['records']]][end-args.frames:end]
    bundles=[]
    with ExitStack() as stack:
        streams={name:stack.enter_context(open_binary(source/'observer'/('frames.'+name+'.zst'))) for name in ('hks','hke','hkv','hkm')}
        for row in rows:
            raw=[]
            for name,stream in streams.items():
                a,b=row['offsets'][name];stream.seek(a);raw.append(stream.read(b-a))
            bundles.append(b''.join(raw))
    folder=ROOT/'runs/spectator-rate-achievement-20261021';folder.mkdir(exist_ok=True)
    mode=('mutable-config' if args.mutable_config else 'readonly-config')+('-gc-paused' if args.without_cyclic_gc else '-default-gc');output=folder/(mode+'-'+time.strftime('%H%M%S'))
    config.update(execute_control=False,capture_hz=20,benchmark_only=True,stop_file=str(output/'NO_INPUT'))
    # Replay only the bounded in-memory bundles below. A live archive binding
    # would bypass RecordedSocket and profile the production stream instead.
    config.pop('wire_capture_source',None)
    config['archive_prefetch']=args.prefetch
    config['readonly_skill_evidence_cache']=args.readonly_skill_evidence
    config['overlap_observation_compression']=args.overlap_compression
    if args.prefetch and not args.archive_replay:parser.error('--prefetch requires --archive-replay')
    if args.archive_replay:config['wire_capture_source']='bounded-recorded-benchmark-only'
    config['consistency_audit']={'enabled':False};config.pop('end_screen',None)
    class RecordedSocket:
        def __init__(self):self.number=-1;self.data=b'';self.at=0
        def setsockopt(self,*args):pass
        def close(self):pass
        def sendall(self,request):
            if request!=b'BND7':raise ValueError('Only recorded bundles are allowed')
            if self.number+1>=len(bundles):raise EOFError('Bounded replay exhausted')
            self.number+=1;self.data=bundles[self.number];self.at=0
            if not args.archive_replay:time.sleep(.010)
        def recv(self,n):
            data=self.data[self.at:self.at+n];self.at+=len(data);return data
    recorded=RecordedSocket()
    def client(**kwargs):
        if args.mutable_config:kwargs['readonly_configurations']=False
        kwargs.pop('timeout',None)
        with patch('hok_ai.game_stream.socket.create_connection',return_value=recorded):return GameClient(**kwargs)
    def archive_client(*a,**kwargs):
        return client(port=18768,viewport=kwargs.get('viewport'),readonly_configurations=True)
    collections=[];began_gc=None
    def gc_event(phase,info):
        nonlocal began_gc
        if phase=='start':began_gc=time.perf_counter()
        elif began_gc is not None:collections.append(time.perf_counter()-began_gc);began_gc=None
    was_enabled=gc.isenabled();gc.callbacks.append(gc_event)
    stage_times={}
    def timed(name,original):
        def call(*a,**kw):
            started=time.perf_counter_ns()
            try:return original(*a,**kw)
            finally:
                elapsed=(time.perf_counter_ns()-started)/1e9
                row=stage_times.setdefault(name,{'calls':0,'seconds':0,'maximum_seconds':0})
                row['calls']+=1;row['seconds']+=elapsed;row['maximum_seconds']=max(row['maximum_seconds'],elapsed)
        return call
    try:
        if args.without_cyclic_gc:gc.disable()
        profiler=cProfile.Profile();start=time.perf_counter()
        with ExitStack() as timing_stack,patch('hok_ai.bot_observer.GameClient',side_effect=client),patch('hok_ai.bot_observer.DeviceLease',return_value=nullcontext()):
            from hok_ai.bot_recording import FrameEvidence
            completed=0;original_exit=FrameEvidence.__exit__
            def finish_frame(self,*exc):
                nonlocal completed
                result=original_exit(self,*exc);completed+=1
                if completed==len(bundles):
                    (output/'STOP_OBSERVER').write_text('End of committed recorded benchmark',encoding='utf-8')
                return result
            timing_stack.enter_context(patch.object(FrameEvidence,'__exit__',finish_frame))
            if args.archive_replay:
                timing_stack.enter_context(patch('hok_ai.wire_capture.ArchiveGameClient',side_effect=archive_client))
            if args.timings:
                from hok_ai import bot_observer,bot_recording,bot_storage,core_stream,game_stream,spectator_observation,bot_utility
                for owner,name in ((GameClient,'pull_with_core'),(game_stream,'decode_frame'),(game_stream,'interpret_frame'),
                    (core_stream,'decode_frame'),(bot_recording,'write_frame_evidence'),(bot_storage.BlockWriter,'_commit'),
                    (bot_observer,'save'),(bot_observer.DemonstrationTracker,'observe'),
                    (spectator_observation.SpectatorObservation,'roles_and_labels'),(bot_utility.UtilityLearner,'observe'),(json,'dumps')):
                    label=getattr(owner,'__name__',str(owner))+'.'+name
                    timing_stack.enter_context(patch.object(owner,name,timed(label,getattr(owner,name))))
            if args.no_profile:run(config,output,30)
            else:profiler.runcall(run,config,output,30)
        elapsed=time.perf_counter()-start
    finally:
        gc.callbacks.remove(gc_event)
        if was_enabled:gc.enable()
    text=io.StringIO()
    if not args.no_profile:pstats.Stats(profiler,stream=text).strip_dirs().sort_stats('cumulative').print_stats(30)
    (output/'profile.txt').write_text(text.getvalue(),encoding='utf-8')
    if completed!=len(bundles):raise ValueError('Benchmark did not commit every bounded input frame')
    report={'mode':mode,'source':str(source),'output':str(output),'frames':completed,'elapsed_seconds':elapsed,
        'cyclic_gc_collections':len(collections),'cyclic_gc_seconds':sum(collections),'no_device_connection':True,'fake_guest_delay_ms':0 if args.archive_replay else 10,
        'archive_replay':args.archive_replay,'readonly_skill_evidence':args.readonly_skill_evidence,
        'prefetch':args.prefetch,'overlap_compression':args.overlap_compression,
        'steady_state_audits_disabled_for_benchmark_only':True,'actual_live_performance_verified':False,'stage_times':stage_times}
    save(output/'profile-summary.json',report);print(json.dumps(report));print(text.getvalue())


if __name__=='__main__':main()
