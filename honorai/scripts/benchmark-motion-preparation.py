"""CPU-only paired preparation benchmark; never connects to a game or ADB."""
import argparse,cProfile,copy,gc,importlib.util,io,json,pstats,statistics,sys,time,tracemalloc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from hok_ai.atomic_json import save
from hok_ai.observation_views import NativeFrame
from hok_ai.bot_observation import identity
from hok_ai.motion_protocol import PackedInput

OUT=ROOT/'runs/motion-link-optimization-v2-20261024'

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def fixture(i,buffs):
    from test_bot_match import frame,entity
    f=frame(100+i*132);f['entities']=[]
    for camp in (1,2):
        for j,hero in enumerate((166,107,106,133,175)):
            a=entity((camp-1)*5+j+1,camp,(-5000 if camp==1 else 7000)+j*1100,100*i+j*900,hero)
            if camp==1 and j:a['relation_to_self']='friendly'
            a['client_skills']=[dict(core_slot=s,config_id=hero*100+s) for s in (0,1,2,3,5,6,7)]
            a['client_buffs']=[];f['entities'].append(a)
    for a in f['entities']:
        for j in range(buffs):
            source=f['entities'][j%10];slot=j%3+1
            a['client_buffs'].append(dict(originator_object_id=source['game_object_id'],source_skill_id=source['presentation_config_id']*100+slot,
                skill_slot_raw=slot,instance_id=i*10000+j,config_id=100000+j,ui_start_time_raw=i*132))
    return NativeFrame(f)

def digest(payload):return (payload if isinstance(payload,PackedInput) else PackedInput.pack(payload)).digest if payload else None

def stats(values):
    v=sorted(values);return dict(p50_ms=statistics.median(v),p95_ms=v[int(.95*(len(v)-1))],max_ms=max(v))

def run(module,frames,queries):
    h=module.LiveMotionInputs(dict(role_id=0,hero_id=166,slot_id='clash'));times=[];results=[]
    for original in frames:
        f=copy.deepcopy(original);target=f['entities'][5];focus=dict(status='identified_proxy',actor_identity=list(identity(target)))
        start=time.perf_counter_ns();h.update(f,focus)
        payloads=[]
        for actor in f['entities'][5:5+queries]:
            payload=h.query(actor,packed=True) if module.__name__=='hok_ai.live_motion_inputs' else h.query(actor)
            payloads.append(payload if payload is None or isinstance(payload,PackedInput) else PackedInput.pack(payload))
        times.append((time.perf_counter_ns()-start)/1e6)
        results.append([digest(p) for p in payloads])
    return stats(times),results,h

def memory(module):
    frames=[fixture(i,0) for i in range(95)];gc.collect();tracemalloc.start()
    histories=[module.LiveMotionInputs(dict(role_id=0,hero_id=166,slot_id='clash')) for _ in range(5)]
    for original in frames:
        for history in histories:
            f=copy.deepcopy(original);target=f['entities'][5]
            history.update(f,dict(status='identified_proxy',actor_identity=list(identity(target))))
            payload=history.query(target,packed=True) if module.__name__=='hok_ai.live_motion_inputs' else history.query(target)
            if payload is not None and not isinstance(payload,PackedInput):payload=PackedInput.pack(payload)
    used,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    return dict(retained_bytes=used,peak_bytes=peak,history_rows=sum(len(h.rows) for h in histories),last_input_sha256=digest(payload))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--frames',type=int,default=120);parser.add_argument('--profile',action='store_true');a=parser.parse_args()
    old_observer=load('hok_ai.prep_baseline_observer',OUT/'baseline-source/bot_observer.py')
    old_effects=load('hok_ai.prep_baseline_effects',OUT/'baseline-source/bot_skill_effects.py')
    old=load('hok_ai.prep_baseline_inputs',OUT/'baseline-source/live_motion_inputs.py')
    old.DemonstrationTracker=old_observer.DemonstrationTracker;old.player_context=old_observer.player_context;old.SkillEffectTracker=old_effects.SkillEffectTracker
    import hok_ai.live_motion_inputs as new
    comparisons=[]
    for buffs in (0,32):
        frames=[fixture(i,buffs) for i in range(a.frames)]
        for queries in (1,5):
            timings={'baseline':[],'optimized':[]};equal=True
            # Alternate order to reduce warm-up and scheduling bias.
            for repeat in range(4):
                results={}
                for name,module in ([('baseline',old),('optimized',new)] if repeat%2==0 else [('optimized',new),('baseline',old)]):
                    timing,values,_=run(module,frames,queries);timings[name].append(timing);results[name]=values
                equal &= results['baseline']==results['optimized']
            comparisons.append(dict(buffs_per_hero=buffs,queries_per_frame=queries,model_inputs_identical=equal,rounds=timings))
    if a.profile:
        profiler=cProfile.Profile();profiler.enable();run(new,[fixture(i,32) for i in range(a.frames)],5);profiler.disable()
        stream=io.StringIO();pstats.Stats(profiler,stream=stream).sort_stats('cumulative').print_stats(24)
        (OUT/'preparation-profile.txt').write_text(stream.getvalue(),encoding='utf-8')
    memories={name:memory(module) for name,module in [('baseline',old),('optimized',new)]}
    report=dict(schema='motion-preparation-cpu-comparison-v1',game_input_dispatches=0,synthetic_ten_player_inputs=True,
        five_history_memory=memories,
        frames_per_round=a.frames,model_input_packing_included=True,comparisons=comparisons,passed=all(c['model_inputs_identical'] for c in comparisons))
    report['passed'] &= memories['baseline']['last_input_sha256']==memories['optimized']['last_input_sha256']
    save(OUT/'preparation-comparison.json',report);print(json.dumps(report))
    if not report['passed']:raise SystemExit(1)

if __name__=='__main__':main()
