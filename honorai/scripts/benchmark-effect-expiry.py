"""Compare Buff event/state equality and allocation peaks, without devices."""
import gc,hashlib,importlib.util,json,sys,time,tracemalloc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from hok_ai.atomic_json import save
from hok_ai.bot_skill_effects import SkillEffectTracker
OUT=ROOT/'runs/motion-link-optimization-v2-20261024'

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def main():
    fixture=load('effect_fixture',ROOT/'scripts/benchmark-motion-preparation.py').fixture
    old=load('hok_ai.expiry_baseline',OUT/'baseline-source/bot_skill_effects.py');results={}
    fixture(0,8)  # Exclude first-import/module caches equally from both runs.
    for name,cls in [('baseline',old.SkillEffectTracker),('optimized',SkillEffectTracker)]:
        gc.collect();tracemalloc.start();tracker=cls();digest=hashlib.sha256();events=0;began=time.perf_counter()
        for i in range(420):
            f=fixture(i,8);new=tracker.observe(f,'memory-comparison');events+=len(new)
            digest.update(json.dumps(new,sort_keys=True,separators=(',',':')).encode())
        used,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
        results[name]=dict(frames=420,buffs_per_hero=8,seen=len(tracker.seen),events=events,
            event_sha256=digest.hexdigest(),state_sha256=hashlib.sha256(json.dumps(tracker.state(),sort_keys=True).encode()).hexdigest(),
            retained_bytes=used,peak_bytes=peak,elapsed_with_tracemalloc_s=time.perf_counter()-began)
        del tracker
    report=dict(schema='effect-expiry-memory-comparison-v1',game_input_dispatches=0,results=results,
        events_identical=results['baseline']['event_sha256']==results['optimized']['event_sha256'],
        persisted_state_identical=results['baseline']['state_sha256']==results['optimized']['state_sha256'])
    report['passed']=report['events_identical'] and report['persisted_state_identical'];save(OUT/'effect-expiry-memory.json',report);print(json.dumps(report))
    if not report['passed']:raise SystemExit(1)

if __name__=='__main__':main()
