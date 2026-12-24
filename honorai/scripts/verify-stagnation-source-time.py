"""Replay the saved false-alert interval without contacting the game."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.bot_storage import open_binary
from hok_ai.spectator_observation import analysis_view,camp_view
from hok_ai.capture_stagnation import EnemyStagnationGuard
from hok_ai.atomic_json import save

source=ROOT/'runs/pro-spectator-40hz-analysis-20261022-193340/observer'
rows=[json.loads(s) for s in (source/'matches/000023/index.jsonl').read_text('utf-8').splitlines()]
old=EnemyStagnationGuard();fixed=EnemyStagnationGuard();samples=[]
with open_binary(source/'observations.jsonl.zst') as reader:
    for at in list(range(0,446,20))+[445]:
        begin,end=rows[at]['offsets']['observations'];reader.seek(begin)
        frame=json.loads(reader.read(end-begin));view=camp_view(analysis_view(frame),2)
        capture=view['source_capture']['bundle_receive_perf_ns']/1e9
        processing=capture+view['analysis_queue_delay_ms']/1000
        previous=old.check(view,processing);current=fixed.check(view)
        samples.append({'sequence':view['sequence'],'capture_s':capture,'processing_s':processing,
                        'old_processing_timer_alert':previous['learning_blocked'],
                        'fixed_source_timer_alert':current['learning_blocked']})
assert any(s['old_processing_timer_alert'] for s in samples)
assert not any(s['fixed_source_timer_alert'] for s in samples)
result={'source':str(source),'segment':23,'sampled_frames':len(samples),
        'source_elapsed_s':samples[-1]['capture_s']-samples[0]['capture_s'],
        'processing_elapsed_s':samples[-1]['processing_s']-samples[0]['processing_s'],
        'old_false_alert_reproduced':True,'fixed_interval_no_false_alert':True,
        'raw_data_modified':False,'samples':samples,'checked_unix_s':time.time()}
directory=ROOT/'runs/stagnation-end-fix-20261022';directory.mkdir(parents=True,exist_ok=True)
save(directory/'history-replay-verification.json',result)
print(json.dumps({k:v for k,v in result.items() if k!='samples'},ensure_ascii=False))
