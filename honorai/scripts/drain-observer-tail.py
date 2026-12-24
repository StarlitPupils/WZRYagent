"""Resume only an unprocessed committed suffix, without a collector connection."""
import argparse,collections,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.pipeline_control import read
from hok_ai.service_process import launch

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    source=a.source.resolve();output=a.output.resolve()
    if not source.is_relative_to(ROOT/'runs') or not output.is_relative_to(ROOT/'runs') or output.exists():raise ValueError('New workspace output required')
    cfg=read(source/'config.json');summary=read(source/'summary.json');wire=Path(cfg['wire_capture_source']);raw_summary=read(wire/'summary.json')
    if cfg.get('observation_mode')!='spectator' or cfg.get('execute_control') is not False or summary.get('execute') is not False or summary.get('capture_gaps')!=0:raise ValueError('Expected closed read-only gapless analysis prefix')
    done=summary['frames'];total=raw_summary['frames']
    if not 0<done<total:raise ValueError('No unprocessed suffix')
    last=None;manifest=None
    for path in (source/'observer/matches').glob('*/index.jsonl'):
        with path.open('r',encoding='utf-8') as f:tail=collections.deque(f,maxlen=1)
        if tail:
            row=json.loads(tail[0])
            if last is None or row['run_row']>last['run_row']:last=row;manifest=read(path.with_name('manifest.json'))
    if last['run_row']!=done-1:raise ValueError('Analysis summary/index frontier mismatch')
    with (wire/'index.jsonl').open('r',encoding='utf-8') as f:
        previous=None
        for _ in range(done):previous=json.loads(f.readline())
        offset=f.tell();first=json.loads(f.readline())
    if previous['source_sequence']!=last['source_sequence'] or first['run_row']!=done:raise ValueError('Raw/analysis prefix identity differs')
    cfg.update(wire_capture_start_index_offset=offset,wire_capture_start_run_row=done,offline_tail_recovery_only=True)
    scope=manifest['scope'];tick=manifest['last_tick_ms']
    cfg['spectator_user_confirmed_pause']=dict(scope=scope,tick_ms=tick,confirmed_by_user=True,expires_on_first_clock_or_scope_change=True)
    cfg['resume_observed_match']=dict(scope=scope,last_tick_ms=tick,match_id=manifest['observer_match_id'])
    cfg.setdefault('consistency_audit',{})['resume_by_slot']={'observer':dict(scope=scope,completed=3,match_number=manifest['match_index'],anchor=0,last_checked=tick)}
    cfg['tail_recovery_provenance']=dict(source=str(source),expected_frames=total-done,original_warnings_retained_at=str(source/'observer/consistency-audits'),
        permits_reclassifying_unknown_payloads=False,whole_match_complete=False)
    config=ROOT/'configs'/(output.name+'.json');save(config,cfg)
    child=launch(['E:/miniconda/python.exe','-m','hok_ai.bot_observer','--config',str(config),'--output',str(output)],ROOT/'.runtime',output.name,cwd=ROOT)
    receipt=dict(status='draining',pid=child.pid,source=str(source),wire_source=str(wire),output=str(output),config=str(config),expected_frames=total-done,
        first_raw_row=done,raw_index_byte_offset=offset,controls_device=False,model_optimizer_launched=False)
    save(ROOT/'.runtime/offline-tail-recovery.json',receipt);print(json.dumps(receipt))

if __name__=='__main__':main()
