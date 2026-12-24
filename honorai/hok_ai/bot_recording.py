"""Per-match durable indexes into the authoritative run journals and four wire files."""
from datetime import datetime, timezone
import gzip
import io
import json
import os
import time
from pathlib import Path
from .bot_storage import open_text,open_binary,BlockWriter
from .atomic_json import save as atomic_json_save
from .observation_views import NativeFrame
try:
    from . import strict_json_guard as _json_guard
    if not _json_guard.available:_json_guard=None
except ImportError:
    _json_guard=None


def save(path,value):
    atomic_json_save(path,value)


def _encode_frame_value(frame):
    # Native frames use a strict native type/finite-number preflight when
    # available. Other values require a full round trip before fast encoding;
    # nonfinite-to-null conversion must never be accepted.
    try:
        import orjson
    except ImportError:
        return json.dumps(frame,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    try:
        if _json_guard is not None and isinstance(frame,NativeFrame):
            if _json_guard.is_supported(frame):return orjson.dumps(frame)
            return json.dumps(frame,ensure_ascii=False,separators=(',',':'),allow_nan=False)
        raw=orjson.dumps(frame)
        if orjson.loads(raw)==frame:return raw
    except (TypeError,ValueError,OverflowError):pass
    return json.dumps(frame,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def encode_frame_evidence(frame):
    value=_encode_frame_value(frame)
    return (value.decode('utf-8') if isinstance(value,bytes) else value)+'\n'


def write_frame_evidence(stream,frame,compression_pool=None):
    value=_encode_frame_value(frame)
    if (isinstance(value,bytes) and isinstance(stream,io.TextIOWrapper) and
            isinstance(stream.buffer,BlockWriter) and getattr(stream,'_honor_raw_utf8_evidence',False) and
            stream.encoding.lower().replace('-','')=='utf8'):
        # Drain any pending text first. These are the exact UTF-8 bytes that
        # decode/re-encode would produce, without two full-size text copies.
        stream.flush();stream.buffer.write(value);stream.buffer.write(b'\n')
        if compression_pool is not None:stream.buffer.begin_compression(compression_pool)
    else:stream.write((value.decode('utf-8') if isinstance(value,bytes) else value)+'\n')


class FrameEvidence:
    """Keep capture evidence on normal/exceptional exit, after the input critical path.

    Consumers must treat the decoded frame as read-only, as with the capture API.
    No sampling or field removal; journal offsets are committed by MatchRecorder.
    """
    def __init__(self,observations,wires,frame,raws,*,compression_pool=None):
        self.observations,self.wires,self.frame,self.raws=observations,wires,frame,raws
        self.record_ms=0
        self.compression_pool=compression_pool

    def __enter__(self):return self

    def __exit__(self,*exc):
        started=time.monotonic_ns()
        for stream,raw in zip(self.wires,self.raws):stream.write(raw)
        write_frame_evidence(self.observations,self.frame,self.compression_pool)
        self.record_ms=(time.monotonic_ns()-started)/1e6
        return False


class MatchRecorder:
    def __init__(self,root,slot):
        self.root=Path(root);self.slot=slot;self.current=None;self.index=None;self.next_id=1
        self.directory=self.root/'matches';self.directory.mkdir()
        self.active_gap=None;self.gap_count=0

    def gap(self,error):
        if self.active_gap is not None:return False
        self.gap_count+=1
        self.active_gap={'started_unix_s':time.time(),'error':error,'recovered':False}
        if self.current:self.current.setdefault('capture_gaps',[]).append(self.active_gap)
        with (self.root/'capture-gaps.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps({'type':'gap_start',**self.active_gap})+'\n')
        return True

    def recovered(self):
        if self.active_gap is None:return
        self.active_gap.update(recovered=True,recovered_unix_s=time.time())
        with (self.root/'capture-gaps.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps({'type':'gap_recovered',**self.active_gap})+'\n')
        self.active_gap=None

    def commit(self,frame,row,offsets,*,active=True):
        clock=frame.get('match_clock')
        if clock and active:
            scope=[frame['session_id'],clock['source_identity']];tick=clock['logic_tick_ms']
            if self.current and (scope!=self.current['scope'] or tick<self.current['last_tick_ms']):
                self.finish('clock_domain_or_match_changed')
            if self.current is None:
                folder=self.directory/f'{self.next_id:06d}';folder.mkdir();self.next_id+=1
                self.index=(folder/'index.jsonl').open('x',encoding='utf-8')
                self.current={'schema':'native-match-index-v1','slot':self.slot,'match_index':self.next_id-1,
                    'scope':scope,'status':'open','first_tick_ms':tick,'last_tick_ms':tick,
                    'first_run_row':row,'last_run_row':row,'records':0,'unknown_clock_frames':0,'max_gap_ms':0,
                    'started_mid_match':tick>2000,'opened_utc':datetime.now(timezone.utc).isoformat(),
                    'authoritative_agent_directory':str(self.root.resolve()),'index_file':'index.jsonl',
                    'wire_channels':['hks','hke','hkv','hkm'],'observations_include_unmapped_fields':True,
                    'complete_start_to_end':False,'winner_verified':False,'folder':str(folder.resolve())}
        if self.current is None:return
        value=self.current
        if clock:
            tick=clock['logic_tick_ms']
            value['max_gap_ms']=max(value['max_gap_ms'],tick-value['last_tick_ms'])
            value['last_tick_ms']=tick
        else:value['unknown_clock_frames']+=1
        value['last_run_row']=row;value['records']+=1
        self.index.write(json.dumps({'run_row':row,'source_sequence':frame['sequence'],
            'game_tick_ms':clock['logic_tick_ms'] if clock else None,'offsets':offsets},separators=(',',':'))+'\n')
        self.index.flush()
        if value['records']==1 or value['records']%10==0:save(Path(value['folder'])/'manifest.json',value)

    def finish(self,reason,episode=None,outcome=None,evidence=()):
        if self.current is None:return
        value=self.current
        value.update(status='closed',close_reason=reason,closed_utc=datetime.now(timezone.utc).isoformat(),
            episode=episode,outcome=outcome,end_screen_evidence=list(evidence),
            complete_start_to_end=bool(episode and episode.get('complete_start_to_end') and not value.get('capture_gaps')),
            winner_verified=bool(episode and episode.get('winner') in (1,2)))
        self.index.flush();os.fsync(self.index.fileno());self.index.close();self.index=None
        save(Path(value['folder'])/'manifest.json',value)
        self.current=None
        return value


def export_match(manifest_path,destination,run_config,*,reference_only=False):
    """Materialize an immutable closed match for replay, without a collector connection."""
    if reference_only:
        from .bot_replay_view import create_reference
        return create_reference(manifest_path,destination,run_config)
    from .bot_end_supplement import effective_manifest
    manifest_path=Path(manifest_path);manifest=effective_manifest(manifest_path)
    if manifest['status']!='closed':raise ValueError('Only closed match segments can be exported')
    source=Path(manifest['authoritative_agent_directory']);destination=Path(destination)
    slot=manifest['slot'];destination.mkdir(parents=True,exist_ok=False);target=destination/slot;target.mkdir()
    config=json.loads(json.dumps(run_config))
    for binding in config['agents']:binding['enabled']=binding['slot_id']==slot
    save(destination/'config.json',config)
    rows=[json.loads(s) for s in (manifest_path.parent/'index.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(rows)!=manifest['records'] or not rows:raise ValueError('Match index record count differs')
    sources={name:source/filename for name,filename in {
        'observations':'observations.jsonl.gz' if (source/'observations.jsonl.gz').exists() else 'observations.jsonl',
        'operations':'operations.jsonl','rewards':'rewards.jsonl','opponent_labels':'opponent-labels.jsonl',
        'utility_events':'utility-events.jsonl',**{ext:'frames.'+ext for ext in ('hks','hke','hkv','hkm')}}.items()}
    predecessor=None
    for name,path in sources.items():
        if name not in rows[0]['offsets']:continue
        if name=='observations':
            with open_text(path) as stream,gzip.open(target/'observations.jsonl.gz','xt',encoding='utf-8',compresslevel=3) as output:
                begin=rows[0]['offsets'][name][0]
                while stream.tell()<begin:
                    line=stream.readline()
                    if not line or stream.tell()>begin:raise ValueError('Invalid first observation boundary')
                    predecessor=line
                for row in rows:
                    begin,end=row['offsets'][name]
                    if stream.tell()!=begin:stream.seek(begin)
                    line=stream.readline()
                    if stream.tell()!=end or json.loads(line)['sequence']!=row['source_sequence']:
                        raise ValueError('Indexed observation range mismatch')
                    output.write(line)
        else:
            with open_binary(path) as stream,(target/path.name).open('xb') as output:
                previous=None
                for row in rows:
                    begin,end=row['offsets'][name]
                    if previous is not None and begin!=previous:raise ValueError('Noncontiguous indexed journal range')
                    stream.seek(begin);raw=stream.read(end-begin)
                    if len(raw)!=end-begin:raise ValueError('Truncated indexed journal')
                    output.write(raw);previous=end
            if name=='rewards' and manifest.get('outcome'):
                with (target/path.name).open('a',encoding='utf-8') as output:
                    output.write(json.dumps(manifest['outcome'],ensure_ascii=False)+'\n')
    (target/'reward-config.json').write_bytes((source/'reward-config.json').read_bytes())
    if predecessor is not None and manifest['first_run_row']>0:
        previous_op=None
        with open_text(source/'operations.jsonl') as stream:
            for _ in range(manifest['first_run_row']):previous_op=json.loads(next(stream))
        if previous_op and previous_op.get('learning_active',True):
            save(target/'reward-replay-seed.json',{'frame':json.loads(predecessor),
                'label':previous_op['label'],'dispatch':previous_op['dispatch']})
    save(destination/'match-source.json',manifest)
    return config
