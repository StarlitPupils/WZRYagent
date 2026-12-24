"""Frozen index references reuse authoritative bytes without exporting whole prefixes."""
from contextlib import contextmanager,ExitStack
import hashlib
import json
from pathlib import Path

from .bot_storage import open_binary,open_text


def preceding_json_line(path,boundary):
    """Read one predecessor with bounded backward reads, not a full run-prefix scan."""
    if type(boundary) is not int or boundary<0:raise ValueError('Invalid predecessor offset')
    if boundary==0:return None
    path=Path(path)
    if path.suffix=='.gz':
        previous=None
        with open_text(path) as stream:
            while stream.tell()<boundary:
                previous=stream.readline()
                if not previous or stream.tell()>boundary:raise ValueError('Invalid gzip predecessor boundary')
        return json.loads(previous)
    size=65536
    with open_binary(path) as stream:
        while True:
            begin=max(0,boundary-size);stream.seek(begin);raw=stream.read(boundary-begin)
            if len(raw)!=boundary-begin or not raw.endswith(b'\n'):raise ValueError('Predecessor offset is not a committed line boundary')
            newline=raw[:-1].rfind(b'\n')
            if newline>=0 or begin==0:return json.loads(raw[newline+1:].decode('utf-8'))
            size*=2


def create_reference(manifest_path,destination,run_config):
    from .bot_recording import save
    from .bot_end_supplement import effective_manifest
    path=Path(manifest_path);manifest=effective_manifest(path)
    if manifest['status']!='closed':raise ValueError('Only closed match segments can be referenced')
    source=Path(manifest['authoritative_agent_directory']);slot=manifest['slot'];destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=False);target=destination/slot;target.mkdir()
    config=json.loads(json.dumps(run_config))
    for binding in config['agents']:binding['enabled']=binding['slot_id']==slot
    save(destination/'config.json',config)
    raw=(path.parent/'index.jsonl').read_bytes();rows=[json.loads(s) for s in raw.splitlines()]
    if not rows or len(rows)!=manifest['records']:raise ValueError('Invalid frozen reference index')
    (target/'replay-index.jsonl').write_bytes(raw)
    save(target/'replay-reference.json',{'schema':'native-replay-reference-v1','source':str(source.resolve()),
        'index_sha256':hashlib.sha256(raw).hexdigest(),'records':len(rows),'outcome':manifest.get('outcome'),
        'requires_authoritative_source':True})
    (target/'reward-config.json').write_bytes((source/'reward-config.json').read_bytes())
    first=rows[0]
    # Recover exactly the original predecessor rather than inventing a fresh start.
    observation=source/('observations.jsonl.gz' if (source/'observations.jsonl.gz').exists() else 'observations.jsonl')
    previous=preceding_json_line(observation,first['offsets']['observations'][0])
    if previous and manifest['first_run_row']>0:
        op=preceding_json_line(source/'operations.jsonl',first['offsets']['operations'][0])
        if op and op.get('learning_active',True):save(target/'reward-replay-seed.json',{
            'frame':previous,'label':op['label'],'dispatch':op['dispatch']})
    save(destination/'match-source.json',manifest)
    return config


@contextmanager
def replay_journals(path,*,decoded_frames=False):
    path=Path(path);reference=path/'replay-reference.json'
    with ExitStack() as stack:
        if not reference.exists():
            journal=path/('observations.jsonl.gz' if (path/'observations.jsonl.gz').exists() else 'observations.jsonl')
            frames=stack.enter_context(open_text(journal));operations=stack.enter_context(open_text(path/'operations.jsonl'))
            rewards=stack.enter_context(open_text(path/'rewards.jsonl')) if (path/'rewards.jsonl').exists() or (path/'rewards.jsonl.zst').exists() else ()
            yield map(json.loads,frames) if decoded_frames else frames,operations,rewards;return
        value=json.loads(reference.read_text(encoding='utf-8'));raw=(path/'replay-index.jsonl').read_bytes()
        if value.get('schema')!='native-replay-reference-v1' or hashlib.sha256(raw).hexdigest()!=value['index_sha256']:
            raise ValueError('Frozen reference index integrity mismatch')
        rows=[json.loads(s) for s in raw.splitlines()]
        if len(rows)!=value['records']:raise ValueError('Frozen reference count mismatch')
        source=Path(value['source'])
        journal=source/('observations.jsonl.gz' if (source/'observations.jsonl.gz').exists() else 'observations.jsonl')
        frame_stream=stack.enter_context(open_text(journal))
        op_stream=stack.enter_context(open_binary(source/'operations.jsonl'))
        reward_stream=stack.enter_context(open_binary(source/'rewards.jsonl'))
        def lines(stream,key,text=False):
            for row in rows:
                start,end=row['offsets'][key];stream.seek(start)
                line=stream.readline() if text else stream.read(end-start).decode('utf-8')
                if stream.tell()!=end:raise ValueError('Reference range is truncated or changed')
                if key in ('observations','operations'):
                    decoded=json.loads(line);sequence=decoded['sequence'] if key=='observations' else decoded['label']['source_sequence']
                    if sequence!=row['source_sequence']:raise ValueError('Reference source sequence changed')
                yield decoded if key=='observations' and decoded_frames else line
            if key=='rewards' and value.get('outcome'):yield json.dumps(value['outcome'])+'\n'
        yield lines(frame_stream,'observations',True),lines(op_stream,'operations'),lines(reward_stream,'rewards')
