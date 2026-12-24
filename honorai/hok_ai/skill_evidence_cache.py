"""Reuse an exact committed prefix of derived evidence, never approximate labels.

Hash archived compressed bytes without decoding full JSON. A changed selection,
archive prefix, extraction implementation, state or event journal rejects reuse.
"""
import hashlib
import json
from pathlib import Path
import shutil
import time

from .atomic_json import save
from .bot_storage import HEADER, MAGIC

SCHEMA='native-skill-evidence-prefix-cache-v1'
FILES=('observed-skill-effects.jsonl','skill-effect-state.json')


def digest(path,limit=None):
    h=hashlib.sha256();remaining=limit
    with Path(path).open('rb') as stream:
        while remaining is None or remaining:
            block=stream.read(1024*1024 if remaining is None else min(1024*1024,remaining))
            if not block:
                if remaining:raise ValueError('Archive prefix truncated')
                break
            h.update(block)
            if remaining is not None:remaining-=len(block)
    return h.hexdigest()


def implementation_digest():
    root=Path(__file__).parent;h=hashlib.sha256()
    for name in ('skill_evidence_cache.py','bot_skill_effects.py','bot_observation.py',
                 'learning_metrics.py','spectator_observation.py','observation_views.py','bot_storage.py'):
        h.update(name.encode());h.update((root/name).read_bytes())
    return h.hexdigest()


def selected_rows(source):
    rows=[]
    for path in sorted((Path(source)/'observer/matches').glob('*/manifest.json')):
        manifest=json.loads(path.read_text(encoding='utf-8'));match=manifest.get('observer_match_id')
        if not match:continue
        lines=(path.parent/'index.jsonl').read_text(encoding='utf-8').splitlines()[:manifest['records']]
        if len(lines)!=manifest['records']:raise ValueError('Selection index truncated')
        rows.extend((json.loads(line),match) for line in lines)
    if any(b[0]['run_row']<=a[0]['run_row'] for a,b in zip(rows,rows[1:])):
        raise ValueError('Evidence rows must be strictly ordered')
    return rows


def selection_digest(rows):
    h=hashlib.sha256()
    for row,match in rows:
        h.update(json.dumps([match,row],sort_keys=True,separators=(',',':'),allow_nan=False).encode());h.update(b'\n')
    return h.hexdigest()


def archive_proof(source,rows):
    path=Path(source)/'observer/observations.jsonl.zst'
    logical_end=max(r['offsets']['observations'][1] for r,_ in rows)
    h=hashlib.sha256();end=None;raw_end=0;physical_end=len(MAGIC)
    with path.with_name(path.name+'.index.jsonl').open('rb') as index:
        for line in index:
            record=json.loads(line)
            if record['raw_start']!=raw_end or record['offset']!=physical_end:
                raise ValueError('Noncontiguous compressed block index')
            raw_end+=record['raw_bytes'];physical_end+=HEADER.size+record['compressed_bytes']
            h.update(line)
            if raw_end>=logical_end:end=physical_end;break
    if end is None:raise ValueError('Committed archive prefix unavailable')
    return dict(compressed_prefix_bytes=end,compressed_prefix_sha256=digest(path,end),
                compressed_index_prefix_sha256=h.hexdigest(),logical_selection_end=logical_end)


def seal_evidence(source,output):
    """Called after sequential extraction finishes and its tracker is committed."""
    output=Path(output);rows=selected_rows(source)
    if not rows:return None
    state=json.loads((output/'skill-effect-state.json').read_text(encoding='utf-8'))
    if state['last_run_row']!=rows[-1][0]['run_row']:raise ValueError('Evidence frontier differs from selection')
    proof=dict(schema=SCHEMA,implementation_sha256=implementation_digest(),
        source=str(Path(source).resolve()),selected_frames=len(rows),selection_sha256=selection_digest(rows),
        last_run_row=state['last_run_row'],archive=archive_proof(source,rows),
        files_sha256={name:digest(output/name) for name in FILES},sealed_unix_s=time.time())
    save(output/'skill-evidence-provenance.json',proof)
    return proof


def seed_evidence(previous_output,source,output):
    """Return a rejection reason without changing output if proof is absent/bad."""
    previous_output=Path(previous_output);output=Path(output);began=time.perf_counter()
    try:
        if any((output/name).exists() for name in (*FILES,'skill-evidence-provenance.json')):
            raise ValueError('Destination evidence already exists')
        proof=json.loads((previous_output/'skill-evidence-provenance.json').read_text(encoding='utf-8'))
        if proof['schema']!=SCHEMA or proof['implementation_sha256']!=implementation_digest():
            raise ValueError('Extraction implementation changed')
        rows=selected_rows(source);count=proof['selected_frames']
        if not isinstance(count,int) or not 0<count<=len(rows):raise ValueError('Selected prefix absent')
        prefix=rows[:count]
        if selection_digest(prefix)!=proof['selection_sha256']:raise ValueError('Selected prefix changed')
        if prefix[-1][0]['run_row']!=proof['last_run_row']:raise ValueError('Evidence frontier changed')
        state=json.loads((previous_output/'skill-effect-state.json').read_text(encoding='utf-8'))
        if state['last_run_row']!=proof['last_run_row']:raise ValueError('Tracker frontier changed')
        if any(digest(previous_output/name)!=proof['files_sha256'][name] for name in FILES):
            raise ValueError('Derived evidence changed')
        if archive_proof(source,prefix)!=proof['archive']:raise ValueError('Archived prefix changed')
    except (OSError,ValueError,KeyError,TypeError) as exc:
        return dict(reused=False,reason=str(exc),reused_frames=0)
    # Copy small derived files, never hardlink mutable extraction state.
    output.mkdir(parents=True,exist_ok=True)
    try:
        for name in FILES:
            with (previous_output/name).open('rb') as reader,(output/name).open('xb') as writer:
                shutil.copyfileobj(reader,writer)
            if digest(output/name)!=proof['files_sha256'][name]:raise ValueError('Evidence changed during copy')
    except Exception:
        # These two destination files were exclusively created above.
        for name in FILES:(output/name).unlink(missing_ok=True)
        raise
    result=dict(reused=True,reused_frames=count,new_frames=len(rows)-count,
        source_output=str(previous_output.resolve()),verified_archive_prefix_sha256=proof['archive']['compressed_prefix_sha256'],
        prefix_validation_seconds=time.perf_counter()-began,labels_changed=False)
    save(output/'skill-evidence-provenance.json',{**proof,'source':str(Path(source).resolve())})
    save(output/'skill-evidence-reuse.json',result)
    return result
