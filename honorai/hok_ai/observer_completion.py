"""Publish completed shadow training metadata without importing Torch or CUDA."""
import hashlib
import json
from pathlib import Path
import time
import psutil
from .atomic_json import save


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def reconcile_completed(root,pointer):
    root=Path(root).resolve();pointer=Path(pointer);runtime=read(pointer);training=runtime['training']
    output=Path(training['output']).resolve();pid=training.get('pid')
    if not output.is_relative_to(root/'runs'):raise ValueError('Workspace training output required')
    if pid and psutil.pid_exists(pid):return None
    path=output/'latest-training.json'
    if not path.exists():return None
    report=read(path)
    if report.get('status')!='trained_shadow_only' or report.get('controls_device') is not False:return None
    sha=report['checkpoint_sha256']
    if training.get('status')=='completed_scaled_observer_shadow_only' and training.get('checkpoint_sha256')==sha:
        return None
    checkpoint=output/'latest-candidate.pt';h=hashlib.sha256()
    with checkpoint.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    if h.hexdigest()!=sha:raise ValueError('Completed checkpoint hash mismatch')
    # Re-read after hashing so a newly published training job is never overwritten.
    fresh=read(pointer)
    if fresh['training'].get('pid')!=pid or Path(fresh['training']['output']).resolve()!=output:return None
    fresh['training'].update(pid=None,status='completed_scaled_observer_shadow_only',
        schema=report['schema'],architecture=report.get('architecture','legacy'),parameters=report['parameters'],
        samples=report['samples'],windows=report['windows'],checkpoint_sha256=sha,
        latest_candidate=str(checkpoint),latest_report=str(output/'PROGRESS.md'),
        latest_completed_output=str(output),
        latest_completed_batch=f"batch-{report['batch']:06d}",precision=report.get('precision','fp32'),
        controls_device=False,checked_unix_s=time.time())
    for name in ('professional_shadow_training',):
        section=fresh.get(name) or {}
        if section.get('output') and Path(section['output']).resolve()==output:
            section.update(status='completed_shadow_only',pid=None)
    progress_path=output/'training-progress-live.json'
    if progress_path.exists():
        progress=read(progress_path);progress.update(stage='completed_shadow_only',
            completed_unix_s=report['completed_unix_s']);save(progress_path,progress)
    iteration_path=root/'.runtime/neural-iteration.json'
    iteration=read(iteration_path) if iteration_path.exists() else {'schema':'native-neural-iteration-v1'}
    iteration['observer_teacher']={**iteration.get('observer_teacher',{}),
        'status':'trained_shadow_only','parameters':report['parameters'],'output':str(output),
        'architecture':report.get('architecture','legacy'),
        'independent_validation_available':bool(report['windows'].get('validation') or report['windows'].get('test')),
        'original_match_disjoint_verified':report.get('heldout_coverage_verified') is True}
    iteration['checked_unix_s']=time.time();save(iteration_path,iteration)
    fresh['neural_iteration']=iteration;save(pointer,fresh)
    return dict(output=str(output),checkpoint_sha256=sha,samples=report['samples'],windows=report['windows'])
