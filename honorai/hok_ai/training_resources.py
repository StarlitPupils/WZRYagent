"""Yield training CPU and postpone new batches under current device/host pressure."""
import json
import os
from pathlib import Path
import time

ACTIVE_RUNTIME_POINTER=Path(__file__).resolve().parents[1]/'.runtime/current-bot-training.json'

def live_control_priority(runtime,now=None):
    """Defer new GPU training batches while verified live control uses CUDA."""
    now=time.time() if now is None else now;trial=runtime.get('neural_motion_trial') or {};control=runtime.get('control') or {}
    if not trial.get('enabled') or control.get('execute') is not True:return {'active':False,'slots':[]}
    try:
        status=json.loads((Path(trial['output'])/'status.json').read_text(encoding='utf-8'))
        if status.get('status')!='ready' or not 0<=now-status.get('checked_unix_s',0)<=5:return {'active':False,'slots':[]}
        slots=[]
        for path in Path(control['source']).glob('*/live-status.json'):
            if not 0<=now-path.stat().st_mtime<=8:continue
            value=json.loads(path.read_text(encoding='utf-8'))
            if (value.get('status')=='running' and type(value.get('game_time_s')) in (int,float) and value['game_time_s']>=0 and
                not value.get('game_paused') and value.get('hero_binding',{}).get('status')=='matched'):slots.append(path.parent.name)
        return {'active':bool(slots),'slots':sorted(slots)}
    except (OSError,ValueError,KeyError,TypeError):return {'active':False,'slots':[]}


def lower_training_priority():
    try:
        import psutil
        process=psutil.Process();previous=process.nice()
        process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else max(previous,5))
        return {'pid':process.pid,'before':int(previous),'after':int(process.nice()),'changed':True}
    except (ImportError,OSError) as exc:return {'changed':False,'error':str(exc)}


def resource_decision(available_bytes,gpu_free_bytes,signals,now):
    reasons=[]
    if available_bytes<2*1024**3:reasons.append('host_available_memory_below_2GiB')
    if gpu_free_bytes is not None and gpu_free_bytes<1024**3:reasons.append('gpu_free_memory_below_1GiB')
    for signal in signals:
        age=now-signal.get('unix_s',-float('inf'))
        if 0<=age<=90 and signal.get('suspected_hang') is True:reasons.append('recent_emulator_progress_failure')
    return {'ready':not reasons,'reasons':sorted(set(reasons)),'host_available_bytes':available_bytes,
        'gpu_free_bytes':gpu_free_bytes,'unix_s':now,'existing_training_samples_discarded':False}


def training_budget(source,device):
    import psutil
    signals=[];sources={Path(source).resolve()};active_runtime={}
    # A historical tail may train while control has moved to a new directory.
    # Its resource guard must also follow the currently running emulators.
    try:
        workspace=ACTIVE_RUNTIME_POINTER.parent.parent.resolve()
        if Path(source).resolve().is_relative_to(workspace):
            active_runtime=json.loads(ACTIVE_RUNTIME_POINTER.read_text(encoding='utf-8'))
            active=Path(active_runtime['control']['source']).resolve()
            if active.is_relative_to(workspace):sources.add(active)
    except (OSError,ValueError,KeyError,TypeError):pass
    for directory in sources:
        for path in directory.glob('*/emulator-health.json'):
            try:signals.append(json.loads(path.read_text(encoding='utf-8')))
            except (OSError,ValueError):continue
    gpu_free=None
    if device.type=='cuda':
        import torch
        gpu_free,_=torch.cuda.mem_get_info(device)
    now=time.time();result=resource_decision(psutil.virtual_memory().available,gpu_free,signals,now)
    priority=live_control_priority(active_runtime,now) if device.type=='cuda' else {'active':False,'slots':[]}
    result['live_control_priority']=priority
    if priority['active']:
        result['ready']=False;result['reasons'].append('live_neural_control_has_gpu_priority')
    return result
