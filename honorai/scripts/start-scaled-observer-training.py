"""Launch an isolated larger candidate from an already audited rehearsal dataset."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.service_process import launch
from hok_ai.pipeline_control import owned


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--architecture',choices=('interaction-medium','interaction-large'),default='interaction-large')
    p.add_argument('--epochs',type=int,default=6);p.add_argument('--precision',choices=('fp32','bf16'),default='bf16')
    a=p.parse_args();a.source=a.source.resolve();a.cache=a.cache.resolve()
    if not 1<=a.epochs<=20:raise ValueError('Bounded 1..20 epoch launch required')
    if not a.source.is_relative_to(ROOT/'runs') or not a.cache.is_relative_to(ROOT/'runs'):
        raise ValueError('Workspace run paths required')
    if any(any(token in argv for token in ('hok_ai.bot_observer_training','hok_ai.bot_match_training')) for _,argv,_ in owned(ROOT)):
        raise RuntimeError('Another GPU trainer owns the pipeline')
    evidence=json.loads((a.source/'selection-evidence.json').read_text(encoding='utf-8'))
    if (evidence.get('schema')!='audited-observer-shadow-rehearsal-v1' or
            evidence.get('promotion_to_controller_allowed') is not False or
            evidence.get('raw_input_request_labels_enabled') is not False):
        raise ValueError('Audited read-only rehearsal evidence required')
    proof=evidence['sources_sha256']
    if any(digest(path)!=sha for path,sha in proof.items()):raise ValueError('Original audited material changed')
    cache_report=json.loads((a.cache/'latest-training.json').read_text(encoding='utf-8'))
    if not cache_report.get('loaded_observation_sources') or Path(cache_report['loaded_observation_sources'][0]['source']).resolve()!=a.source:
        raise ValueError('Derived evidence cache belongs to a different dataset')
    out=ROOT/'runs'/('observer-'+a.architecture+'-'+datetime.now().strftime('%Y%m%d-%H%M%S'))
    out.mkdir(exist_ok=False)
    for name in ('skill-effect-state.json','observed-skill-effects.jsonl'):shutil.copy2(a.cache/name,out/name)
    options=dict(architecture=a.architecture,precision=a.precision,batch_size=128,
                 epochs_per_batch=a.epochs,validation_patience=3)
    save(out/'training-options.json',options)
    proof.update({str(a.source/'config.json'):digest(a.source/'config.json'),
                  str(a.source/'selection-evidence.json'):digest(a.source/'selection-evidence.json')})
    launch_evidence=dict(schema='scaled-observer-experiment-v1',source=str(a.source),output=str(out),
        status='prepared',source_sha256=proof,options=options,initialization='new_architecture_cold_start',
        independent_validation_available=False,actual_input_request_labels_enabled=False,
        promotion_to_controller_allowed=False,controls_device=False,checked_unix_s=time.time())
    save(out/'experiment.json',launch_evidence)
    child=launch([str(ROOT/'.venv-gpu/Scripts/python.exe'),'-m','hok_ai.bot_observer_training',
                  '--source',str(a.source),'--output',str(out),'--device','cuda','--epochs',str(a.epochs),'--once'],
                  ROOT/'.runtime',out.name,cwd=ROOT)
    launch_evidence.update(pid=child.pid,status='training_shadow_only');save(out/'experiment.json',launch_evidence)
    pointer=ROOT/'.runtime/current-bot-training.json';runtime=json.loads(pointer.read_text(encoding='utf-8'))
    runtime['training_before_scaling']=runtime['training'].copy()
    runtime['model_scaling']=launch_evidence
    runtime['training'].update(pid=child.pid,source=str(a.source),output=str(out),architecture=a.architecture,
        status='scaled_observer_gpu_training',schema='native-observer-temporal-policy-v4',
        latest_candidate=str(out/'latest-candidate.pt'),latest_report=None,parameters=None,
        module='hok_ai.bot_observer_training',controls_device=False)
    save(pointer,runtime)
    print(json.dumps(dict(pid=child.pid,output=str(out),options=options),ensure_ascii=False))


if __name__=='__main__':main()
