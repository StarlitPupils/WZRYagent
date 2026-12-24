"""Retry the isolated worker after correcting an empty initial-checkpoint option."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import psutil
from hok_ai.atomic_json import save
from hok_ai.service_process import launch
path=ROOT/'.runtime/current-bot-training.json';runtime=json.loads(path.read_text(encoding='utf-8'));job=runtime['professional_shadow_training']
source=Path(job['dataset']);output=Path(job['output'])
if psutil.pid_exists(job['pid']):raise RuntimeError('Previous worker still exists; no duplicate launch')
config=json.loads((source/'config.json').read_text(encoding='utf-8'))
if 'initial_observation_candidate' in config:raise ValueError('Unexpected checkpoint option')
previous=json.loads((output/'worker-status.json').read_text(encoding='utf-8'))
if previous.get('status')!='error' or "Permission denied: '.'" not in previous.get('error',''):raise ValueError('Unexpected prior failure')
save(output/'initial-launch-failure.json',previous)
child=launch([str(ROOT/'.venv-gpu/Scripts/python.exe'),'-m','hok_ai.bot_observer_training','--source',str(source),
    '--output',str(output),'--device','cuda','--epochs','3','--once'],ROOT/'.runtime',output.name+'-retry',cwd=ROOT)
job.update(pid=child.pid,status='running_after_empty_seed_option_fix');runtime['training']['pid']=child.pid
save(path,runtime)
save(output/'worker-retry.json',{'reason':'Empty checkpoint string resolved to current directory; removed from curated config.',
    'pid':child.pid,'evidence_extraction_reused':True,'capture_restarted':False,'checked_unix_s':time.time()})
