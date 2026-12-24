"""Publish current-session hero metrics for either dashboard mode."""
import argparse,time
from pathlib import Path
from .pipeline_control import read
from .atomic_json import save

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--runtime',type=Path,required=True);a=p.parse_args()
 from .learning_metrics import scan_matches
 from .hero_dashboard import build
 a.output.mkdir(parents=True,exist_ok=True);cache={}
 initial=read(a.runtime);previous=initial.get('learning_metrics',{}).get('previous_output')
 baseline=[m for m in read(Path(previous)/'match-metrics.json').get('matches',[]) if m.get('status')=='closed'] if previous else []
 while not (a.output/'STOP_METRICS').exists():
  try:
   r=read(a.runtime);source=Path(r['control']['source']);cfg=read(source/'config.json')
   slots=['observer'] if cfg.get('observation_mode')=='spectator' else [b['slot_id'] for b in cfg.get('agents',[]) if b.get('enabled')]
   matches=[]
   for slot in slots:matches+=scan_matches(source,cache,state_directory=a.output/'state',slot=slot)
   cache={m['manifest']:m for m in matches}
   if matches:
    merged={m['manifest']:m for m in baseline+matches}
    save(a.output/'match-metrics.json',{'checked_unix_s':time.time(),'matches':list(merged.values()),'perspectives_kept_separate':True})
    build(a.runtime,Path(r['hero_dashboard']['output']),evaluate_neural=False)
   save(a.output/'metrics-worker-status.json',{'status':'updated','perspectives':len(matches),'checked_unix_s':time.time()})
  except Exception as exc:save(a.output/'metrics-worker-status.json',{'status':'error','error':str(exc),'checked_unix_s':time.time()})
  for _ in range(20):
   if (a.output/'STOP_METRICS').exists():return
   time.sleep(1)

if __name__=='__main__':main()
