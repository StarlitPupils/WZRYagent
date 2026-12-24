"""Local dashboard lifecycle controller; imports no training or GPU libraries."""
import json,os,secrets,threading,time
from pathlib import Path
import psutil
from .atomic_json import save
from .service_process import launch

MODULES={'hok_ai.pipeline_metrics':'STOP_METRICS','hok_ai.bot_observer':'STOP_OBSERVER','hok_ai.wire_capture':'STOP_CAPTURE',
 'hok_ai.bot_match':'STOP_BOTS','hok_ai.bot_observer_training':'STOP_TRAINING',
 'hok_ai.bot_match_training':'STOP_TRAINING','hok_ai.hero_dashboard':'STOP_DASHBOARD_BUILD',
 'hok_ai.neural_shadow':'STOP_SHADOW','hok_ai.five_observer_shadow':'STOP_SHADOW',
 'hok_ai.live_motion_server':'STOP_NEURAL_INFERENCE','hok_ai.pipeline_session':'STOP_SESSION'}
SCRIPTS={'report-learning-metrics.py':'STOP_METRICS','prepare-professional-shadow-training.py':None,
 'train-motion-corrector.py':'STOP_TRAINING',
 'train-motion-corrector-cache.py':'STOP_TRAINING',
 'evaluate-observer-holdout.py':'STOP_EVALUATION','finalize-after-match-training.py':'STOP_FINALIZE'}

def read(p):
 try:return json.loads(Path(p).read_text('utf-8'))
 except (OSError,ValueError):return {}

def owned(root):
 result=[]
 for p in psutil.process_iter(['cmdline']):
  try:
   args=p.info['cmdline'] or [];module=next((m for m in MODULES if m in args),None)
   script=next((a for a in args if Path(a).name in SCRIPTS and Path(a).is_absolute() and Path(a).resolve().is_relative_to(root)),None)
   if (module or script) and Path(p.cwd()).resolve()==root:
    result.append((p,args,MODULES[module] if module else SCRIPTS[Path(script).name]))
  except (psutil.Error,OSError):pass
 return result

def option(args,name):
 return args[args.index(name)+1] if name in args and len(args)>args.index(name)+1 else None

def stop_workers(root):
 workers=owned(root);children=[];configs=[];before=0
 for p,args,marker in workers:
  try:
   before+=p.memory_info().rss
   children.extend(c for c in p.children(recursive=True) if c.pid!=os.getpid())
   cfg=read(option(args,'--config')) if option(args,'--config') else {}
   if cfg:configs.append(cfg)
   directory=option(args,'--output')
   path=(root/cfg.get('stop_file','runs/STOP_BOTS')) if marker=='STOP_BOTS' else Path(directory)/marker if directory and marker else None
   if path and path.resolve().is_relative_to(root):path.parent.mkdir(parents=True,exist_ok=True);path.write_text('Dashboard stop: flush records and release resources.\n',encoding='utf-8')
  except (OSError,psutil.Error):pass
 deadline=time.monotonic()+18
 while time.monotonic()<deadline and any(p.is_running() for p,_,_ in workers):time.sleep(.2)
 forced=[]
 for p,_,_ in workers:
  try:
   if p.is_running():p.terminate();forced.append(p.pid)
  except psutil.Error:pass
 psutil.wait_procs([p for p,_,_ in workers],timeout=4)
 for p in children:
  try:
   # Only descendants of verified project workers; never an ADB server or VM.
   args=p.cmdline();exe=Path(args[0]).name.lower() if args else ''
   if p.is_running() and (exe.startswith('python') or ('shell' in args and any('bot-pointer' in a or 'game-collector' in a for a in args))):p.terminate()
  except psutil.Error:pass
 # Native collectors run in Android, outside the host process tree.
 from .pipeline_session import stop_collectors
 guest=stop_collectors(configs)
 survivors=[p.pid for p,_,_ in owned(root)]
 return {'stopped_workers':len(workers),'forced_pids':forced,'surviving_workers':survivors,
         'released_host_rss_bytes':before,'guest_collectors':guest}

class PipelineControl:
 def __init__(self,root,runtime):
  self.root=Path(root).resolve();self.runtime=Path(runtime);self.path=self.root/'.runtime/web-pipeline-control.json'
  self.token=secrets.token_urlsafe(32);self.lock=threading.Lock();self.busy=False
 def status(self):
  value=read(self.path)
  value.update(token=self.token,busy=self.busy,checked_unix_s=time.time(),
   workers=[{'pid':p.pid,'module':next((a for a in args if a.startswith('hok_ai.')),Path(args[1]).name if len(args)>1 else 'worker')} for p,args,_ in owned(self.root)])
  if not value.get('state'):value['state']='existing_services' if value['workers'] else 'stopped'
  runtime=read(self.runtime);trial=runtime.get('neural_motion_trial') or {}
  statuses={}
  if value.get('mode')=='five_bot' and value.get('state')=='running':
   source=Path(runtime.get('control',{}).get('source',''))
   statuses={p.parent.name:read(p) for p in source.glob('*/live-status.json')}
   value['role_duties']={slot:{'assigned':status.get('role_duty',{}).get('assigned'),
       'fresh':0<=time.time()-(source/slot/'live-status.json').stat().st_mtime<=8,
       'task':status.get('role_duty',{}).get('task'),'reason':status.get('last_action_reason'),
       'position_health':status.get('position_health'),
       'task_counts':status.get('role_duty',{}).get('task_counts',{}),
       'game_time_s':status.get('game_time_s'),'status':status.get('status')} for slot,status in statuses.items()}
  if value.get('mode')=='five_bot' and value.get('state')=='running' and trial.get('enabled'):
   slots={k:v.get('neural_motion_trial',{}) for k,v in statuses.items()}
   # Each agent records post-guard dispatches; inference requests alone do not
   # count as model-controlled operations. Never mix an older checkpoint/run.
   live={k:s for k,s in slots.items() if s.get('checkpoint_sha256')==trial.get('checkpoint_sha256')}
   inference=read(Path(trial['output'])/'status.json')
   actual=sum(s.get('corrected_movement_dispatches',0) for s in live.values())
   value['neural_motion_trial']={'checkpoint_sha256':trial.get('checkpoint_sha256'),'slots':live,
     'inference_status':inference.get('status'),'requests':inference.get('requests',0),
     'corrected_movement_dispatches':actual,'experimental_user_authorized':True,'offline_promotion_gate_passed':False}
   value['message']=f"大网络移动修正试验 · 已向 GPU 请求 {inference.get('requests',0)} 次 · 实际下发修正 {actual} 次；施法仍由现有控制器负责"
   blocked={k:{'reason':v.get('last_action_reason'),'hero_binding':v.get('hero_binding')} for k,v in statuses.items()
     if v.get('game_time_s') is not None and v.get('hero_binding',{}).get('status')!='matched'}
   value['neural_motion_trial']['state_blocked_slots']=blocked
   if blocked:value['message']=f"{len(blocked)} 路局内坐标或英雄身份不可用，相关输入已拦截 · 大网络实际下发修正 {actual} 次"
  position_blocked={slot:row['position_health'] for slot,row in value.get('role_duties',{}).items()
      if row['fresh'] and (row.get('position_health') or {}).get('status')=='blocked_incomplete_positions'}
  if position_blocked:
   value['position_blocked_slots']=position_blocked
   value['message']=f"{len(position_blocked)} 路英雄坐标不完整：已暂停操作和在线学习，原始记录继续保存；坐标完整不代表绝对位置已核验"
  verification=runtime.get('position_guard_readiness') or {}
  if verification:
   value['coordinate_backend']={'last_live_backend_supported':verification.get('last_live_backend_supported'),
       'live_recheck_pending':verification.get('live_recheck_pending'),
       'report':verification.get('report'),'historical_audit':verification.get('historical_audit')}
   if value.get('state')=='stopped' and verification.get('live_recheck_pending'):
    value['message']=value.get('message','链路已停止')+' · 坐标读取仍待实机修复核验，不能视为已恢复'
  return value
 def request(self,action):
  if type(action) is not str or action not in ('spectator','five_bot','stop'):raise ValueError('未知控制操作')
  with self.lock:
   if self.busy:raise RuntimeError('正在切换链路，请等待当前操作结束')
   current=read(self.path)
   if action!='stop' and current.get('mode')==action and current.get('state')=='running' and owned(self.root):return self.status()
   self.busy=True
   save(self.path,{'state':'stopping' if action=='stop' else 'starting','mode':action,'message':'正在保存记录并切换链路','checked_unix_s':time.time()})
   threading.Thread(target=self.execute,args=(action,),daemon=True).start()
  return self.status()
 def execute(self,action):
  try:
   from .pipeline_session import preflight,templates
   runtime=read(self.runtime)
   if action!='stop':preflight(self.root,runtime,action)
   result=stop_workers(self.root)
   if result['surviving_workers']:raise RuntimeError('仍有工程进程未退出，拒绝重复启动')
   if action=='stop':
    save(self.path,{'state':'stopped','mode':None,'message':'链路已停止，保留网页与记录；再次启动将创建新记录段',**result,'checked_unix_s':time.time()})
    return
   session=self.root/'runs'/('web-'+action+'-'+time.strftime('%Y%m%d-%H%M%S'))
   cfg=self.root/'configs'/('web-'+action+'-'+time.strftime('%Y%m%d-%H%M%S')+'.json')
   config=templates(self.root,runtime,action);config['web_mode']=action;save(cfg,config)
   child=launch(['E:/miniconda/python.exe','-m','hok_ai.pipeline_session','--mode',action,'--config',str(cfg),'--output',str(session)],self.root/'.runtime',session.name,cwd=self.root)
   save(self.path,{'state':'running','mode':action,'pid':child.pid,'session':str(session),'message':'链路启动中，等待采集与对局核验','checked_unix_s':time.time()})
  except Exception as exc:
   save(self.path,{'state':'error','mode':action,'message':str(exc),'checked_unix_s':time.time()})
  finally:self.busy=False
