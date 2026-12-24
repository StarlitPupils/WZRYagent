"""Supervise one explicitly selected dashboard pipeline. Never launch a VM/lobby."""
import argparse,json,subprocess,time,sys,hashlib,os,re
from pathlib import Path
from .atomic_json import save
from .service_process import launch
from .pipeline_control import read

ROOT=Path(__file__).resolve().parents[1]
def command(config,binding,*args):
 p=subprocess.run([config['adb'],'-s',binding['serial'],*args],capture_output=True,timeout=5,
                  creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
 if p.returncode:raise RuntimeError(p.stderr.decode('utf-8','replace').strip() or 'ADB 命令失败')
 return p.stdout.decode('utf-8','replace').strip()

def templates(root,runtime,mode):
 return read(root/'.runtime/web-spectator-template.json') if mode=='spectator' else read(root/'configs/bot_five_role_latency_ready_20261021.json')

def session_message(mode,cfg):
 if mode=='five_bot' and (cfg.get('neural_motion_trial') or {}).get('enabled'):return '五实例大网络移动修正试验已接入；等待开局、英雄匹配和坐标核验'
 if mode=='five_bot':return '五实例规则控制与大网络旁路预测；等待英雄匹配和数据核验' if cfg.get('five_observer_shadow',{}).get('enabled') else '五实例链路已启动；等待开局、英雄匹配和数据核验后接管'
 from .observer_selection import optimizer_intake
 if not optimizer_intake(cfg):return '观战只读采集；本批保留作独立评估，不更新模型权重'
 return '观战只读采集；合格片段自动进入 GPU 训练'

def preflight(root,runtime,mode):
 from .mumu import MuMuClient
 cfg=templates(root,runtime,mode)
 if not cfg:raise RuntimeError('对应模式配置缺失')
 bindings=[cfg['observer_binding']] if mode=='spectator' else [a for a in cfg['agents'] if a.get('enabled')]
 if mode=='five_bot' and (len(bindings)!=5 or {a['role_id'] for a in bindings}!=set(range(5))):raise RuntimeError('五个英雄实例配置不完整')
 if mode=='five_bot':frozen_observer_spec(root,cfg);neural_trial_spec(root,cfg)
 manager=MuMuClient(Path(cfg['adb']).resolve().parents[1],timeout=4)
 for binding in bindings:
  try:
   instance=manager.instance(binding['vm_index'])
   if instance.serial!=binding['serial']:raise ValueError('ADB 端口已变化')
   manager.run(manager.adb,'connect',instance.serial)
   pid=command(cfg,binding,'shell','pidof','com.tencent.tmgp.sgame')
   if not pid.isdigit():raise ValueError('游戏未运行')
   version=command(cfg,binding,'shell','dumpsys package com.tencent.tmgp.sgame | toybox grep versionName')
   if 'versionName=12.1.1.1' not in version:raise ValueError('游戏版本与已验证采集器不符')
  except Exception as exc:raise RuntimeError(f"实例 {binding['vm_index']} 未就绪：{exc}；请先自行打开模拟器并登录游戏") from exc
 return cfg

def frozen_observer_spec(root,cfg):
 settings=cfg.get('five_observer_shadow') or {}
 if not settings.get('enabled'):return None
 if settings.get('mode')!='forecast_only' or settings.get('controls_device') is not False:raise ValueError('Five observer integration is forecast-only')
 from .five_neural_preparation import prepare
 proof=prepare(root,cfg,settings['checkpoint'],[])
 if proof['checkpoint_sha256']!=settings.get('checkpoint_sha256'):raise ValueError('Pinned five observer checkpoint differs')
 return proof

def neural_trial_spec(root,cfg):
 settings=cfg.get('neural_motion_trial') or {}
 if not settings.get('enabled'):return None
 from .live_motion_advice import validate_trial
 from .five_neural_preparation import prepare
 validate_trial(settings)
 if cfg.get('five_observer_shadow',{}).get('enabled'):raise ValueError('Actual trial and disk shadow cannot allocate duplicate model copies')
 proof=prepare(root,cfg,settings['checkpoint'],[])
 if proof['checkpoint_sha256']!=settings['checkpoint_sha256']:raise ValueError('Pinned neural trial checkpoint differs')
 return proof

def five_training_ready(source,runtime):
 from .training_resources import live_control_priority
 if live_control_priority(runtime)['active']:return False
 return any(read(p).get('status')=='closed' for p in Path(source).glob('*/matches/*/manifest.json'))

def stop_collectors(configs):
 results=[];seen=set()
 for cfg in configs:
  for b in ([cfg['observer_binding']] if 'observer_binding' in cfg else cfg.get('agents',[])):
   directory=b.get('collector_directory','');key=(b.get('serial'),directory)
   if key in seen or not re.fullmatch('/data/local/tmp/game-collector-[A-Za-z0-9_-]+',directory):continue
   seen.add(key)
   try:
    lines=command(cfg,b,'shell','ps -A -o PID,ARGS').splitlines();stopped=[];candidates={}
    for line in lines:
     parts=line.split(maxsplit=1)
     if len(parts)!=2 or not parts[0].isdigit() or parts[1].split()[0].rsplit('/',1)[-1]!='game-collector-x86_64':continue
     pid=int(parts[0]);exe=command(cfg,b,'shell','readlink',f'/proc/{pid}/exe')
     if exe!=directory+'/game-collector-x86_64':continue
     args=command(cfg,b,'shell','cat',f'/proc/{pid}/cmdline').split('\x00')
     if '--port' not in args or args[args.index('--port')+1]!=str(cfg.get('collector_recovery',{}).get('guest_port',18768)):continue
     stat=command(cfg,b,'shell','cat',f'/proc/{pid}/stat');tail=stat[stat.rfind(')')+2:].split()
     candidates[pid]={'parent':int(tail[1]),'generation':int(tail[19]),'args':args}
    # Forked parallel readers share argv/exe. Stop their verified parent once.
    for pid,record in candidates.items():
     if record['parent'] in candidates:continue
     stat=command(cfg,b,'shell','cat',f'/proc/{pid}/stat');tail=stat[stat.rfind(')')+2:].split()
     if int(tail[19])!=record['generation'] or command(cfg,b,'shell','readlink',f'/proc/{pid}/exe')!=directory+'/game-collector-x86_64' or command(cfg,b,'shell','cat',f'/proc/{pid}/cmdline').split('\x00')!=record['args']:
      raise RuntimeError('Collector ownership changed; no stop sent')
     command(cfg,b,'shell','kill','-15',str(pid));stopped.append(pid)
    results.append({'serial':b['serial'],'stopped_pids':stopped})
   except Exception as exc:results.append({'serial':b['serial'],'status':'device_unavailable','detail':str(exc)})
 return results

def configure_collectors(cfg,spectator_template):
 settings=spectator_template['collector_recovery']
 binary=(ROOT/settings.get('local_binary','dist/game-collector-parallel-20261022/game-collector-x86_64')).resolve()
 if not binary.is_relative_to((ROOT/'dist').resolve()) or binary.name!='game-collector-x86_64':raise ValueError('Invalid workspace collector binary')
 digest=hashlib.sha256(binary.read_bytes()).hexdigest()
 if digest!=spectator_template['collector_recovery']['binary_sha256']:raise RuntimeError('本地采集器哈希不匹配')
 bindings=[cfg['observer_binding']] if cfg.get('observation_mode')=='spectator' else cfg['agents']
 directory=spectator_template['observer_binding']['collector_directory']
 if not re.fullmatch('/data/local/tmp/game-collector-[A-Za-z0-9_-]+',directory):raise ValueError('Invalid collector directory')
 launcher=ROOT/'native/run-game-collector.sh' if settings.get('local_binary') else ROOT/'runs/stagnation-end-fix-20261022/run-game-collector.sh'
 for b in bindings:
  b['collector_directory']=directory
  command(cfg,b,'shell','mkdir','-p',b['collector_directory'])
  command(cfg,b,'push',str(binary),b['collector_directory']+'/game-collector-x86_64')
  command(cfg,b,'push',str(launcher),b['collector_directory']+'/run-game-collector.sh')
  command(cfg,b,'shell','chmod','755',b['collector_directory']+'/game-collector-x86_64',b['collector_directory']+'/run-game-collector.sh')
 cfg['collector_recovery']={'enabled':True,'guest_port':18768,'binary_sha256':digest}
 if settings.get('local_binary'):cfg['collector_recovery']['local_binary']=settings['local_binary']
 cfg['mechanics_version']=11
 cfg['core_effects_version']=spectator_template.get('core_effects_version',5)

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['spectator','five_bot'],required=True)
 p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=True);pointer=ROOT/'.runtime/current-bot-training.json';statepath=ROOT/'.runtime/web-pipeline-control.json'
 children=[];mode=a.mode;cfg=read(a.config);source=a.output/'capture';training=a.output/'training';stop=a.output/'STOP_SESSION'
 try:
  template=read(ROOT/'.runtime/web-spectator-template.json')
  if mode=='spectator':
   cfg.update(observation_mode='spectator',execute_control=False,wire_capture_source=str(a.output/'wire'),capture_hz=40,
              spectator_training_group=str(source.resolve()))
   from .spectator_partitions import reserve_capture
   if cfg.get('spectator_continuation'):
    from .observer_continuation import continuation_partition
    cfg['spectator_partition_reservation']=continuation_partition(ROOT,cfg['spectator_continuation'])
    cfg['spectator_training_group']=cfg['spectator_partition_reservation']['group']
   else:cfg['spectator_partition_reservation']=reserve_capture(ROOT,source)
   for k in ('wire_capture_start_index_offset','wire_capture_start_run_row','resume_observed_match'):cfg.pop(k,None)
  else:
   cfg['stop_file']=str(a.output/'STOP_BOTS');cfg['agent_execution']='process';cfg['bot_match_confirmed']=True
   cfg['team_training']['enabled']=True
   if (cfg.get('neural_motion_trial') or {}).get('enabled'):
    cfg['neural_motion_trial']['run_id']=a.output.name
    neural_trial_spec(ROOT,cfg)
  configure_collectors(cfg,template);save(a.config,cfg)
  def start(module,args,label):
   child=launch([str(ROOT/'.venv-gpu/Scripts/python.exe') if module in ('hok_ai.bot_match_training','hok_ai.five_observer_shadow','hok_ai.live_motion_server') else 'E:/miniconda/python.exe','-m',module,*args],a.output,label,cwd=ROOT);children.append(child);return child
  if mode=='five_bot' and (cfg.get('neural_motion_trial') or {}).get('enabled'):
   neural_output=a.output/'live-motion-inference'
   inference=start('hok_ai.live_motion_server',['--config',str(a.config),'--output',str(neural_output)],'live-neural-inference')
   deadline=time.monotonic()+45
   while read(neural_output/'status.json').get('status')!='ready':
    if inference.poll() is not None:raise RuntimeError('大网络推理服务启动失败，请查看会话日志')
    if time.monotonic()>deadline:raise TimeoutError('大网络 CUDA 预热超时，未启动控制器')
    time.sleep(.1)
   r=read(pointer);r['neural_motion_trial']={'pid':inference.pid,'output':str(neural_output),
      **cfg['neural_motion_trial'],'actual_action_scope':'bounded_enemy_motion_movement_only',
      'deployment_status':'ready_waiting_for_verified_match','actual_dispatch_count_verified':False,'shared_model_copies':1}
   r['five_observer_shadow']={'enabled':False,'status':'replaced_by_synchronous_motion_trial'};save(pointer,r)
  if mode=='spectator':
   capture=start('hok_ai.wire_capture',['--config',str(a.config),'--output',cfg['wire_capture_source']],'raw')
   observer=start('hok_ai.bot_observer',['--config',str(a.config),'--output',str(source)],'analysis')
  else:
   observer=start('hok_ai.bot_match',['--config',str(a.config),'--output',str(source),'--seconds','86400','--execute'],'five-accounts')
   capture=observer
  deadline=time.monotonic()+15
  while not (source/'config.json').exists():
   if observer.poll() is not None:raise RuntimeError('采集控制进程启动失败，查看会话日志')
   if time.monotonic()>deadline:raise TimeoutError('采集目录初始化超时')
   time.sleep(.1)
  r=read(pointer);r['control']={'pid':observer.pid,'source':str(source),'config':str(a.config),'execute':mode=='five_bot'}
  r['observation'].update(pid=observer.pid,source=str(source))
  if mode=='spectator':r['high_rate_acquisition'].update(pid=capture.pid,source=cfg['wire_capture_source'],target_hz=40,transport='BND9' if cfg.get('core_effects_version',5)==12 else 'BND8')
  else:r['high_rate_acquisition']={}
  r['web_active_session']={'mode':mode,'output':str(a.output),'pid':os.getpid()};save(pointer,r)
  trainer=None
  if mode=='five_bot':
   # Frozen inference weights cannot use the candidate's updates mid-match.
   # Keep lightweight online learning/capture active and avoid loading a second
   # Torch/CUDA process until a closed match can actually be trained.
   training.mkdir()
   r=read(pointer);r['training'].update(pid=None,source=str(source),output=str(training),status='waiting_for_closed_match',module='hok_ai.bot_match_training');save(pointer,r)
  metrics=a.output/'metrics';metrics.mkdir()
  r=read(pointer);r['learning_metrics'].update(previous_output=r['learning_metrics'].get('output'),output=str(metrics));save(pointer,r)
  sidecar=start('hok_ai.pipeline_metrics',['--runtime',str(pointer),'--output',str(metrics)],'metrics')
  r=read(pointer);r['learning_metrics']['pid']=sidecar.pid
  if mode=='spectator':r['control_status_paths']={'observer':str(source/'observer/live-status.json'),
      'acquisition':str(a.output/'wire/live-status.json')}
  save(pointer,r)
  if mode=='five_bot':
   observer_proof=frozen_observer_spec(ROOT,cfg)
   if observer_proof:
    shadow_output=a.output/'large-observer-shadow'
    large=start('hok_ai.five_observer_shadow',['--source',str(source),'--checkpoint',observer_proof['checkpoint'],'--output',str(shadow_output),'--device','cuda'],'large-observer-shadow')
    r=read(pointer);r['five_observer_shadow']={'pid':large.pid,'source':str(source),'output':str(shadow_output),
     'checkpoint':observer_proof['checkpoint'],'checkpoint_sha256':observer_proof['checkpoint_sha256'],
     'controls_device':False,'actual_actions_use_this_network':False,'shared_model_copies':1};save(pointer,r)
  processed=set();preparer=None
  while not stop.exists():
   if any(c.poll() is not None for c in children):raise RuntimeError('某个链路进程已退出，请检查会话日志')
   if mode=='five_bot' and trainer is None and five_training_ready(source,read(pointer)):
    trainer=start('hok_ai.bot_match_training',['--source',str(source),'--output',str(training),'--device','cuda','--epochs','20','--recurrent-every','3'],'gpu')
    r=read(pointer);r['training'].update(pid=trainer.pid,status='five_role_gpu_training');save(pointer,r)
   # Observer mode trains only closed, three-audit-passed segments via the existing curated pipeline.
   import psutil
   completion_failed=False
   if mode=='spectator':
    from .observer_completion import reconcile_completed
    try:reconcile_completed(ROOT,pointer)
    except (OSError,ValueError,KeyError,TypeError) as exc:
     completion_failed=True
     save(a.output/'training-completion-error.json',{'error':str(exc),'checked_unix_s':time.time()})
   training_pid=read(pointer).get('training',{}).get('pid')
   gpu_busy=bool(training_pid and psutil.pid_exists(training_pid))
   if mode=='spectator' and not completion_failed and not gpu_busy and (preparer is None or preparer.poll() is not None):
    from .observer_selection import ready_segments
    selected,pending=ready_segments(source);ready=[str(path) for path,_ in selected]
    if pending:save(a.output/'training-selection-pending.json',{'items':pending,'capture_continues':True,'checked_unix_s':time.time()})
    fresh=set(ready)-processed
    if fresh:
     from .observer_selection import optimizer_intake
     if not optimizer_intake(cfg):
      save(a.output/'heldout-segments-ready.json',{'status':'evaluation_only','manifests':sorted(ready),
          'partition':cfg['spectator_partition_reservation']['partition'],'optimizer_updates_allowed':False,
          'capture_continues':True,'checked_unix_s':time.time()})
      processed.update(fresh);fresh=set()
    if fresh:
     r=read(pointer);args=['E:/miniconda/python.exe',str(ROOT/'scripts/prepare-professional-shadow-training.py'),'--source',str(source),'--epochs','6']
     seed=Path(r['training']['output'])/'latest-candidate.pt'
     if seed.is_file():args+=['--initial-checkpoint',str(seed)]
     preparer=launch(args,a.output,'curated-preparation',cwd=ROOT);processed.update(fresh)
   value=read(statepath)
   if value.get('state')!='stopping':
    value.update(state='running',mode=mode,message=session_message(mode,cfg),session=str(a.output),checked_unix_s=time.time());save(statepath,value)
   time.sleep(2)
 except Exception as exc:
  save(statepath,{'state':'error','mode':mode,'message':str(exc),'session':str(a.output),'checked_unix_s':time.time()})
 finally:
  # Close journals and release held pointers before any bounded fallback termination.
  for marker in [source/'STOP_OBSERVER',a.output/'wire/STOP_CAPTURE',a.output/'STOP_BOTS',training/'STOP_TRAINING',a.output/'metrics/STOP_METRICS',a.output/'large-observer-shadow/STOP_SHADOW',a.output/'live-motion-inference/STOP_NEURAL_INFERENCE']:
   if marker.parent.exists():marker.write_text('Session stopping\n',encoding='utf-8')
  until=time.monotonic()+10
  while time.monotonic()<until and any(c.poll() is None for c in children):time.sleep(.2)
  for child in children:
   if child.poll() is None:
    import psutil
    try:
     proc=psutil.Process(child.pid)
     for descendant in proc.children(recursive=True):descendant.terminate()
     proc.terminate()
    except psutil.Error:pass

if __name__=='__main__':main()
