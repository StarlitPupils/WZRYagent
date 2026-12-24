"""Read-only emulator incident collection; never opens the collector or sends input."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import threading
import time

from .bot_recording import save


def host_health():
    import psutil
    memory=psutil.virtual_memory();processes=[]
    for process in psutil.process_iter(['pid','name','memory_info','cpu_times','num_threads']):
        try:
            row=process.info;name=(row['name'] or '').lower()
            if name not in ('mumunxdevice.exe','mumunxmain.exe','python.exe','adb.exe'):continue
            info=row['memory_info'];cpu=row['cpu_times']
            if info is None or cpu is None:continue
            processes.append({'pid':row['pid'],'name':row['name'],'rss_bytes':info.rss,
                'private_bytes':getattr(info,'private',None),'cpu_seconds':cpu.user+cpu.system,
                'threads':row['num_threads']})
        except (psutil.Error,OSError):continue
    return {'unix_s':time.time(),'physical_total_bytes':memory.total,'physical_available_bytes':memory.available,
        'memory_used_percent':memory.percent,'logical_cpu_count':psutil.cpu_count(),'processes':processes,
        'windows':windows_hangs({r['pid'] for r in processes if r['name'].lower()=='mumunxdevice.exe'})}


def windows_hangs(pids):
    if os.name!='nt':return []
    import ctypes
    from ctypes import wintypes
    user=ctypes.WinDLL('user32',use_last_error=True);rows=[]
    callback_type=ctypes.WINFUNCTYPE(wintypes.BOOL,wintypes.HWND,wintypes.LPARAM)
    user.GetWindowThreadProcessId.argtypes=(wintypes.HWND,ctypes.POINTER(wintypes.DWORD))
    user.IsWindowVisible.argtypes=(wintypes.HWND,);user.IsHungAppWindow.argtypes=(wintypes.HWND,)
    def callback(window,_):
        pid=wintypes.DWORD();user.GetWindowThreadProcessId(window,ctypes.byref(pid))
        if pid.value in pids and user.IsWindowVisible(window):
            rows.append({'pid':pid.value,'window':hex(window),'hung':bool(user.IsHungAppWindow(window))})
        return True
    user.EnumWindows(callback_type(callback),0);return rows


class HealthTracker:
    def __init__(self,threshold_s=12):
        self.threshold=threshold_s;self.frame=None;self.clock=None;self.frame_changed=None;self.clock_changed=None
        self.failures=0;self.last_stage=None

    def observe(self,status,now):
        frames=status.get('frames');clock=status.get('game_time_s');state=status.get('status')
        if frames!=self.frame or self.frame_changed is None:self.frame_changed=now;self.frame=frames
        if clock!=self.clock or self.clock_changed is None:self.clock_changed=now;self.clock=clock
        failures=status.get('input_transport_failures',0);input_failed=failures>self.failures;self.failures=failures
        if state in ('completed','failed','stopped_by_file','disk_reserve_reached'):
            stage='controller_stopped'
        elif state=='waiting_for_collector':stage='capture_unavailable'
        elif state=='running' and status.get('game_paused') is not True and now-self.frame_changed>=self.threshold:
            stage='capture_or_controller_stalled'
        elif state=='running' and clock is not None and status.get('game_paused') is False and now-self.clock_changed>=self.threshold:
            stage='unpaused_match_clock_stalled'
        elif input_failed:stage='input_transport_error'
        else:stage='observing'
        changed=stage!=self.last_stage;self.last_stage=stage
        if state!='running' or status.get('game_paused') is True:
            self.clock_changed=now
        return {'stage':stage,'new_stage':changed,'request_probe':stage not in ('observing','controller_stopped'),
            'frame_unchanged_s':now-self.frame_changed,'clock_unchanged_s':now-self.clock_changed,
            'emulator_hang_confirmed':False}


class IncidentCollector:
    def __init__(self,adb,binding,output,source,*,cooldown_s=60,max_incidents=20):
        self.adb=str(adb);self.binding=binding;self.output=Path(output);self.source=Path(source)
        self.output.mkdir(parents=True,exist_ok=True);self.cooldown=cooldown_s;self.maximum=max_incidents
        self.last=-float('inf');self.count=len(list(self.output.glob('incident-*')));self.pending=False
        self.lock=threading.Lock();self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='emulator-diagnostic')
        self.last_result=None

    def request(self,reason):
        now=time.monotonic()
        with self.lock:
            if self.pending or self.count>=self.maximum or now-self.last<self.cooldown:return False
            self.pending=True;self.last=now;self.count+=1;number=self.count
        self.pool.submit(self._capture,number,dict(reason));return True

    def command(self,args,timeout=2):
        start=time.monotonic()
        result=subprocess.run([self.adb,'-s',self.binding['serial'],*args],capture_output=True,timeout=timeout,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        return {'returncode':result.returncode,'elapsed_s':time.monotonic()-start,
            'stdout':result.stdout.decode('utf-8',errors='replace')[-128000:],
            'stderr':result.stderr.decode('utf-8',errors='replace')[-4000:]}

    def _capture(self,number,reason):
        try:
            folder=self.output/f'incident-{number:04d}';folder.mkdir(exist_ok=False)
            report={'schema':'emulator-read-only-incident-v1','unix_s':time.time(),'reason':reason,
                'serial':self.binding['serial'],'vm_index':self.binding['vm_index'],'probes':{},
                'restart_performed':False,'input_sent':False,'collector_connection_opened':False}
            try:report['host']=host_health()
            except Exception as exc:report['host_error']=str(exc)
            probes=(('uptime',('shell','cat','/proc/uptime')),('game_pid',('shell','pidof','com.tencent.tmgp.sgame')),
                ('guest_memory',('shell','cat','/proc/meminfo')),('last_anr',('shell','dumpsys','activity','lastanr')),
                ('recent_logs',('logcat','-d','-b','system','-b','crash','-t','200')))
            for name,args in probes:
                try:report['probes'][name]=self.command(args)
                except (OSError,subprocess.TimeoutExpired) as exc:report['probes'][name]={'error':type(exc).__name__+': '+str(exc)}
            try:
                gpu=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu',
                    '--format=csv,noheader'],capture_output=True,timeout=3,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                report['gpu']=gpu.stdout.decode(errors='replace')[-4000:]
            except (OSError,subprocess.TimeoutExpired) as exc:report['gpu_error']=str(exc)
            logs=Path(self.adb).parent.parent/'vms'/f'MuMuPlayer-15.0-{self.binding["vm_index"]}'/'logs'
            for name in ('VBox.log','VBox.log.1','shell.log','shell.log.1'):
                path=logs/name
                try:
                    with path.open('rb') as stream:
                        stream.seek(max(0,path.stat().st_size-64000));(folder/name).write_bytes(stream.read(64000))
                except OSError:pass
            uptime=report['probes']['uptime'];adb_ok=uptime.get('returncode')==0 and bool(uptime.get('stdout','').strip())
            report['classification']='adb_responsive_in_incident' if adb_ok else 'adb_or_guest_unresponsive'
            # Even failed ADB is not proof of a host emulator deadlock.
            report['emulator_hang_confirmed']=False
            save(folder/'report.json',report)
            self.last_result={'unix_s':time.time(),'stage':reason['stage'],
                'suspected_hang':not adb_ok,'classification':report['classification'],'incident':str(folder.resolve()),
                'read_only':True}
        except Exception as exc:
            save(self.output/'diagnostic-error.json',{'error':f'{type(exc).__name__}: {exc}','unix_s':time.time()})
        finally:
            with self.lock:self.pending=False

    def close(self):self.pool.shutdown(wait=True)


def run_monitor(source,config,output,seconds):
    source=Path(source);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    bindings=[b for b in config['agents'] if b.get('enabled')]
    trackers={b['slot_id']:HealthTracker() for b in bindings}
    collectors={b['slot_id']:IncidentCollector(config['adb'],b,output/b['slot_id'],source/b['slot_id']) for b in bindings}
    started=time.monotonic();last_host=-float('inf')
    try:
        with (output/'health-samples.jsonl').open('x',encoding='utf-8') as journal:
            while time.monotonic()-started<seconds and not (output/'STOP_HEALTH').exists():
                states={}
                for b in bindings:
                    slot=b['slot_id'];path=source/slot/'live-status.json'
                    try:
                        status=json.loads(path.read_text(encoding='utf-8'));state=trackers[slot].observe(status,time.monotonic())
                        states[slot]={**state,'published_status':status['status'],'frames':status['frames'],
                            'game_time_s':status.get('game_time_s'),'published_age_s':time.time()-path.stat().st_mtime}
                        if state['request_probe']:collectors[slot].request(state)
                        prior=collectors[slot].last_result or {}
                        suspect=state['stage'] in ('capture_or_controller_stalled','unpaused_match_clock_stalled') or (
                            state['request_probe'] and prior.get('suspected_hang') is True)
                        save(source/slot/'emulator-health.json',{'unix_s':time.time(),'stage':state['stage'],
                            'suspected_hang':suspect,'read_only':True,'last_probe':prior})
                    except (OSError,ValueError) as exc:states[slot]={'error':str(exc)}
                save(output/'status.json',{'unix_s':time.time(),'read_only':True,'agents':states})
                if time.monotonic()-last_host>=15:
                    try:journal.write(json.dumps({'host':host_health(),'agents':states},ensure_ascii=False)+'\n');journal.flush()
                    except Exception as exc:save(output/'sample-error.json',{'error':str(exc)})
                    last_host=time.monotonic()
                time.sleep(3)
    finally:
        for collector in collectors.values():collector.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seconds',type=float,default=28800);args=parser.parse_args()
    if not 0<args.seconds<=86400:raise ValueError('Choose a finite bounded monitoring duration')
    run_monitor(args.source,json.loads(args.config.read_text(encoding='utf-8')),args.output,args.seconds)


if __name__=='__main__':main()
