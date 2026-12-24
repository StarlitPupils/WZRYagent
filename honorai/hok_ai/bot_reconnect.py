"""Reconnect capture and restore a missing, verified collector without game UI actions."""
import json
from pathlib import Path
import re
import subprocess
import time
from .mumu import MuMuClient


class ReconnectingClient:
    def __init__(self,factory):self.factory=factory;self.owner=None;self.client=None
    def __enter__(self):return self
    def close(self):
        owner=self.owner;self.owner=None;self.client=None
        if owner is not None:owner.__exit__(None,None,None)
    def __exit__(self,*args):self.close()
    def pull_with_core(self,*args,**kwargs):
        try:
            if self.client is None:
                self.owner=self.factory();self.client=self.owner.__enter__()
            return self.client.pull_with_core(*args,**kwargs)
        except Exception:
            try:self.close()
            except Exception:pass
            raise


class CollectorRecovery:
    def __init__(self,config,binding,output):
        self.config=config;self.binding=binding;self.output=Path(output);self.last_attempt=-float('inf')
        self.settings=config.get('collector_recovery') or {}
    def command(self,*parts,allow_failure=False):
        command=[self.config['adb'],'-s',self.binding['serial'],*map(str,parts)]
        result=subprocess.run(command,capture_output=True,timeout=3,
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode and not allow_failure:raise RuntimeError('ADB collector recovery command failed')
        return result.stdout.decode('utf-8',errors='replace').strip()
    def forward(self,port):
        local='tcp:'+str(self.binding['port']);remote='tcp:'+str(port)
        rows=[line.split() for line in self.command('forward','--list').splitlines() if line.strip()]
        for row in rows:
            if len(row)==3 and row[1]==local:
                if row==[self.binding['serial'],local,remote]:return
                raise RuntimeError('Collector host port belongs to another binding')
        self.command('forward','--no-rebind',local,remote)

    def reconnect_adb(self):
        index=self.binding.get('vm_index')
        if type(index) is not int or index<0:return {'status':'adb_endpoint_cannot_be_verified'}
        manager=MuMuClient(Path(self.config['adb']).resolve().parents[1],timeout=3)
        instance=manager.instance(index)
        if not instance.process_started or instance.serial!=self.binding['serial']:
            return {'status':'adb_endpoint_differs_do_not_connect'}
        manager.run(manager.adb,'connect',instance.serial)
        return {'status':'verified_local_adb_reconnected','serial':instance.serial,'vm_index':index}
    def ensure(self):
        if not self.settings.get('enabled'):return {'status':'automatic_collector_restore_disabled'}
        if time.monotonic()-self.last_attempt<10:return {'status':'collector_restore_backoff'}
        self.last_attempt=time.monotonic()
        directory=self.binding.get('collector_directory','')
        digest=self.settings.get('binary_sha256','')
        if not re.fullmatch(r'/data/local/tmp/[A-Za-z0-9_-]+',directory) or not re.fullmatch('[a-f0-9]{64}',digest):
            return {'status':'collector_restore_configuration_missing'}
        try:
            pid=self.command('shell','pidof','com.tencent.tmgp.sgame',allow_failure=True)
            if not pid:
                if self.command('get-state',allow_failure=True)!='device':return self.reconnect_adb()
                return {'status':'waiting_for_game_process'}
            tcp=self.command('shell','cat','/proc/net/tcp','/proc/net/tcp6')
            port=int(self.settings.get('guest_port',18768))
            if not 1024<=port<=65535:raise ValueError('Invalid guest collector port')
            listening=any(line.split()[1].endswith(f':{port:04X}') and line.split()[3]=='0A'
                          for line in tcp.splitlines() if len(line.split())>=4)
            if listening:
                self.forward(port)
                return {'status':'existing_listener_forward_restored','game_pid':pid}
            processes=self.command('shell','ps','-A','-o','PID,ARGS')
            if any('game-collector' in line for line in processes.splitlines()):
                return {'status':'existing_collector_not_restarted','game_pid':pid}
            if self.command('shell','id','-u')!='0':
                self.command('root')
                return {'status':'waiting_for_root_adb_restart','game_pid':pid}
            actual=self.command('shell','sha256sum',directory+'/game-collector-x86_64').split()[0]
            if actual!=digest:return {'status':'collector_binary_differs_do_not_start'}
            self.forward(port)
            log=self.output/'collector-recovery.log'
            with log.open('ab') as stream:
                child=subprocess.Popen([self.config['adb'],'-s',self.binding['serial'],'shell','sh',
                    directory+'/run-game-collector.sh','--port',str(port)],stdout=stream,stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            result={'status':'missing_collector_started','host_pid':child.pid,'game_pid':pid,
                    'binary_sha256':digest,'directory':directory}
            (self.output/'collector-recovery.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
            return result
        except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as exc:
            return {'status':'waiting_for_android_or_collector','error':f'{type(exc).__name__}: {exc}'}
