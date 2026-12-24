"""Read-only per-instance/process accounting; never trim working sets or touch UI."""
import argparse,json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import psutil
from hok_ai.atomic_json import save
from hok_ai.mumu import MuMuClient


def describe(process):
    memory=process.memory_info()
    return {'pid':process.pid,'name':process.name(),'rss_mib':memory.rss/1048576,
        'private_commit_mib':getattr(memory,'private',memory.vms)/1048576,
        'cpu_seconds':sum(process.cpu_times()[:2]),'create_time':process.create_time()}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    runtime=json.loads((ROOT/'.runtime/current-bot-training.json').read_text(encoding='utf-8'));services={}
    for section,key in [('control','pid'),('training','pid'),('learning_metrics','pid'),('neural_shadow','pid'),('hero_dashboard','server_pid'),('hero_dashboard','builder_pid')]:
        try:
            owner=psutil.Process(runtime[section][key]);services[section+'.'+key]=[describe(q) for q in [owner,*owner.children(recursive=True)] if q.name().lower()=='python.exe']
        except (psutil.Error,TypeError):services[section+'.'+key]=[]
    manager=MuMuClient(Path('D:/MuMuPlayer'));instances=[]
    for instance in manager.instances():
        if instance.index not in range(5):continue
        config=json.loads((Path('D:/MuMuPlayer/vms')/f'MuMuPlayer-15.0-{instance.index}/configs/vm_config.json').read_text(encoding='utf-8'))
        row={'index':instance.index,'running':instance.process_started,'configured_ram_gib':float(config['vm']['memory']),
            'configured_cpu':int(config['vm']['cpu']),'processes':[],'guest':None}
        for process in psutil.process_iter(['cmdline','name']):
            try:
                cmd=process.info['cmdline'] or []
                if (process.info['name'] or '').lower()=='mumunxdevice.exe' and '--vm' in cmd and cmd[cmd.index('--vm')+1]==f'MuMuPlayer-15.0-{instance.index}':row['processes'].append(describe(process))
            except psutil.Error:pass
        if instance.process_started:
            try:
                raw=manager.run(manager.adb,'-s',instance.serial,'shell','ps','-A','-o','PID,RSS,ARGS').decode('utf-8',errors='replace')
                rows=[]
                for line in raw.splitlines():
                    fields=line.split(None,2)
                    if len(fields)==3 and fields[0].isdigit() and ('game-collector' in fields[2] or fields[2].startswith('com.tencent.tmgp.sgame')):
                        rows.append({'pid':int(fields[0]),'rss_mib':int(fields[1])/1024,'args':fields[2]})
                row['guest']=rows
            except Exception as exc:row['guest_error']=str(exc)
        instances.append(row)
    report={'checked_unix_s':time.time(),'services':services,'instances':instances,
        'host_available_mib':psutil.virtual_memory().available/1048576,'rss_and_commit_are_distinct':True,
        'guest_rss_is_already_part_of_vm_host_footprint_do_not_add':True,
        'emulator_configuration_changed':False,'working_sets_forcibly_trimmed':False,
        'capture_source':runtime['control']['source'],'training_output':runtime['training']['output']}
    a.output.parent.mkdir(parents=True,exist_ok=True);save(a.output,report)
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
