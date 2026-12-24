"""Start or reuse the owned local dashboard, without restarting game workers."""
import json,os,socket,subprocess,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import psutil
from hok_ai.atomic_json import save
from hok_ai.service_process import launch


def alive(pid,module):
    if not pid:return False
    try:return module in psutil.Process(pid).cmdline()
    except psutil.Error:return False


def main():
    pointer=ROOT/'.runtime/current-bot-training.json';runtime=json.loads(pointer.read_text(encoding='utf-8'))
    current=runtime.get('hero_dashboard',{});output=Path(current.get('output',str(ROOT/'runs/hero-dashboard-20261021')))
    output.mkdir(parents=True,exist_ok=True);env={**os.environ,'OPENBLAS_NUM_THREADS':'1','PYTHONIOENCODING':'utf-8'}
    commands=[('server_pid','hok_ai.dashboard_server',['E:/miniconda/python.exe','-m','hok_ai.dashboard_server','--data',str(output)]),
        ('builder_pid','hok_ai.hero_dashboard',[str(ROOT/'.venv-gpu/Scripts/python.exe'),'-m','hok_ai.hero_dashboard','--output',str(output)])]
    for field,module,command in commands:
        if alive(current.get(field),module):continue
        if field=='server_pid':
            with socket.socket() as s:
                if s.connect_ex(('127.0.0.1',18888))==0:raise RuntimeError('Port 18888 is owned by another service')
        if (output/'STOP_DASHBOARD_BUILD').exists() and field=='builder_pid':
            (output/'STOP_DASHBOARD_BUILD').rename(output/('STOP_DASHBOARD_BUILD.ack-'+time.strftime('%Y%m%d-%H%M%S')))
        process=launch(command,output,field,cwd=ROOT)
        current[field]=process.pid
    runtime=json.loads(pointer.read_text(encoding='utf-8'));runtime['hero_dashboard']={**current,'output':str(output),
        'url':'http://127.0.0.1:18888','controls_device':False,'update_policy':'closed_matches_only'}
    save(pointer,runtime);print(json.dumps(runtime['hero_dashboard']))


if __name__=='__main__':main()
