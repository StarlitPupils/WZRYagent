"""Reload the read-only per-game builder, leaving capture and HTTP service alive."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import psutil
from hok_ai.atomic_json import save
from hok_ai.service_process import launch


def main():
    pointer=ROOT/'.runtime/current-bot-training.json';r=json.loads(pointer.read_text(encoding='utf-8'))
    output=Path(r['hero_dashboard']['output']);stop=output/'STOP_DASHBOARD_BUILD'
    stop.write_text('Reload closed-game neural advice accounting.\n',encoding='utf-8')
    for _ in range(180):
        owners=[p.pid for p in psutil.process_iter(['cmdline']) if 'hok_ai.hero_dashboard' in (p.info['cmdline'] or [])]
        if not owners:break
        time.sleep(1)
    else:raise TimeoutError('Builder still completing a game; no second builder started')
    stop.rename(output/('STOP_DASHBOARD_BUILD.ack-'+time.strftime('%Y%m%d-%H%M%S')))
    process=launch([str(ROOT/'.venv-gpu/Scripts/python.exe'),'-m','hok_ai.hero_dashboard','--output',str(output)],
        output,'neural-advice-builder',cwd=ROOT)
    r=json.loads(pointer.read_text(encoding='utf-8'));r['hero_dashboard']['builder_pid']=process.pid;save(pointer,r)
    save(output/'builder-reload.json',{'status':'reloaded','pid':process.pid,'http_service_restarted':False,
        'capture_restarted':False,'checked_unix_s':time.time()})


if __name__=='__main__':main()
