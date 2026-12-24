"""Reload only the verified owned dashboard server; preserve all game workers."""
import json
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import psutil
from hok_ai.atomic_json import save
from hok_ai.service_process import launch


def main():
    pointer=ROOT/'.runtime/current-bot-training.json'
    runtime=json.loads(pointer.read_text('utf-8'))
    current=runtime['hero_dashboard']
    pid=current['server_pid']
    try:
        process=psutil.Process(pid)
        if 'hok_ai.dashboard_server' not in process.cmdline():
            raise RuntimeError('Recorded PID is not the owned dashboard server')
        process.terminate();process.wait(10)
    except psutil.NoSuchProcess:
        pass
    child=launch(['E:/miniconda/python.exe','-m','hok_ai.dashboard_server','--data',current['output']],
                 current['output'],'server_pid',cwd=ROOT)
    # Re-read the shared pointer to preserve concurrent collector/trainer updates.
    runtime=json.loads(pointer.read_text('utf-8'))
    runtime['hero_dashboard'].update(server_pid=child.pid,
        update_policy='live_5s_inventory_60s_heroes_closed_matches',
        ui_version='unified-research-v2',upgraded_unix_s=time.time())
    save(pointer,runtime)
    print(json.dumps({'server_pid':child.pid,'url':'http://127.0.0.1:18888/'}))


if __name__=='__main__':main()
