"""Bounded in-match device check: hold, change direction, stop and inspect telemetry."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from hok_ai.background_touch import AdbTouch,DeviceLease
from hok_ai.bot_observation import context
from hok_ai.game_stream import GameClient


def verify(config,agent,output):
    output.mkdir()
    profile=config['touch_profiles'][agent['touch_profile']]
    touch=AdbTouch(config['adb'],agent['serial'],profile)
    records=[];last_tick=None;error=None
    try:
        with DeviceLease(ROOT/'.runtime/bot-control',agent['serial']),GameClient(port=agent['port'],timeout=3,viewport=profile['resolution']) as client:
            for i in range(11):
                frame,_=client.pull_with_core(5,include_vision=True,vision_version=5,bundle=True,include_mechanics=True,mechanics_version=9)
                own,problem=context(frame,agent['hero_id'])
                tick=(frame.get('match_clock') or {}).get('logic_tick_ms')
                if problem or (last_tick is not None and tick<=last_tick):
                    raise RuntimeError(problem or 'clock stopped')
                if own['client_control'].get('frozen') or own['client_control'].get('no_move'):
                    raise RuntimeError('movement currently blocked')
                record={'index':i,'game_ms':tick,'position_raw':own['position_raw'],'source_sequence':frame['sequence']}
                last_tick=tick
                if i==0:
                    records.append(record);time.sleep(.4);continue
                center=profile['joystick_center']
                # First travel right, then turn upwards without releasing the same pointer.
                end=[center[0]+85/1599,center[1]] if i<6 else [center[0],center[1]-85/899]
                label={'action':'MOVE','operation':'JOYSTICK','start':center,'end':end,
                       'deadline_host_ns':frame['host_receive_perf_ns']+750_000_000}
                result=touch.dispatch(label,execute=True)
                record['dispatch']=result;records.append(record)
                if not result['executed']:raise RuntimeError('movement was not dispatched')
                if i in (4,8):
                    route=result['route'];(output/f'held-{i}.png').write_bytes(touch.command('exec-out','screencap','-d',route['physical_display'],'-p'))
                time.sleep(.4)
            records.append({'stop_events':touch.release()})
            route=touch.route();(output/'released.png').write_bytes(touch.command('exec-out','screencap','-d',route['physical_display'],'-p'))
    except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    finally:
        cleanup=touch.close()
        events=[e for row in records for e in row.get('dispatch',{}).get('pointer_events',[])]+[e for row in records for e in row.get('stop_events',[])]+cleanup
        summary={'agent':agent['slot_id'],'error':error,'records':records,'cleanup':cleanup,
                 'down_count':sum(e['event']=='DOWN' for e in events),
                 'move_count':sum(e['event']=='MOVE' for e in events),
                 'up_count':sum(e['event']=='UP' for e in events)}
        (output/'report.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('records','cleanup')},ensure_ascii=False),flush=True)
    if error:raise RuntimeError(error)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(exist_ok=False,parents=True)
    cfg=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
    failed=[]
    for a in cfg['agents']:
        if not a.get('enabled'):continue
        for attempt in range(1,4):
            try:
                verify(cfg,a,args.output/(a['slot_id']+'-'+str(attempt)))
                break
            except RuntimeError:
                if attempt==3:failed.append(a['slot_id'])
                else:time.sleep(.5)
    if failed:raise SystemExit('Incomplete device checks: '+','.join(failed))
