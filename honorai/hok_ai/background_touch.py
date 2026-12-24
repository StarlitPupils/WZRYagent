"""Per-device Android touch input, independent of Windows foreground focus."""
from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
import time

from .persistent_touch import PersistentPointer


def input_start_timing(events):
    """Use only observed guest notifications; a held pointer's NONE is no new input."""
    observed=[e for e in events if type(e.get('input_start_ack_host_ns')) is int and
        e.get('event') in ('DOWN','MOVE','TAP','SWIPE')]
    if not observed:return {'input_start_ack_host_ns':None,'actual_motion_event_start_verified':False}
    # A new joystick first presses its neutral center; time the requested MOVE,
    # so a quick center DOWN cannot hide a delayed directional update.
    moves=[e for e in observed if e['event']=='MOVE']
    first=min(moves or observed,key=lambda e:e['input_start_ack_host_ns'])
    return {key:first.get(key) for key in ('host_input_command_sent_ns','input_start_ack_host_ns',
        'input_start_observation','actual_motion_event_start_verified')}


class DeviceLease:
    """An OS-released lock prevents two local controllers from touching one device."""
    def __init__(self,directory,serial):
        if not re.fullmatch(r'127\.0\.0\.1:\d{1,5}',serial):raise ValueError('Local device serial required')
        self.path=Path(directory)/(serial.replace(':','-')+'.lock')
        self.stream=None

    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.stream=self.path.open('a+b')
        if self.stream.tell()==0:self.stream.write(b'0');self.stream.flush()
        self.stream.seek(0)
        try:
            if __import__('os').name=='nt':
                import msvcrt
                msvcrt.locking(self.stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            self.stream.close();self.stream=None
            raise RuntimeError('Another controller already owns '+self.path.stem) from exc
        return self

    def __exit__(self,*args):
        self.stream.seek(0)
        try:
            if __import__('os').name=='nt':
                import msvcrt
                msvcrt.locking(self.stream.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(),fcntl.LOCK_UN)
        finally:self.stream.close()


class AdbTouch:
    def __init__(self, adb, serial, profile):
        if not re.fullmatch(r'127\.0\.0\.1:\d{1,5}', serial) or not 1 <= int(serial.split(':')[1]) <= 65535:
            raise ValueError('Explicit local ADB serial required')
        self.adb, self.serial, self.profile = str(adb), serial, profile
        self.pointer=None
        self.pointer_route=None
        self._script_prepared=False;self._last_prepare_attempt=-float('inf')
        for key in ('persistent_gestures','persistent_route_probe'):
            if key in profile and type(profile[key]) is not bool:raise ValueError(key+' must be boolean')

    def prepare_idle(self):
        """Deploy only our immutable helper while idle; never send a touch."""
        if self._script_prepared or time.monotonic()-self._last_prepare_attempt<10:return
        self._last_prepare_attempt=time.monotonic()
        PersistentPointer.prepare_script(self.adb,self.serial);self._script_prepared=True

    def release(self):
        return self.pointer.release() if self.pointer else []

    def close(self):
        if not self.pointer:return []
        try:return self.pointer.close()
        finally:self.pointer=None;self.pointer_route=None

    def command(self, *args):
        result = subprocess.run([self.adb, '-s', self.serial, *map(str,args)], capture_output=True, timeout=8,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors='replace') or 'ADB command failed')
        return result.stdout

    def route(self):
        if (self.profile.get('persistent_route_probe') and self.pointer and
                self.pointer.process.poll() is None):
            raw=self.pointer.route_input_dump()
        else:raw=self.command('shell','dumpsys','input')
        text=raw.decode(errors='replace')
        focus = re.search(r'FocusedDisplayId:\s*(\d+)', text)
        if not focus:
            raise ValueError('Android focused display unknown')
        display = int(focus[1])
        if not re.search(r'displayId='+str(display)+r", name='[^\n]*com\.tencent\.tmgp\.sgame", text):
            raise ValueError('Focused Android display is not the game')
        viewport = re.search(r'Viewport INTERNAL: displayId='+str(display)+r', uniqueId=local:(\d+)[^\n]*logicalFrame=\[0, 0, (\d+), (\d+)\]', text)
        if not viewport:
            raise ValueError('Game viewport unknown')
        physical, width, height = map(int, viewport.groups())
        if (width,height) != tuple(self.profile['resolution']):
            raise ValueError('Touch calibration resolution differs from current display')
        return {'display':display,'physical_display':str(physical),'width':width,'height':height}

    def ensure_pointer(self,route):
        events=[]
        if self.pointer and (self.pointer_route!=route or self.pointer.process.poll() is not None):
            events+=self.close()
        if not self.pointer:
            self.pointer=PersistentPointer(self.adb,self.serial,route['display']);self.pointer_route=route
        return events

    def pixel(self, point):
        if len(point) != 2 or not all(math.isfinite(v) and 0<=v<=1 for v in point):
            raise ValueError('Normalized touch point outside display')
        return tuple(round(v*(size-1)) for v,size in zip(point,self.profile['resolution']))

    def dispatch(self, label, *, execute=False):
        try:return self._dispatch(label,execute=execute)
        except BaseException:
            # EOF also releases on the device if the acknowledgement channel fails.
            if execute:
                try:self.close()
                except Exception:pass
            raise

    def _dispatch(self, label, *, execute=False):
        started = time.monotonic_ns()
        if label['operation'] == 'NOOP':
            return {'status':'noop','executed':False,'pointer_events':self.release() if execute else []}
        if started > label['deadline_host_ns']:
            return {'status':'expired','executed':False,'pointer_events':self.release() if execute else []}
        if execute and not self.profile.get('calibrated'):
            raise ValueError('Game touch profile needs screenshot calibration')
        kind = label['operation']
        if kind not in ('TAP','HOLD','DRAG','JOYSTICK'):
            raise ValueError('Unsupported touch operation')
        start = self.pixel(label['start'])
        duration = label.get('duration_ms',0)
        if kind != 'JOYSTICK' and (type(duration) is not int or not 0<=duration<=700 or kind != 'TAP' and duration < 50):
            raise ValueError('Invalid gesture duration')
        end = self.pixel(label.get('end',label['start']))
        route_started=time.monotonic_ns();route = self.route()
        route_ms=(time.monotonic_ns()-route_started)/1e6
        if time.monotonic_ns()>label['deadline_host_ns']:
            return {'status':'expired_after_route_check','executed':False,'pointer_events':self.release() if execute else []}
        if kind == 'JOYSTICK':
            events=[]
            if execute:
                events+=self.ensure_pointer(route)
                if time.monotonic_ns()>label['deadline_host_ns']:
                    return {'status':'expired_after_pointer_setup','executed':False,'pointer_events':events+self.release()}
                events+=self.pointer.update(start,end)
            return {'status':'joystick_held' if execute else 'planned','executed':execute,
                    'route':route,'pointer_events':events,'continuous_hold':True,
                    'host_start_ns':started,'host_end_ns':time.monotonic_ns(),
                    **input_start_timing(events),
                    'timing_ms':{'route':route_ms},
                    'game_acceptance_verified':False,'target_hit_verified':False}
        if self.profile.get('persistent_gestures'):
            events=[]
            if execute:
                events+=self.ensure_pointer(route)
                if time.monotonic_ns()>label['deadline_host_ns']:
                    return {'status':'expired_after_pointer_setup','executed':False,'pointer_events':events+self.release()}
                gesture_started=time.monotonic_ns()
                event=self.pointer.gesture(kind,start,end,duration);events.append(event)
                input_ms=(time.monotonic_ns()-gesture_started)/1e6
            else:input_ms=0
            return {'status':'input_dispatched' if execute else 'planned','executed':execute,
                    'transport':'persistent_adb_shell','route':route,'pointer_events':events,
                    'host_start_ns':started,'host_end_ns':time.monotonic_ns(),
                    **input_start_timing(events),
                    'timing_ms':{'route':route_ms,'input':input_ms,'configured_gesture':duration},
                    'game_acceptance_verified':False,'target_hit_verified':False}
        events=self.release() if execute else []
        argv = ['shell','input','-d',str(route['display'])]
        argv += ['tap',*map(str,start)] if kind == 'TAP' else ['swipe',*map(str,start),*map(str,end),str(duration)]
        if time.monotonic_ns() > label['deadline_host_ns']:
            return {'status':'expired_after_route_check','executed':False,'pointer_events':events}
        if execute:
            input_started=time.monotonic_ns()
            self.command(*argv)
            input_ms=(time.monotonic_ns()-input_started)/1e6
        else:input_ms=0
        return {'status':'input_dispatched' if execute else 'planned','executed':execute,'argv':argv,
                'route':route,'pointer_events':events,'host_start_ns':started,'host_end_ns':time.monotonic_ns(),
                'transport':'one_adb_command_per_gesture',
                'timing_ms':{'route':route_ms,'input':input_ms,'configured_gesture':duration},
                'game_acceptance_verified':False,'target_hit_verified':False}
