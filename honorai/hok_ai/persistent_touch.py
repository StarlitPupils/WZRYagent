"""An acknowledged Android shell pointer session with a device-side watchdog."""
from __future__ import annotations

import hashlib
import base64
from pathlib import Path
import queue
import subprocess
import threading
import time
from collections import deque


class PersistentPointer:
    _deployed=set()
    _deployment_lock=threading.Lock()

    @classmethod
    def prepare_script(cls,adb,serial):
        source=Path(__file__).resolve().parents[1]/'native/bot-pointer.sh'
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        remote='/data/local/tmp/hok-ai-pointer-'+digest[:12]+'.sh'
        key=(str(adb),serial,digest)
        with cls._deployment_lock:
            if key not in cls._deployed:
                uploaded=subprocess.run([str(adb),'-s',serial,'push',str(source),remote],capture_output=True,timeout=8,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                if uploaded.returncode:raise RuntimeError('Could not deploy Android pointer worker')
                cls._deployed.add(key)
        return remote,key

    def __init__(self,adb,serial,display,*,timeout=4):
        remote,deployment_key=self.prepare_script(adb,serial)
        flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
        self.process=subprocess.Popen([str(adb),'-s',serial,'shell','sh',remote,str(display)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,creationflags=flags)
        self.queue=queue.Queue();self.seq=0;self.held=False;self.point=None;self.timeout=timeout
        # Full events are archived in operations; this diagnostic tail must not
        # grow for hours in each emulator's controller.
        self.trace=deque(maxlen=256)
        def read():
            try:
                for raw in iter(self.process.stdout.readline,b''):
                    self.queue.put((raw.decode('utf-8',errors='replace').strip(),time.monotonic_ns()))
            finally:self.queue.put(None)
        self.reader=threading.Thread(target=read,daemon=True);self.reader.start()
        try:
            if self._response()!='READY':raise RuntimeError('Android pointer handshake failed')
        except BaseException:
            with self._deployment_lock:self._deployed.discard(deployment_key)
            try:self.close()
            except Exception:pass
            raise

    def _response(self):
        try:value=self.queue.get(timeout=self.timeout)
        except queue.Empty as exc:
            self.process.stdin.close()
            raise TimeoutError('Android pointer acknowledgement timed out') from exc
        if isinstance(value,tuple):value,self.response_received_ns=value
        else:self.response_received_ns=time.monotonic_ns()
        if value is None or value.startswith('STOP watchdog_or_eof'):
            self.held=False
            raise ConnectionError('Android pointer worker exited; device-side release was requested')
        return value

    def _ack(self,allowed_begin):
        """Timestamp the guest's pre-input notification, without estimating gesture duration.

        This bounds when the guest reaches its input-command invocation. It does
        not timestamp the first MotionEvent inside Android's input service.
        Legacy OK-only responses remain usable but have unknown start timing.
        """
        fields=self._response().split();timing={}
        if fields and fields[0]=='BEGIN':
            if len(fields)!=3 or fields[1]!=str(self.seq) or fields[2] not in allowed_begin:
                self.process.stdin.close();raise RuntimeError('Unexpected input-start notification')
            timing={'input_start_ack_host_ns':getattr(self,'response_received_ns',time.monotonic_ns()),
                'input_start_observation':'guest_pre_input_command_notification',
                'actual_motion_event_start_verified':False}
            fields=self._response().split()
        return fields,timing

    def command(self,op,point=(0,0)):
        self.seq+=1
        line=f'{op} {self.seq} {point[0]} {point[1]}\n'
        sent=time.monotonic_ns()
        self.process.stdin.write(line.encode('ascii'));self.process.stdin.flush()
        response,timing=self._ack({'DOWN'} if op=='D' else {'MOVE'} if op=='M' else set())
        if len(response)!=4 or response[:2]!=['OK',str(self.seq)] or response[2] not in ('0','1'):
            self.process.stdin.close()
            raise RuntimeError('Unexpected pointer acknowledgement: '+' '.join(response))
        self.held=response[2]=='1'
        event={'sequence':self.seq,'event':response[3],'pointer_down':self.held,
            'host_input_command_sent_ns':sent,**timing}
        self.trace.append(event)
        return event

    def route_input_dump(self):
        """Same complete dumpsys proof, through the already acknowledged ADB connection."""
        self.seq+=1
        self.process.stdin.write(f'R {self.seq} 0 0\n'.encode('ascii'));self.process.stdin.flush()
        fields=self._response().split()
        if len(fields)!=3 or fields[:2]!=['ROUTE',str(self.seq)]:
            self.process.stdin.close();raise RuntimeError('Unexpected route acknowledgement')
        try:
            raw=base64.b64decode(fields[2],validate=True)
            if len(raw)>2*1024*1024:raise ValueError('Route dump exceeds limit')
            return raw
        except ValueError as exc:
            self.process.stdin.close();raise RuntimeError('Invalid route proof') from exc

    def gesture(self,kind,start,end,duration_ms):
        if kind not in ('TAP','HOLD','DRAG'):raise ValueError('Unsupported persistent gesture')
        if any(type(v) is not int or not 0<=v<=32767 for v in (*start,*end)):
            raise ValueError('Integer gesture coordinates required')
        if type(duration_ms) is not int or not 0<=duration_ms<=700 or kind!='TAP' and duration_ms<50:
            raise ValueError('Invalid persistent gesture duration')
        op='T' if kind=='TAP' else 'S'
        self.seq+=1
        line=f'{op} {self.seq} {start[0]} {start[1]} {end[0]} {end[1]} {duration_ms}\n'
        sent=time.monotonic_ns()
        self.process.stdin.write(line.encode('ascii'));self.process.stdin.flush()
        event='TAP' if kind=='TAP' else 'SWIPE'
        response,timing=self._ack({event})
        if response!=['OK',str(self.seq),'0',event]:
            self.process.stdin.close();raise RuntimeError('Unexpected gesture acknowledgement')
        was_held=self.held;self.held=False;self.point=None
        result={'sequence':self.seq,'event':event,'pointer_down':False,'released_before_gesture':was_held,
            'host_input_command_sent_ns':sent,**timing}
        self.trace.append(result);return result

    def probe(self):
        """Read-only input-service help, for comparing connection overhead without touches."""
        return self.command('Z')

    def update(self,start,end):
        events=[]
        if not self.held:
            events.append(self.command('D',start))
            self.point=None
        events.append(self.command('H' if self.point==end else 'M',end))
        self.point=end
        return events

    def release(self):
        if self.process.poll() is not None:
            self.held=False;self.point=None;return []
        if not self.held:return []
        self.point=None
        return [self.command('U')]

    def close(self):
        events=[]
        try:
            if self.process.poll() is None and not self.process.stdin.closed:
                events.append(self.command('Q'))
        finally:
            if not self.process.stdin.closed:self.process.stdin.close()
            try:self.process.wait(timeout=4)
            except subprocess.TimeoutExpired:self.process.terminate();self.process.wait(timeout=4)
            self.process.stdout.close();self.reader.join(timeout=1)
            self.held=False
        return events
