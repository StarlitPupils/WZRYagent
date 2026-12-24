"""Durable high-rate BND8 capture; decoding follows the committed disk frontier."""
from collections import deque
from contextlib import ExitStack
import argparse,json,socket,struct,time,zlib
from pathlib import Path
from .atomic_json import save
from .bot_storage import open_binary
from .capture_cadence import capture_hz
from .game_stream import frame_size as game_size,GameClient,ResourceTimeline,ActorTimeline
from .core_stream import frame_size as core_size

CHANNELS=('hks','hke','hkv','hkm')
MAGIC=(b'HKS5',b'HKE3',b'HKV3',b'HKM5')

class ArchiveIdle(TimeoutError):
    """Expected idle frontier, not a capture/transport failure."""


def exact(sock,size):
    out=bytearray()
    while len(out)<size:
        part=sock.recv(size-len(out))
        if not part:raise ConnectionError('Wire capture disconnected')
        out.extend(part)
    return bytes(out)


def read_bundle(sock,effects_version=5):
    if effects_version not in (5,12):raise ValueError('Unsupported acquisition effects version')
    request=b'BND9' if effects_version==12 else b'BND8'
    magic=(MAGIC[0],b'HKE4' if effects_version==12 else MAGIC[1],*MAGIC[2:])
    started=time.perf_counter_ns();sock.sendall(request);raws=[];times=[];session=None;previous=None
    for number in range(4):
        head=exact(sock,96);size=(game_size if number==0 else core_size)(head)
        raw=head+exact(sock,size-96);times.append(time.perf_counter_ns())
        if raw[:4]!=magic[number]:raise ValueError('Unexpected acquisition channel order')
        crc_offset=92 if number==0 else 12
        expected=struct.unpack_from('<I',raw,crc_offset)[0]
        crc=zlib.crc32(raw[:crc_offset]);crc=zlib.crc32(b'\0'*4,crc);crc=zlib.crc32(memoryview(raw)[crc_offset+4:],crc)&0xffffffff
        if crc!=expected:raise ValueError('Wire channel CRC mismatch')
        current,sequence,begin,end=struct.unpack_from('<4Q',raw,16)
        if end<begin or session is not None and current!=session or previous is not None and sequence!=previous+1:
            raise ValueError('Wire session, sequence or timestamp mismatch')
        session=current;previous=sequence;raws.append(raw)
    return tuple(raws),{'session_id':session,'source_sequence':previous-3,'transport_mode':request.decode(),
        'request_start_perf_ns':started,'channel_receive_perf_ns':times,'bundle_receive_perf_ns':times[-1]}


def run(config,output,seconds=28800):
    if config.get('observation_mode')!='spectator' or config.get('execute_control'):
        raise ValueError('High-rate acquisition is spectator/read-only only')
    frequency=capture_hz(config);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    save(output/'config.json',config);binding=config['observer_binding'];sock=None;frames=0;gaps=0
    from .bot_reconnect import CollectorRecovery
    recovery=CollectorRecovery(config,binding,output)
    from .spectator_capture_gate import CaptureGate,signals
    gate=CaptureGate();probes=0
    began=time.perf_counter();deadline=began;window=deque(maxlen=1600);last_status=0;error=None
    try:
        with ExitStack() as stack:
            streams={c:stack.enter_context(open_binary(output/('frames.'+c+'.zst'),'xb')) for c in CHANNELS}
            index=stack.enter_context((output/'index.jsonl').open('x',encoding='utf-8'))
            while time.perf_counter()-began<seconds and not (output/'STOP_CAPTURE').exists():
                try:
                    if sock is None:
                        sock=socket.create_connection(('127.0.0.1',binding['port']),timeout=3)
                        sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
                    effects_version=config.get('core_effects_version',5)
                    raws,row=read_bundle(sock) if effects_version==5 else read_bundle(sock,effects_version)
                    was_recording=gate.recording
                    commits=gate.observe(signals(raws),(raws,row));probes+=not was_recording
                    if not was_recording:window.clear()
                    for bundle,record in commits:
                        record['offsets']={};record['run_row']=frames;record['recording_epoch']=gate.epoch
                        for c,raw in zip(CHANNELS,bundle):
                            stream=streams[c];start=stream.tell();stream.write(raw);stream.flush()
                            record['offsets'][c]=[start,stream.tell()]
                        index.write(json.dumps(record,separators=(',',':'))+'\n');index.flush()
                        frames+=1;window.append(record['request_start_perf_ns'])
                    now=time.perf_counter()
                    if now-last_status>=.5:
                        elapsed=(window[-1]-window[0])/1e9 if len(window)>1 else 0
                        save(output/'live-status.json',{'status':'capturing' if gate.recording else 'waiting_for_spectator_match','frames':frames,'capture_gaps':gaps,
                            'recording_epoch':gate.epoch,'idle_probe_hz':2,'idle_probes':probes,'idle_frames_archived':False,
                            'target_capture_hz':frequency,'actual_capture_hz':(len(window)-1)/elapsed if elapsed else None,
                            'window_host_seconds':elapsed,'window_frames':len(window),'source_sequence':row['source_sequence'],
                            'session_id':row['session_id'],'wire_bytes':sum(map(len,raws)),
                            'request_to_bundle_ms':(row['bundle_receive_perf_ns']-row['request_start_perf_ns'])/1e6,
                            'four_channels_retained':True,'input_dispatches':0,'checked_unix_s':time.time()})
                        last_status=now
                    deadline+=1/frequency if gate.recording or gate.probing_start else .5
                    # No busy catch-up bursts after slow frames or a connection gap.
                    if deadline<now:deadline=now
                    delay=deadline-time.perf_counter()
                    if delay>0:time.sleep(delay)
                except (OSError,ValueError) as exc:
                    if sock is not None:sock.close();sock=None
                    # Cadence describes a contiguous capture window, never the
                    # offline waiting interval before a collector comes back.
                    window.clear()
                    gaps+=1
                    with (output/'capture-gaps.jsonl').open('a',encoding='utf-8') as notices:
                        notices.write(json.dumps({'error':str(exc),'after_run_row':frames-1,'checked_unix_s':time.time()})+'\n')
                    restored=recovery.ensure()
                    save(output/'live-status.json',{'status':'capture_gap','error':str(exc),'frames':frames,'recovery':restored,
                        'target_capture_hz':frequency,'capture_gaps':gaps,'input_dispatches':0,'checked_unix_s':time.time()})
                    time.sleep(.5);deadline=time.perf_counter()
    except BaseException as exc:error=f'{type(exc).__name__}: {exc}';raise
    finally:
        if sock is not None:sock.close()
        save(output/'summary.json',{'frames':frames,'capture_gaps':gaps,'error':error,'input_dispatches':0,
            'idle_probe_count':probes,'recording_epochs':gate.epoch,'idle_frames_archived':False,'stopped_unix_s':time.time()})


class ArchiveSocket:
    """Socket-shaped sequential reader over committed raw bundles; no game socket."""
    def __init__(self,root,timeout=3,*,start_index_offset=0,expected_run_row=None):
        if type(start_index_offset) is not int or start_index_offset<0:raise ValueError('Invalid committed index offset')
        if expected_run_row is not None and (type(expected_run_row) is not int or expected_run_row<0):raise ValueError('Invalid expected archive row')
        self.root=Path(root);self.timeout=timeout;self.index=None;self.streams={};self.data=b'';self.at=0;self.row=None
        self.start_index_offset=start_index_offset;self.expected_run_row=expected_run_row
    def sendall(self,request):
        if request not in (b'BND7',b'BND9'):raise ValueError('Archive requires a supported four-channel decoder')
        limit=time.monotonic()+self.timeout
        while True:
            if getattr(self,'cancel_event',None) is not None and self.cancel_event.is_set():
                raise EOFError('Archive reader stopped')
            if self.index is None and (self.root/'index.jsonl').exists():
                path=self.root/'index.jsonl'
                if self.start_index_offset>path.stat().st_size:raise ValueError('Archive resume offset beyond committed index')
                if self.start_index_offset:
                    with path.open('rb') as check:
                        check.seek(self.start_index_offset-1)
                        if check.read(1)!=b'\n':raise ValueError('Archive resume offset is not a record boundary')
                self.index=path.open('r',encoding='utf-8');self.index.seek(self.start_index_offset)
            if self.index:
                start=self.index.tell();line=self.index.readline()
                if line.endswith('\n'):break
                self.index.seek(start)
            if (self.root/'summary.json').exists():raise EOFError('Acquisition complete; committed frontier drained')
            # The committed index is authoritative. A status-file replacement or
            # sharing violation must not interrupt decoding or invent a wire gap.
            # Unknown advisory status still waits under the original timeout.
            try:state=json.loads((self.root/'live-status.json').read_text('utf-8'))
            except (OSError,ValueError):state={}
            if not isinstance(state,dict):state={}
            if state.get('status')=='waiting_for_spectator_match':raise ArchiveIdle('Waiting for next spectator match')
            if time.monotonic()>limit:raise TimeoutError('Waiting for committed acquisition frontier')
            time.sleep(.01)
        row=json.loads(line);parts=[]
        if self.expected_run_row is not None and row['run_row']!=self.expected_run_row:raise ValueError('Archive resume row mismatch')
        for c in CHANNELS:
            begin,end=row['offsets'][c];stream=self.streams.get(c)
            # Readers see immutable compressed blocks. Refresh only at a committed
            # frontier beyond the reader's snapshot, without rereading old payloads.
            if stream is None:stream=self.streams[c]=open_binary(self.root/('frames.'+c+'.zst'))
            elif end>stream.raw.size:stream.raw.refresh_index()
            stream.seek(begin);raw=stream.read(end-begin)
            if len(raw)!=end-begin:raise ValueError('Committed acquisition block unavailable')
            parts.append(raw)
        if parts[1][:4]!=(b'HKE4' if request==b'BND9' else b'HKE3'):
            raise ValueError('Archive effects protocol does not match the explicit request')
        self.expected_run_row=row['run_row']+1
        self.start_index_offset=self.index.tell()
        self.row=row;self.data=b''.join(parts);self.at=0
    def recv(self,n):
        raw=self.data[self.at:self.at+n];self.at+=len(raw);return raw
    def close(self):
        if self.index:self.index.close();self.index=None
        for stream in self.streams.values():stream.close()
        self.streams.clear()


class ArchiveGameClient(GameClient):
    def __init__(self,root,*,viewport=None,timeout=3,start_index_offset=0,expected_run_row=None):
        self.viewport=viewport;self.readonly_configurations=True;self.socket=ArchiveSocket(root,timeout,
            start_index_offset=start_index_offset,expected_run_row=expected_run_row)
        self.session=self.sequence=None;self.resources=ResourceTimeline();self.actor_events=ActorTimeline()
    def pull_with_core(self,*args,**kwargs):
        analysis_started=time.perf_counter_ns();frame,raws=super().pull_with_core(*args,**kwargs);row=self.socket.row
        finished=time.perf_counter_ns()
        frame['analysis_started_perf_ns']=analysis_started
        frame['analysis_queue_delay_ms']=max(0,(analysis_started-row['bundle_receive_perf_ns'])/1e6)
        frame['host_receive_perf_ns']=row['channel_receive_perf_ns'][0]
        frame['bundle_request_start_perf_ns']=row['request_start_perf_ns']
        frame['request_round_trip_ms']=(frame['host_receive_perf_ns']-row['request_start_perf_ns'])/1e6
        frame['receiver_processing_ms']=(finished-analysis_started)/1e6
        frame['request_to_ready_ms']=(finished-row['request_start_perf_ns'])/1e6
        frame['source_acquisition_ms']=(row['bundle_receive_perf_ns']-row['request_start_perf_ns'])/1e6
        frame['source_capture']={'schema':'durable-bnd8-acquisition-v1','root':str(self.socket.root.resolve()),
            'recording_epoch':row.get('recording_epoch'),
            'run_row':row['run_row'],'bundle_receive_perf_ns':row['bundle_receive_perf_ns'],
            'next_index_offset':self.socket.index.tell(),
            'processing_deferred_without_sampling':True,'target_input_enabled':False}
        frame['transport_mode']=row.get('transport_mode','BND8')
        if frame['transport_mode']=='BND9':frame['source_capture']['schema']='durable-bnd9-acquisition-v1'
        return frame,raws


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seconds',type=float,default=28800);a=p.parse_args()
    run(json.loads(a.config.read_text(encoding='utf-8')),a.output,a.seconds)

if __name__=='__main__':main()
