"""One-frame lookahead over immutable disk bundles; decoder order stays serial."""
from concurrent.futures import ThreadPoolExecutor
import threading
import time


class ArchivePrefetchClient:
    def __init__(self,client):
        self.client=client;self.future=None;self.request=None;self.closed=False
        self.cancel=threading.Event();self.client.socket.cancel_event=self.cancel
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='archive-decode')

    def __enter__(self):return self

    def _decode(self,args,kwargs):
        return self.client.pull_with_core(*args,**kwargs),time.perf_counter_ns()

    def pull_with_core(self,*args,**kwargs):
        if self.closed:raise EOFError('Archive prefetch closed')
        request=(args,kwargs)
        if self.future is not None and request!=self.request:raise ValueError('Archive prefetch request changed')
        if self.future is None:
            self.request=request;self.future=self.executor.submit(self._decode,args,dict(kwargs))
        future=self.future;self.future=None;began=time.perf_counter_ns()
        (frame,raws),ready=future.result()
        delivered=time.perf_counter_ns()
        # Only timing metadata changes at delivery. No next-frame state or
        # decoder timeline is exposed to the learner consuming this frame.
        frame['archive_prefetch']={'depth':1,'decode_ready_perf_ns':ready,
            'delivery_perf_ns':delivered,'wait_ms':(delivered-began)/1e6,
            'decoded_frame_wait_ms':max(0,(delivered-ready)/1e6)}
        source=(frame.get('source_capture') or {}).get('bundle_receive_perf_ns')
        if source is not None:frame['analysis_queue_delay_ms']=max(0,(delivered-source)/1e6)
        request_start=frame.get('bundle_request_start_perf_ns')
        if request_start is not None:frame['request_to_ready_ms']=(delivered-request_start)/1e6
        self.future=self.executor.submit(self._decode,args,dict(kwargs))
        return frame,raws

    def close(self):
        if self.closed:return
        self.closed=True;self.cancel.set()
        # ArchiveSocket checks cancellation while waiting for the disk frontier;
        # no socket/reader is closed underneath an in-flight decode.
        try:
            if self.future is not None:
                try:self.future.result(timeout=5)
                except Exception:pass
        finally:
            self.executor.shutdown(wait=True,cancel_futures=True);self.client.close()

    def __exit__(self,*args):self.close()
