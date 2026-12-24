import copy
from types import SimpleNamespace
import threading
import time
import unittest
from hok_ai.archive_prefetch import ArchivePrefetchClient
from hok_ai.wire_capture import ArchiveIdle


class FakeArchive:
    def __init__(self,rows):
        self.rows=iter(rows);self.socket=SimpleNamespace();self.calls=0;self.closed=False
    def pull_with_core(self,*args,**kwargs):
        self.calls+=1;row=next(self.rows,EOFError('done'))
        if isinstance(row,Exception):raise row
        return copy.deepcopy(row)
    def close(self):self.closed=True


def row(number):
    return dict(sequence=number,entities=[{'unknown':None,'hp':number}],
        source_capture={'run_row':number,'next_index_offset':number*100,'bundle_receive_perf_ns':100},
        bundle_request_start_perf_ns=90),tuple(bytes([number])*4 for _ in range(4))


class ArchivePrefetchTests(unittest.TestCase):
    def test_exact_order_raw_identity_and_prior_frame_unchanged(self):
        source=FakeArchive([row(1),row(2),row(3)])
        with ArchivePrefetchClient(source) as client:
            first,raws=client.pull_with_core(5,bundle=True);saved=copy.deepcopy(first)
            self.assertEqual(raws,row(1)[1]);self.assertEqual(first['sequence'],1)
            for n in (2,3):
                frame,raw=client.pull_with_core(5,bundle=True)
                self.assertEqual(frame['entities'],row(n)[0]['entities'])
                self.assertEqual(frame['source_capture'],row(n)[0]['source_capture'])
                self.assertEqual(raw,row(n)[1]);self.assertEqual(first,saved)
                self.assertGreaterEqual(frame['analysis_queue_delay_ms'],0)
            with self.assertRaises(EOFError):client.pull_with_core(5,bundle=True)
        self.assertTrue(source.closed)

    def test_read_error_remains_error_and_next_read_keeps_order(self):
        with ArchivePrefetchClient(FakeArchive([row(1),ValueError('broken bundle'),row(2)])) as client:
            self.assertEqual(client.pull_with_core()[0]['sequence'],1)
            with self.assertRaisesRegex(ValueError,'broken bundle'):client.pull_with_core()
            self.assertEqual(client.pull_with_core()[0]['sequence'],2)

    def test_idle_does_not_spin_or_prefetch_unbounded_frames(self):
        source=FakeArchive([ArchiveIdle('waiting'),row(1),row(2),row(3)])
        with ArchivePrefetchClient(source) as client:
            with self.assertRaises(ArchiveIdle):client.pull_with_core()
            time.sleep(.02);self.assertEqual(source.calls,1)
            client.pull_with_core();time.sleep(.02);self.assertLessEqual(source.calls,3)

    def test_close_cancels_frontier_wait_and_joins_decoder_before_closing_reader(self):
        source=FakeArchive([row(1)]);waiting=threading.Event();completed=threading.Event()
        def pull(*args,**kwargs):
            source.calls+=1
            if source.calls==1:return row(1)
            waiting.set();source.socket.cancel_event.wait(1);completed.set();raise EOFError('cancelled')
        source.pull_with_core=pull
        client=ArchivePrefetchClient(source);client.pull_with_core();self.assertTrue(waiting.wait(1))
        began=time.perf_counter();client.close()
        self.assertLess(time.perf_counter()-began,.5);self.assertTrue(completed.is_set());self.assertTrue(source.closed)
        with self.assertRaises(EOFError):client.pull_with_core()
