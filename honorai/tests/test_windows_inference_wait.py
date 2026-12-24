import queue,threading,unittest
from unittest.mock import Mock,patch
from hok_ai.live_motion_server import Batcher


class WindowsInferenceWaitTests(unittest.TestCase):
    def test_empty_batch_window_uses_high_resolution_sleep_and_absolute_deadline(self):
        batcher=object.__new__(Batcher);batcher.precise_wait=True;batcher.jobs=queue.Queue()
        with patch('hok_ai.live_motion_server.time.perf_counter',side_effect=[0.,.0001,.0011]),patch('hok_ai.live_motion_server.time.sleep') as sleep:
            with self.assertRaises(queue.Empty):batcher.next_job(.001)
        sleep.assert_called_once_with(.00025)

    def test_done_timeout_does_not_round_up_using_windows_event_wait(self):
        batcher=object.__new__(Batcher);batcher.precise_wait=True;event=Mock();event.is_set.return_value=False
        with patch('hok_ai.live_motion_server.time.perf_counter',side_effect=[0.,.0348,.0351]),patch('hok_ai.live_motion_server.time.sleep') as sleep:
            self.assertFalse(batcher.wait_done(event,.035))
        event.wait.assert_not_called();self.assertAlmostEqual(sleep.call_args.args[0],.0002)

    def test_completed_events_and_queued_items_are_returned_without_poll_sleep(self):
        batcher=object.__new__(Batcher);batcher.precise_wait=True;batcher.jobs=queue.Queue();batcher.jobs.put('own-request')
        event=threading.Event();event.set()
        with patch('hok_ai.live_motion_server.time.sleep') as sleep:
            self.assertEqual(batcher.next_job(.001),'own-request');self.assertTrue(batcher.wait_done(event,.035))
        sleep.assert_not_called()

    def test_other_platforms_keep_event_and_queue_waits(self):
        batcher=object.__new__(Batcher);batcher.precise_wait=False;batcher.jobs=Mock();event=Mock()
        self.assertEqual(batcher.wait_done(event,.035),event.wait.return_value);event.wait.assert_called_once_with(.035)
        self.assertEqual(batcher.next_job(.001),batcher.jobs.get.return_value);batcher.jobs.get.assert_called_once_with(timeout=.001)

if __name__=='__main__':unittest.main()
