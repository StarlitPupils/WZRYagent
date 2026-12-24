import threading
import unittest
from hok_ai.paired_state_worker import PairedStateWorker


class FakePaired:
    def __init__(self, fail=False):
        self.threads = set()
        self.count = 0
        self.fail = fail
        self.seen = threading.Event()

    def capture_burst(self, *args, **kwargs):
        self.threads.add(threading.get_ident())
        self.count += 1
        self.seen.set()
        if self.fail:
            raise ValueError('process changed')


class WorkerTests(unittest.TestCase):
    def test_single_owner_stops_before_resource_close(self):
        paired = FakePaired()
        with PairedStateWorker(paired) as worker:
            self.assertTrue(paired.seen.wait(2))
        self.assertFalse(worker.thread.is_alive())
        self.assertEqual(len(paired.threads), 1)
        self.assertNotIn(threading.get_ident(), paired.threads)
        worker.stop()  # Safe final explicit stop plus context cleanup.

    def test_failure_is_propagated_not_silent_success(self):
        paired = FakePaired(fail=True)
        with self.assertRaises(RuntimeError):
            with PairedStateWorker(paired) as worker:
                self.assertTrue(paired.seen.wait(2))
        self.assertIsNotNone(worker.error)
        self.assertFalse(worker.thread.is_alive())

    def test_primary_error_survives_worker_cleanup(self):
        with self.assertRaisesRegex(ValueError, 'primary'):
            with PairedStateWorker(FakePaired()) as worker:
                self.assertTrue(worker.paired.seen.wait(2))
                raise ValueError('primary')
