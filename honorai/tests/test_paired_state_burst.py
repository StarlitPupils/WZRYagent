import unittest
from hok_ai.paired_operation_capture import PairedStates


class FakeClient:
    def __init__(self, fail_at=None):
        self.count = 0
        self.fail_at = fail_at

    def pull_with_core(self, *args, **kwargs):
        self.count += 1
        if self.count == self.fail_at:
            raise OSError('disconnect')
        return {'sample': self.count}, [b'hks', b'hke', b'hkv', b'hkm']


class BurstTests(unittest.TestCase):
    def fake(self, *, validation_failure=None, read_failure=None):
        recorder = object.__new__(PairedStates)
        recorder.client = FakeClient(read_failure)
        recorder.rows = []
        recorder.validations = 0
        def validate():
            recorder.validations += 1
            # No successful state may be committed before the end check.
            self.assertFalse(recorder.rows)
            if recorder.validations == validation_failure:
                raise ValueError('process generation changed')
        recorder.validate = validate
        recorder.record = lambda frame, start, end, **kwargs: recorder.rows.append((frame, start, end, kwargs))
        return recorder

    def test_commit_only_after_both_generation_checks_and_keep_all_channels(self):
        recorder = self.fake()
        recorder.capture_burst(8, period_ms=0)
        self.assertEqual(recorder.validations, 2)
        self.assertEqual(len(recorder.rows), 8)
        for index, (frame, start, end, extra) in enumerate(recorder.rows):
            self.assertEqual(frame['sample'], index + 1)
            self.assertLessEqual(start, end)
            self.assertNotIn('error', extra)
            self.assertEqual(extra['raws'], [b'hks', b'hke', b'hkv', b'hkm'])

    def test_end_generation_change_masks_entire_staged_batch(self):
        recorder = self.fake(validation_failure=2)
        with self.assertRaises(ValueError):
            recorder.capture_burst(4, period_ms=0)
        self.assertEqual(len(recorder.rows), 5)
        self.assertTrue(all(row[3].get('error') for row in recorder.rows))
        self.assertEqual(recorder.rows[0][3]['raws'][0], b'hks')

    def test_read_failure_preserves_bytes_but_invalidates_partial_batch(self):
        recorder = self.fake(read_failure=3)
        with self.assertRaises(OSError):
            recorder.capture_burst(8, period_ms=0)
        self.assertEqual(len(recorder.rows), 3)
        self.assertTrue(all(row[3].get('error') for row in recorder.rows))

    def test_initial_identity_failure_records_only_unknown(self):
        recorder = self.fake(validation_failure=1)
        with self.assertRaises(ValueError):
            recorder.capture_burst(4, period_ms=0)
        self.assertEqual(recorder.client.count, 0)
        self.assertTrue(recorder.rows[0][3].get('error'))

    def test_memory_and_cadence_parameters_are_bounded(self):
        for count, period in [(0, 0), (9, 0), (1, -1), (1, 251)]:
            with self.assertRaises(ValueError):
                self.fake().capture_burst(count, period_ms=period)

    def test_single_capture_end_generation_failure_keeps_all_raw_channels_as_unknown(self):
        recorder = self.fake(validation_failure=2)
        recorder.pull_state = lambda: ({'sample': 1}, [b'a', b'b', b'c', b'd'], [b'pb-before', b'pb-after'])
        with self.assertRaises(ValueError):
            recorder.capture()
        self.assertEqual(len(recorder.rows), 1)
        self.assertTrue(recorder.rows[0][3]['error'])
        self.assertEqual(recorder.rows[0][3]['raws'], [b'a', b'b', b'c', b'd'])
        self.assertEqual(recorder.rows[0][3]['binding_raws'], [b'pb-before', b'pb-after'])
