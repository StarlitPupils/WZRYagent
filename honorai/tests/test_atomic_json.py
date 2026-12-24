import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hok_ai.atomic_json import save
from hok_ai.bot_training_gate import FreshMatchGate
from test_bot_match import frame


class AtomicJsonTests(unittest.TestCase):
    def test_transient_windows_sharing_error_retries_without_partial_target(self):
        import os
        replace=os.replace;calls=[]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'status.json';save(path,{'old':True})
            def flaky(source,target):
                calls.append(source)
                if len(calls)<3:
                    self.assertEqual(json.loads(path.read_text()),{'old':True})
                    exc=PermissionError('reader still holds destination');exc.winerror=5;raise exc
                replace(source,target)
            with patch('hok_ai.atomic_json.os.replace',side_effect=flaky),patch('hok_ai.atomic_json.time.sleep') as sleep:
                save(path,{'new':'核验'})
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')),{'new':'核验'})
            self.assertEqual(sleep.call_count,2);self.assertEqual(list(Path(d).glob('*.tmp')),[])

    def test_permanent_failure_is_bounded_and_keeps_existing_file(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'status.json';save(path,{'old':True})
            exc=PermissionError('persistent deny');exc.winerror=32
            with patch('hok_ai.atomic_json.os.replace',side_effect=exc) as replace,patch('hok_ai.atomic_json.time.sleep'),self.assertRaises(PermissionError):
                save(path,{'new':True})
            self.assertEqual(replace.call_count,8);self.assertEqual(json.loads(path.read_text()),{'old':True})
            self.assertEqual(list(Path(d).glob('*.tmp')),[])

    def test_nan_is_rejected_before_publication(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'state.json'
            with self.assertRaises(ValueError):save(p,{'bad':float('nan')})
            self.assertFalse(p.exists())


class VerifiedMatchResumeTests(unittest.TestCase):
    def test_verified_midmatch_scope_still_requires_two_advancing_observations(self):
        gate=FreshMatchGate(True,resume_scope=[1,99])
        self.assertFalse(gate.consider(frame(100000)))
        self.assertFalse(gate.consider(frame(100000)))
        self.assertTrue(gate.consider(frame(100500)))

    def test_unmatched_midmatch_and_paused_scope_do_not_arm(self):
        gate=FreshMatchGate(True,resume_scope=[2,99])
        self.assertFalse(gate.consider(frame(100000)));self.assertFalse(gate.consider(frame(100500)))
        gate=FreshMatchGate(True,resume_scope=[1,99]);f=frame(100000);f['match_clock']['paused']=True
        self.assertFalse(gate.consider(f))
        self.assertFalse(gate.consider(frame(103000)))
        self.assertFalse(gate.consider(frame(107000)))
        self.assertTrue(gate.consider(frame(107500)))


if __name__=='__main__':unittest.main()
