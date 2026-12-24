import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from hok_ai.atomic_json import save
from hok_ai.observer_completion import reconcile_completed


class CompletionTests(unittest.TestCase):
    def fixture(self,root):
        output=root/'runs/trained';output.mkdir(parents=True);(root/'.runtime').mkdir()
        (output/'latest-candidate.pt').write_bytes(b'frozen synthetic checkpoint')
        report=dict(status='trained_shadow_only',controls_device=False,schema='native-observer-temporal-policy-v4',
            architecture='interaction-large',parameters=15907362,samples=333267,
            windows={'train':95287,'validation':0,'test':0},batch=1,completed_unix_s=123,
            checkpoint_sha256=hashlib.sha256((output/'latest-candidate.pt').read_bytes()).hexdigest())
        save(output/'latest-training.json',report);save(output/'training-progress-live.json',dict(stage='training'))
        pointer=root/'.runtime/current-bot-training.json';save(pointer,dict(training={'output':str(output),'pid':999},
            professional_shadow_training={'output':str(output),'status':'running'}))
        save(root/'.runtime/neural-iteration.json',dict(reward_update={'audited_requests':7757},validation={'python_tests':984}))
        return output,pointer

    def test_completed_report_publishes_counts_and_preserves_other_evidence(self):
        with tempfile.TemporaryDirectory() as tmp,patch('hok_ai.observer_completion.psutil.pid_exists',return_value=False):
            root=Path(tmp);output,pointer=self.fixture(root);result=reconcile_completed(root,pointer)
            self.assertEqual(result['samples'],333267)
            runtime=json.loads(pointer.read_text(encoding='utf-8'))
            self.assertIsNone(runtime['training']['pid']);self.assertEqual(runtime['training']['windows']['train'],95287)
            self.assertEqual(runtime['training']['latest_completed_output'],str(output))
            self.assertEqual(runtime['neural_iteration']['reward_update']['audited_requests'],7757)
            self.assertFalse(runtime['neural_iteration']['observer_teacher']['independent_validation_available'])
            self.assertEqual(json.loads((output/'training-progress-live.json').read_text())['stage'],'completed_shadow_only')
            self.assertIsNone(reconcile_completed(root,pointer))

    def test_live_job_and_corrupt_checkpoint_never_publish_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);output,pointer=self.fixture(root);before=pointer.read_bytes()
            with patch('hok_ai.observer_completion.psutil.pid_exists',return_value=True):
                self.assertIsNone(reconcile_completed(root,pointer))
            self.assertEqual(pointer.read_bytes(),before)
            (output/'latest-candidate.pt').write_bytes(b'corrupted')
            with patch('hok_ai.observer_completion.psutil.pid_exists',return_value=False):
                with self.assertRaisesRegex(ValueError,'hash mismatch'):reconcile_completed(root,pointer)
            self.assertEqual(pointer.read_bytes(),before)
