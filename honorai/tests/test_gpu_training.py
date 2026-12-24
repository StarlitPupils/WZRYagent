import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch

from hok_ai.torch_device import training_device
from hok_ai.bot_reward_training import train_candidate,NativeShadow,cached_streams
from hok_ai.training import Trainer,TrainConfig,load_policy
import test_bot_reward as reward_fixtures


class DeviceSelectionTests(unittest.TestCase):
    def test_explicit_cuda_cannot_silently_fall_back(self):
        with patch('torch.cuda.is_available',return_value=False):
            with self.assertRaisesRegex(RuntimeError,'CUDA requested'):training_device('cuda')
            self.assertEqual(training_device('auto').type,'cpu')

    def test_cpu_remains_explicitly_available(self):
        self.assertEqual(training_device('cpu').type,'cpu')
        with self.assertRaises(ValueError):training_device('meta')


class TrainingCacheTests(unittest.TestCase):
    def make_cache(self,directory):
        root=Path(directory);rows=reward_fixtures.NativeCandidateTests().samples()
        path=root/'rewards-0-jungle.jsonl'
        with path.open('w',encoding='utf-8') as stream:
            for row in rows:stream.write(json.dumps({'type':'transition',**row})+'\n')
        manifest={'files':[{'path':str(path),'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}]}
        (root/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
        return path,rows

    def test_verified_cache_preserves_stream_boundaries_and_native_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path,expected=self.make_cache(directory);streams,provenance=cached_streams(directory)
            self.assertEqual(streams,[[{'type':'transition',**r} for r in expected]])
            self.assertEqual(provenance[0]['samples'],80)

    def test_modified_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path,_=self.make_cache(directory)
            with path.open('a') as stream:stream.write('{}\n')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):cached_streams(directory)

    def test_bad_action_cannot_train_even_with_matching_file_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            path,_=self.make_cache(directory);rows=[json.loads(s) for s in path.read_text().splitlines()]
            rows[0]['action']='SUMMONER';path.write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
            manifest={'files':[{'path':str(path),'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}]}
            (Path(directory)/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'vocabulary mismatch'):cached_streams(directory)


@unittest.skipUnless(torch.cuda.is_available(),'CUDA environment required')
class GPUTrainingTests(unittest.TestCase):
    def test_native_parameters_optimizer_and_training_reside_on_cuda(self):
        rows=reward_fixtures.NativeCandidateTests().samples()
        with tempfile.TemporaryDirectory() as directory:
            report=train_candidate([rows],Path(directory),epochs=2,device='cuda',batch_size=64)
            self.assertEqual(report['model_parameter_devices'],['cuda:0'])
            self.assertEqual(report['optimizer_moment_devices'],['cuda:0'])
            self.assertTrue(report['parameters_changed']);self.assertGreater(report['hardware']['peak_allocated_bytes'],0)
            # A GPU-produced checkpoint must remain usable by the CPU live controller.
            shadow=NativeShadow(Path(directory)/'candidate.pt')
            self.assertEqual(next(shadow.model.parameters()).device.type,'cpu')
            self.assertFalse(shadow.predict(rows[0]['features'],1)['controls_device'])

    def test_mappo_and_ippo_recurrent_parameters_update_on_gpu(self):
        for algorithm in ('mappo','ippo'):
            with tempfile.TemporaryDirectory() as directory:
                config=TrainConfig(generations=1,collect_games=1,eval_games=2,max_steps=4,
                                   hidden_size=32,epochs=1,sequence_length=2,algorithm=algorithm,device='cuda')
                trainer=Trainer(config,Path(directory));before=trainer.policy.gru.weight_hh.detach().clone()
                rows,_=trainer.collect(1,0,algorithm);report=trainer.update([rows],algorithm)
                self.assertGreater(report['updates'],0);self.assertFalse(torch.equal(before,trainer.policy.gru.weight_hh))
                self.assertEqual(trainer.policy.gru.weight_hh.device.type,'cuda')
                self.assertTrue(all(p.device.type=='cuda' for p in trainer.critic.parameters()))
                model,_=load_policy(trainer.save(1,algorithm),device='cpu')
                torch.testing.assert_close(model.gru.weight_hh,trainer.policy.gru.weight_hh.cpu())


if __name__=='__main__':unittest.main()
