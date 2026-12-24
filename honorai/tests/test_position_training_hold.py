import json,runpy,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock

ROOT=Path(__file__).resolve().parents[1]

class PositionTrainingHoldTests(unittest.TestCase):
    def test_automatic_gpu_handoff_cannot_bypass_position_hold(self):
        module=runpy.run_path(str(ROOT/'scripts/activate-latency-optimization.py'))
        finish=module['finish_gpu'];globals_=finish.__globals__
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'.runtime').mkdir()
            source=root/'source';output=root/'new-gpu';old=root/'old-gpu'
            runtime={'control':{'source':str(source)},'position_backend_compatibility':{'new_gpu_training_held':True}}
            (root/'.runtime/current-bot-training.json').write_text(json.dumps(runtime),encoding='utf-8')
            original=globals_['ROOT'];launcher=globals_['launch'];mock=Mock(side_effect=AssertionError('GPU must remain stopped'))
            try:
                globals_['ROOT']=root;globals_['launch']=mock
                finish(source,output,old)
            finally:globals_['ROOT']=original;globals_['launch']=launcher
            mock.assert_not_called();self.assertFalse(output.exists())
            state=json.loads((root/'.runtime/position-training-gate-hold.json').read_text())
            self.assertFalse(state['gpu_launched'])

if __name__=='__main__':unittest.main()
