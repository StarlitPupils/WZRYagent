import tempfile,unittest
from pathlib import Path
import torch
from hok_ai.bot_observer_training import ObserverPolicy
from hok_ai.frozen_observer import FrozenObserver

class FrozenCompatibilityTests(unittest.TestCase):
    def test_legacy_zip_and_nonzip_checkpoints_keep_weights_and_outputs(self):
        torch.set_num_threads(1);old=ObserverPolicy().eval()
        checkpoint=dict(schema='native-observer-temporal-policy-v3',teacher_hero_ids=[166,107,106,133,175],
            trained_role_hero_pairs=[[0,166]],model=old.state_dict())
        x=torch.zeros(1,16,144);roles=torch.tensor([[0,166]]);players=torch.zeros(1,16,10,16);mask=torch.ones(1,16,10,dtype=torch.bool)
        with torch.no_grad():expected=old(x,roles,players,mask)
        for zipped in (True,False):
            with tempfile.TemporaryDirectory() as d:
                path=Path(d)/'model.pt';torch.save(checkpoint,path,_use_new_zipfile_serialization=zipped)
                frozen=FrozenObserver('cpu');frozen.load(path)
                self.assertEqual(frozen.trained_pairs,{(0,166)})
                with torch.no_grad():result=frozen.model(x,roles,players,mask)
                for before,after in zip(expected,result):self.assertTrue(torch.equal(before,after))

if __name__=='__main__':unittest.main()
