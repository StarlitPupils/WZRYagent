from copy import deepcopy
import unittest
import numpy as np
import torch
from hok_ai.prepared_training import PreparedSamples
from hok_ai.bot_observer_training import ObserverPolicy,make_windows,tensor_batch,add_motion_history,losses
from hok_ai.bot_skill_effects import enrich_samples
from hok_ai.bot_learning import MACROS
from hok_ai.compact_samples import compact_row
from test_bot_observer import example_rows


class PreparedTrainingTests(unittest.TestCase):
    def test_turn_emphasis_changes_only_direction_head_gradients(self):
        rows=add_motion_history(enrich_samples(example_rows(20),[]));windows=make_windows(rows)
        batch=tensor_batch(rows,windows,[0,1],torch.device('cpu'))
        original=tuple(torch.zeros(2,n,requires_grad=True) for n in (17,7,7,3))
        changed=tuple(torch.zeros(2,n,requires_grad=True) for n in (17,7,7,3))
        # Different direction classes make the weighted gradient observable.
        batch=list(batch);batch[4]=torch.tensor([0,1]);batch=tuple(batch)
        losses(original,batch,torch.ones(7)).backward()
        losses(changed,batch,torch.ones(7),direction_example_weights=torch.tensor([2.,1.])).backward()
        self.assertFalse(torch.equal(original[0].grad,changed[0].grad))
        for a,b in zip(original[1:],changed[1:]):
            if a.grad is None:self.assertIsNone(b.grad)
            else:self.assertTrue(torch.equal(a.grad,b.grad))

    def test_every_head_and_repeated_out_of_order_windows_are_bit_exact(self):
        rows=add_motion_history(enrich_samples([compact_row(r) for r in example_rows(45)],[]))
        windows=make_windows(rows,compact=True);device=torch.device('cpu')
        ready=PreparedSamples(rows,windows,device,MACROS)
        for indices in ([3,0,3,2],np.array([7,4,8,1]),list(range(len(windows)))):
            a=tensor_batch(rows,windows,indices,device);b=tensor_batch(ready,windows,indices,device)
            for x,y in zip(a,b):self.assertTrue(torch.equal(x,y))
        self.assertIs(ready[0],rows[0]);self.assertEqual(len(ready),len(rows))

    def test_one_training_update_and_optimizer_state_match(self):
        rows=add_motion_history(enrich_samples(example_rows(35),[]));windows=make_windows(rows,compact=True)
        device=torch.device('cpu');ready=PreparedSamples(rows,windows,device,MACROS)
        torch.manual_seed(11);a=ObserverPolicy();b=deepcopy(a)
        oa=torch.optim.AdamW(a.parameters(),lr=3e-4);ob=torch.optim.AdamW(b.parameters(),lr=3e-4)
        for model,optimizer,batch in ((a,oa,tensor_batch(rows,windows,[0,3,1],device)),
                (b,ob,tensor_batch(ready,windows,[0,3,1],device))):
            loss=losses(model(*batch[:4]),batch,torch.ones(7));loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        for x,y in zip(a.parameters(),b.parameters()):self.assertTrue(torch.equal(x,y))
        for i,state in oa.state_dict()['state'].items():
            for key,value in state.items():self.assertTrue(torch.equal(value,ob.state_dict()['state'][i][key]))

    def test_memory_budget_refuses_preallocation_and_empty_windows_work(self):
        rows=add_motion_history(enrich_samples(example_rows(18),[]));windows=make_windows(rows,compact=True)
        with self.assertRaises(ValueError):PreparedSamples(rows,windows,torch.device('cpu'),MACROS,maximum_host_bytes=1)
        empty=make_windows([],compact=True);ready=PreparedSamples([],empty,torch.device('cpu'),MACROS)
        self.assertEqual(len(ready),0);self.assertEqual(ready.windows.shape,(0,16))


if __name__=='__main__':unittest.main()
