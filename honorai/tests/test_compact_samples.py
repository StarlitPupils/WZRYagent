from copy import deepcopy
import json,unittest
import numpy as np
import torch
from hok_ai.compact_samples import compact_row
from hok_ai.bot_observer_training import tensor_batch,make_windows,ObserverPolicy,losses,add_motion_history
from hok_ai.bot_skill_effects import enrich_samples
from test_bot_observer import example_rows


class CompactSamplesTests(unittest.TestCase):
    def test_compact_window_indices_preserve_all_order_and_breaks(self):
        rows=example_rows(45);rows[23]['from_tick_ms']+=1
        expected=make_windows(rows);actual=make_windows(rows,compact=True)
        self.assertEqual(actual.tolist(),expected);self.assertFalse(actual.flags.writeable)
        batch=tensor_batch(rows,actual,list(range(min(5,len(actual)))),torch.device('cpu'))
        reference=tensor_batch(rows,expected,list(range(min(5,len(expected)))),torch.device('cpu'))
        for a,b in zip(batch,reference):self.assertTrue(torch.equal(a,b))

    def test_binary64_values_and_metadata_survive_without_changing_source(self):
        original=example_rows(1)[0];before=deepcopy(original);packed=compact_row(original)
        for key in ('features','players'):
            np.testing.assert_array_equal(np.asarray(original[key],dtype=np.float64),packed[key])
            self.assertFalse(packed[key].flags.writeable)
        for key in original:
            if key not in ('features','players'):self.assertEqual(original[key],packed[key])
        self.assertEqual(original,before)
        self.assertIs(compact_row(packed)['features'],packed['features'])

    def test_all_training_tensors_predictions_losses_and_gradient_updates_are_exact(self):
        rows=example_rows(35);normal=add_motion_history(enrich_samples(rows,[]))
        compact=add_motion_history(enrich_samples([compact_row(r) for r in rows],[]))
        windows=make_windows(normal);self.assertEqual(windows,make_windows(compact))
        a=tensor_batch(normal,windows,list(range(8)),torch.device('cpu'))
        b=tensor_batch(compact,windows,list(range(8)),torch.device('cpu'))
        for x,y in zip(a,b):self.assertTrue(torch.equal(x,y))
        torch.manual_seed(123);first=ObserverPolicy();second=deepcopy(first)
        first.eval();second.eval();x=first(*a[:4]);y=second(*b[:4])
        for aa,bb in zip(x,y):self.assertTrue(torch.equal(aa,bb))
        weight=torch.ones(7);l=losses(x,a,weight);r=losses(y,b,weight)
        self.assertTrue(torch.equal(l,r));l.backward();r.backward()
        for aa,bb in zip(first.parameters(),second.parameters()):
            if aa.grad is None:self.assertIsNone(bb.grad)
            else:self.assertTrue(torch.equal(aa.grad,bb.grad))
        old=torch.optim.AdamW(first.parameters(),lr=3e-4);new=torch.optim.AdamW(second.parameters(),lr=3e-4)
        old.step();new.step()
        for aa,bb in zip(first.parameters(),second.parameters()):self.assertTrue(torch.equal(aa,bb))

    def test_batch_dtype_optimization_equals_original_double_then_torch_conversion(self):
        rows=add_motion_history(enrich_samples(example_rows(20),[]));windows=make_windows(rows);indices=[0,1]
        from hok_ai.bot_learning import MACROS
        selected=[windows[i] for i in indices];end=[rows[w[-1]] for w in selected]
        old=lambda v,dtype:torch.as_tensor(np.asarray(v),dtype=dtype,device='cpu')
        baseline=(old([[rows[i]['features']+rows[i].get('effect_history',[0.]*8)+rows[i].get('motion_history',[0.]*8) for i in w] for w in selected],torch.float32),
            old([[r['role_id'],r['hero_id']] for r in end],torch.long),
            old([[rows[i]['players'] for i in w] for w in selected],torch.float32),
            old([[rows[i]['player_mask'] for i in w] for w in selected],torch.bool),
            old([r['direction_proxy'] if r['direction_proxy'] is not None else -1 for r in end],torch.long),
            old([r['skill_transition_labels'] for r in end],torch.float32),old([r['skill_transition_known'] for r in end],torch.bool),
            old([MACROS.index(r['macro_proxy']) if r.get('macro_proxy') in MACROS else -1 for r in end],torch.long),
            old([r.get('effect_slot_counts',[0.]*3) for r in end],torch.float32))
        actual=tensor_batch([compact_row(r) for r in rows],windows,indices,torch.device('cpu'))
        for aa,bb in zip(baseline,actual):self.assertTrue(torch.equal(aa,bb))

    def test_compact_players_and_features_use_less_than_nested_python_objects(self):
        import sys
        row=example_rows(1)[0];packed=compact_row(row)
        def size(x):return sys.getsizeof(x)+sum(size(v) for v in x) if isinstance(x,list) else sys.getsizeof(x)
        before=sum(size(row[k]) for k in ('features','players'))
        after=sum(sys.getsizeof(packed[k]) for k in ('features','players'))
        self.assertLess(after,before*.4)


if __name__=='__main__':unittest.main()
