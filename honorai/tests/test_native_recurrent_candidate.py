from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from hok_ai.bot_recurrent_candidate import (NativeRecurrentActorValue,NativeRecurrentShadow,MODEL_SCHEMA,
    sequence_layout,rich_rows,fit_recurrent)
from hok_ai.bot_reward import ACTIONS
from hok_ai.bot_rich_features import SCHEMA,DIM


def row(index,*,agent='jungle',role=1):
    vector=[0.]*64+[1.]*64;vector[0]=index/1000
    return {'features':[0.]*32,'next_features':[0.]*32,'rich_features':vector,'rich_next_features':vector,
        'policy_feature_schema':SCHEMA,'source_run':'test-source','agent':agent,'dataset_episode_index':1,
        'session_id':1,'clock_source':2,'actor_identity':[3,4,107,1],'from_sequence':index,'to_sequence':index+1,
        'from_tick_ms':index*500,'to_tick_ms':(index+1)*500,'self_dead_after':False,'role_id':role,
        'action_index':1 if index%2 else 2,'action':ACTIONS[1 if index%2 else 2],'direction_index':index%16,
        'reward':.01,'config_hash':'a'*64}


class NativeRecurrentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_sequence_layout_scores_each_transition_once_and_prefix_is_past_only(self):
        rows=[row(i) for i in range(21)]
        windows,masks,report=sequence_layout(rows,length=8,burn_in=3)
        self.assertEqual(windows[masks].tolist(),list(range(21)))
        self.assertEqual(windows.shape,(3,11));self.assertEqual(report['fragments'],1)
        self.assertEqual(windows[1,:3].tolist(),[5,6,7]);self.assertFalse(masks[1,:3].any())
        for indices,mask in zip(windows,masks):
            scored=indices[mask];prefix=indices[(indices>=0)&~mask]
            self.assertTrue(all(i<scored[0] for i in prefix))

    def test_death_identity_time_source_role_and_run_boundaries_reset_sequences(self):
        for change in ('death','actor','tick','role','source','match','clock'):
            rows=[row(0),row(1)]
            if change=='death':rows[0]['self_dead_after']=True
            elif change=='actor':rows[1]['actor_identity']=[9,4,107,1]
            elif change=='tick':rows[1]['from_tick_ms']+=1
            elif change=='role':rows[1]['role_id']=4
            elif change=='source':rows[1]['source_run']='another'
            elif change=='match':rows[1]['dataset_episode_index']=2
            else:rows[1]['clock_source']=99
            with self.subTest(change=change):self.assertEqual(sequence_layout(rows)[2]['fragments'],2)

    def test_gru_is_causal_and_streaming_matches_whole_sequence(self):
        torch.manual_seed(1);model=NativeRecurrentActorValue(32).eval()
        x=torch.randn(2,8,DIM);roles=torch.tensor([[1]*8,[4]*8])
        with torch.no_grad():
            whole=model(x,roles);mutated=x.clone();mutated[:,5:]+=10
            changed=model(mutated,roles)
            for before,after in zip(whole[:3],changed[:3]):torch.testing.assert_close(before[:,:5],after[:,:5])
            prefix=model(x[:,:4],roles[:,:4]);suffix=model(x[:,4:],roles[:,4:],prefix[3])
            for expected,actual in zip(whole[:3],suffix[:3]):torch.testing.assert_close(expected[:,4:],actual)

    def test_checkpoint_shadow_has_separate_memories_and_no_duplicate_tick_update(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'candidate.pt';model=NativeRecurrentActorValue(32)
            torch.save({'schema':MODEL_SCHEMA,'feature_schema':SCHEMA,'actions':list(ACTIONS),
                'hidden_size':32,'model':model.state_dict()},path)
            shadow=NativeRecurrentShadow(path);x=[0.]*64+[1.]*64
            self.assertTrue(shadow.update('one',x,1,[1,2],0)['hidden_reset'])
            self.assertFalse(shadow.update('one',x,1,[1,2],500)['hidden_reset'])
            state=shadow.memories['one']['state'].clone()
            self.assertTrue(shadow.update('two',x,4,[1,2],500)['hidden_reset'])
            torch.testing.assert_close(state,shadow.memories['one']['state'])
            self.assertFalse(shadow.update('one',x,1,[1,2],500)['hidden_updated'])
            self.assertTrue(shadow.update('one',x,1,[1,2],3000)['hidden_reset'])
            self.assertTrue(shadow.update('one',x,1,[1,3],3500)['hidden_reset'])
            self.assertTrue(shadow.update('one',x,4,[1,3],4000)['hidden_reset'])
            self.assertTrue(shadow.update('one',x,4,[1,3],0)['hidden_reset'])
            self.assertEqual(shadow.update('one',x,4,[1,3],500,alive=False)['status'],'inactive')
            self.assertNotIn('one',shadow.memories)

    def test_unknown_features_not_fabricated_and_bad_masks_rejected(self):
        old=row(0);old.pop('policy_feature_schema')
        streams,excluded=rich_rows([[old,row(1)]])
        self.assertEqual(excluded,1);self.assertEqual(len(streams[0]),1)
        malformed=row(0);malformed['rich_features'][64]=0;malformed['rich_features'][0]=1
        with self.assertRaises(ValueError):rich_rows([[malformed]])

    def test_training_changes_real_weights_and_preserves_cold_start_boundary(self):
        rows=[row(i) for i in range(120)]
        with tempfile.TemporaryDirectory() as temporary:
            report=fit_recurrent([rows],Path(temporary)/'fit',device='cpu',epochs=3,batch_size=16,
                length=8,burn_in=2,hidden_size=32)
            self.assertTrue(report['parameters_changed']);self.assertGreater(report['gradient_updates'],0)
            self.assertEqual(report['deployment'],'shadow_only');self.assertFalse(report['native_mappo_verified'])
            self.assertFalse(report['split']['independent_matches'])
            for part in ('train','validation','test'):
                self.assertEqual(report['samples'][part],report['sequence_layout'][part]['scored_rows'])
                self.assertFalse(report['sequence_layout'][part]['context_crosses_split_or_gap'])
            shadow=NativeRecurrentShadow(Path(temporary)/'fit/candidate.pt')
            prediction=shadow.update('test',rows[0]['rich_features'],1,[1,2],0)
            self.assertFalse(prediction['controls_device'])

    def test_automatic_recurrent_batches_obey_interval_and_resource_gate(self):
        from hok_ai.bot_match_training import recurrent_if_due
        with patch('hok_ai.bot_match_training.fit_recurrent') as fit, \
                patch('hok_ai.bot_match_training.training_budget',return_value={'ready':False,'reasons':['pressure']}) as budget:
            self.assertIsNone(recurrent_if_due([],Path('batch'),1,0,Path('source'),'cpu',1))
            self.assertEqual(recurrent_if_due([],Path('batch'),1,3,Path('source'),'cpu',1)['status'],'not_due')
            budget.assert_not_called()
            self.assertEqual(recurrent_if_due([],Path('batch'),3,3,Path('source'),'cpu',1)['status'],'deferred_for_resources')
            fit.assert_not_called()
            budget.return_value={'ready':True}
            fit.return_value={'model_parameters':123,'samples':{},'after':{'test':{}},'rejection_reasons':['shadow']}
            result=recurrent_if_due([],Path('batch'),3,3,Path('source'),'cpu',1)
            self.assertEqual(result['status'],'trained');self.assertFalse(result['controls_device'])
            fit.assert_called_once()


if __name__=='__main__':unittest.main()
