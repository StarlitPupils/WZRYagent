import copy
import unittest
import torch
from hok_ai.bot_cooperative import CooperativeActorCritic, model_hash
from hok_ai.offline_iql import OfflineIQL, expectile_loss, bellman_target


def batch():
    torch.manual_seed(9)
    b,t=2,3
    data=dict(local=torch.randn(b,t,5,128),present=torch.ones(b,t,5,dtype=torch.bool),
        entities=torch.randn(b,t,10,128),entity_present=torch.ones(b,t,10,dtype=torch.bool),
        entity_side=torch.ones(b,t,10,dtype=torch.long),next_entities=torch.randn(b,t,10,128),
        next_entity_present=torch.ones(b,t,10,dtype=torch.bool),next_entity_side=torch.ones(b,t,10,dtype=torch.long),
        actions=torch.zeros(b,t,5,dtype=torch.long),action_known=torch.zeros(b,t,5,dtype=torch.bool),
        reward=torch.rand(b,t),terminal=torch.zeros(b,t,dtype=torch.bool))
    data['action_known'][:,:,1]=True
    return data,torch.ones(b,t,dtype=torch.bool),torch.full((b,t),500.),torch.ones(b,t,5,dtype=torch.bool)


class IQLTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(42)

    def test_expectile_prefers_positive_residual_and_terminal_has_no_bootstrap(self):
        torch.testing.assert_close(expectile_loss(torch.tensor([-2.,2.])),torch.tensor([1.2,2.8]))
        target=bellman_target(torch.tensor([1.,1.]),torch.tensor([[10.],[10.]]),
                              torch.tensor([False,True]),torch.ones(2,1,dtype=torch.bool),torch.tensor([500.,500.]))
        torch.testing.assert_close(target,torch.tensor([[10.9],[1.]]))
        with self.assertRaises(ValueError):
            bellman_target(torch.ones(1),torch.ones(1,1),torch.zeros(1,dtype=torch.bool),
                           torch.ones(1,1,dtype=torch.bool),torch.tensor([0.]))

    def test_proxy_origin_rejected_and_no_parameters_modified(self):
        learner=OfflineIQL(CooperativeActorCritic(),width=128);before=model_hash(learner.actor)
        with self.assertRaises(ValueError):learner.update(*batch(),{'origin':'spectator_transition_proxy'})
        self.assertEqual(before,model_hash(learner.actor))
        with self.assertRaises(ValueError):learner.update(*batch(),{'origin':'synthetic_test'})

    def test_verified_gradient_update_and_unknown_actions_do_not_affect_it(self):
        first=OfflineIQL(CooperativeActorCritic(),width=128);second=copy.deepcopy(first)
        args=batch();changed=copy.deepcopy(args)
        changed[0]['actions'][~changed[0]['action_known']]=999999
        before=model_hash(first.actor);proof={'origin':'synthetic_test'}
        a=first.update(*args,proof,allow_synthetic=True);b=second.update(*changed,proof,allow_synthetic=True)
        self.assertEqual(a,b);self.assertNotEqual(before,model_hash(first.actor))
        self.assertEqual(model_hash(first.actor),model_hash(second.actor))
        self.assertEqual(a['known_actions'],6);self.assertLessEqual(a['advantage_weight_max'],100.0001)
        self.assertFalse(a['controls_device']);self.assertTrue(a['synthetic_test_only'])
        self.assertTrue(all(p.grad is None for p in first.target1.parameters()))
        restored=OfflineIQL(CooperativeActorCritic(),width=128);restored.restore(first.checkpoint())
        self.assertEqual(model_hash(restored.actor),model_hash(first.actor))
        self.assertEqual(model_hash(restored.q1),model_hash(first.q1))

    def test_unknown_successor_is_excluded_instead_of_zero_return(self):
        learner=OfflineIQL(CooperativeActorCritic(),width=128)
        data,score,dt,continuation=batch();continuation[:]=False
        with self.assertRaisesRegex(ValueError,'No verified executed actions'):
            learner.update(data,score,dt,continuation,{'origin':'synthetic_test'},allow_synthetic=True)
        data['terminal'][:]=True
        r=learner.update(data,score,dt,continuation,{'origin':'synthetic_test'},allow_synthetic=True)
        self.assertEqual(r['known_actions'],6)
