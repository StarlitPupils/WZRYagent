import unittest
import torch
from hok_ai.motion_objectives import motion_events,circular_cost,event_class_weights,EventMotionCorrector


class MotionObjectiveTests(unittest.TestCase):
    def test_ring_wrap_and_unknown_motion_event_labels(self):
        prior=torch.tensor([16,16,0,15,0,3,-1,0]);truth=torch.tensor([16,0,0,0,4,16,0,-1])
        self.assertEqual(motion_events(prior,truth).tolist(),[0,1,2,3,4,5,-1,-1])

    def test_circular_neighbors_and_stop_are_distinct_and_unknown_has_no_gradient(self):
        logits=torch.full((4,17),-100.);logits[0,15]=100.;logits[1,8]=100.;logits[2,16]=100.;logits[3,0]=100.
        logits.requires_grad_();risk=circular_cost(logits,torch.tensor([0,0,0,-1]))
        self.assertAlmostEqual(float(risk[0].detach()),.125);self.assertAlmostEqual(float(risk[1].detach()),1.)
        self.assertAlmostEqual(float(risk[2].detach()),1.);self.assertEqual(float(risk[3].detach()),0.)
        risk.sum().backward();self.assertEqual(float(logits.grad[3].abs().sum()),0.)

    def test_event_weights_ignore_unknown_and_empty_classes(self):
        t=torch.tensor([0,0,1,-1]);w=torch.tensor([1.,1.,1.,999.]);result=event_class_weights(t,w)
        self.assertTrue(torch.all(result[2:]==0));self.assertGreater(float(result[1]),float(result[0]))
        self.assertAlmostEqual(float((result[:2]*torch.tensor([2.,1.])).sum()),3.,places=5)

    def test_joint_head_is_past_only_and_detaches_teacher(self):
        torch.manual_seed(1);model=EventMotionCorrector();x=torch.zeros(2,144);roles=torch.tensor([[0,166],[1,107]])
        teacher=torch.randn(2,17,requires_grad=True);direction,events=model.forward_with_events(x,roles,teacher)
        self.assertEqual(events.shape,(2,6));self.assertTrue(torch.equal(direction,teacher))
        (direction.sum()+events.sum()).backward();self.assertIsNone(teacher.grad)
        self.assertIsNotNone(model.events.weight.grad)


if __name__=='__main__':unittest.main()
