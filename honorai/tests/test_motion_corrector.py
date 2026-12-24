import unittest
import copy
import numpy as np
import torch
from hok_ai.motion_corrector import MotionCorrector,previous_classes,direction_summary,promotion_check,enrich_owned_samples


class MotionCorrectorTests(unittest.TestCase):
    def test_owned_row_enrichment_matches_copy_path_without_replacing_labels(self):
        from hok_ai.bot_skill_effects import enrich_samples
        from hok_ai.bot_observer_training import add_motion_history
        actor=[1,2,166,1]
        rows=[dict(match_id='m',actor_identity=actor,from_tick_ms=a,to_tick_ms=b,direction_proxy=d)
              for a,b,d in [(0,100,0),(100,200,4),(400,500,None)]]
        events=[dict(match_id='m',actor_identity=actor,camp=1,first_observed_tick_ms=50,core_slot=1)]
        expected=add_motion_history(enrich_samples(rows,events))
        self.assertNotIn('effect_history',rows[0]);self.assertNotIn('motion_history',rows[0])
        owned=copy.deepcopy(rows);actual=add_motion_history(enrich_owned_samples(owned,events,chunk_size=1),in_place=True)
        self.assertEqual(actual,expected);self.assertIs(actual[0],owned[0]);self.assertIsNone(actual[-1]['direction_proxy'])

    def test_incremental_prepend_dedup_preserves_full_snapshot_order_and_priority(self):
        from hok_ai.bot_observer_training import unique_transitions
        def row(t,tier):return dict(match_id='m',actor_identity=[1,2,166,1],role_id=0,from_tick_ms=t,to_tick_ms=t+100,
                                   training_experience_tier=tier,features=np.array([1.,2.]))
        groups=[[row(0,'historical'),row(100,'historical')],[row(100,'professional'),row(200,'professional')],[row(0,'historical')]]
        all_rows=[];incremental=[];removed=0
        for group in groups:
            all_rows=copy.deepcopy(group)+all_rows
            incremental,n=unique_transitions(copy.deepcopy(group)+incremental,experience_priority=True);removed+=n
        expected,n=unique_transitions(all_rows,experience_priority=True)
        self.assertEqual(removed,n)
        self.assertEqual([(r['from_tick_ms'],r['training_experience_tier']) for r in incremental],
                         [(r['from_tick_ms'],r['training_experience_tier']) for r in expected])

    def test_unknown_motion_is_not_stopped_and_known_values_use_only_history(self):
        x=torch.zeros(3,144);x[1,138:140]=torch.tensor([1.,1.]);x[2,137]=1.;x[2,139]=1.
        self.assertEqual(previous_classes(x).tolist(),[-1,16,4])

    def test_frozen_teacher_has_no_grad_and_unknown_history_gets_no_prior(self):
        torch.manual_seed(1);model=MotionCorrector();x=torch.zeros(2,144)
        x[1,136]=1.;x[1,139]=1.;logits=torch.randn(2,17,requires_grad=True)
        output=model(x,torch.tensor([[0,166],[4,175]]),logits)
        self.assertTrue(torch.equal(output[0],logits[0]))
        delta=output[1]-logits[1];self.assertAlmostEqual(float(delta[0].detach()),1.5,places=5)
        output.sum().backward();self.assertIsNone(logits.grad)
        self.assertIsNotNone(model.residual[-1].weight.grad)

    def test_baseline_copy_cannot_pass_change_retention_by_accuracy_alone(self):
        truth=np.array([0,0,1,2]);previous=np.array([0,0,0,0]);hero=np.array([166]*4)
        baseline=direction_summary(truth,previous,previous,hero)
        teacher=direction_summary(truth,truth,previous,hero)
        verdict=promotion_check(baseline,teacher)
        self.assertFalse(verdict['passed']);self.assertEqual(len(verdict['reasons']),3)

    def test_unknown_labels_excluded_and_heroes_remain_separate(self):
        r=direction_summary([-1,0,4],[16,0,0],[-1,0,0],[107,107,175])
        self.assertEqual(r['all']['labeled'],2);self.assertEqual(r['all']['paired'],2)
        self.assertEqual(r['by_hero']['107']['labeled'],1)


if __name__=='__main__':unittest.main()
