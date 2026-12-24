from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch

from hok_ai.bot_candidate_eval import purged_splits,action_weights,metrics,validation_score,fit,candidate_rejections,combined_caches
from hok_ai.bot_reward_training import NativeActorValue,NativeShadow,tensors,continuous
from hok_ai.bot_reward import ACTIONS
import test_bot_reward as fixtures


class CandidateEvaluationTests(unittest.TestCase):
    def rows(self):
        return fixtures.NativeCandidateTests().samples()

    def test_multiple_cache_batches_keep_source_provenance(self):
        first=self.rows();second=deepcopy(first)
        for row in second:row['source_run']='another-original-run'
        with patch('hok_ai.bot_candidate_eval.cached_streams',side_effect=[([first],[{'sha256':'a'}]),([second],[{'sha256':'b'}])]):
            streams,provenance=combined_caches(['cache-one','cache-two'])
        self.assertEqual(len(streams),2);self.assertEqual(len(provenance),2)
        _,report=purged_splits(streams);self.assertEqual(len(report['groups']),2)

    def test_overlapping_caches_and_repeated_directory_rejected(self):
        with self.assertRaisesRegex(ValueError,'distinct'):combined_caches(['cache-one','cache-one'])
        with patch('hok_ai.bot_candidate_eval.cached_streams',side_effect=[([self.rows()],[]),([self.rows()],[])]):
            with self.assertRaisesRegex(ValueError,'Overlapping'):combined_caches(['cache-one','cache-two'])

    def test_both_views_share_same_boundaries_and_purge(self):
        first=self.rows();second=deepcopy(first)
        for row in second:row['agent']='roam';row['role_id']=4
        split,report=purged_splits([first,second])
        self.assertEqual(report['purge_ms'],2000)
        assignment={}
        for part,rows in split.items():
            for row in rows:
                tick=row['from_tick_ms']
                if tick in assignment:self.assertEqual(assignment[tick],part)
                assignment[tick]=part
        self.assertGreaterEqual(min(r['from_tick_ms'] for r in split['validation'])-max(r['to_tick_ms'] for r in split['train']),2000)
        self.assertGreaterEqual(min(r['from_tick_ms'] for r in split['test'])-max(r['to_tick_ms'] for r in split['validation']),2000)
        self.assertFalse(report['independent_matches'])

    def test_clock_reset_episodes_are_separate_groups(self):
        first=self.rows();second=deepcopy(first)
        for r in first:r['dataset_episode_index']=0
        for r in second:r['dataset_episode_index']=1
        split,report=purged_splits([first,second]);self.assertEqual(len(report['groups']),2)
        self.assertFalse(report['legacy_missing_episode_index'])
        self.assertEqual({r['dataset_episode_index'] for r in split['test']},{0,1})

    def test_duplicates_and_inadequate_purge_rejected(self):
        with self.assertRaisesRegex(ValueError,'Duplicate'):purged_splits([self.rows(),self.rows()])
        with self.assertRaises(ValueError):purged_splits([self.rows()],purge_ms=500)

    def test_returns_cannot_cross_episode_marker_even_if_other_fields_match(self):
        rows=self.rows();self.assertTrue(continuous(rows[0],rows[1]))
        rows[0]['dataset_episode_index']=0;rows[1]['dataset_episode_index']=1
        self.assertFalse(continuous(rows[0],rows[1]))

    def test_class_weights_use_only_training_labels_and_bound_rare_actions(self):
        labels=torch.tensor([1]*99+[6]);weights,counts=action_weights(labels)
        self.assertGreater(float(weights[6]),float(weights[1]))
        self.assertLessEqual(float(weights[6]),4.)
        self.assertEqual(float(weights[8]),0.);self.assertEqual(int(counts[6]),1)

    def test_per_action_metrics_expose_majority_collapse(self):
        model=NativeActorValue()
        with torch.no_grad():
            for p in model.parameters():p.zero_()
            model.action.bias[1]=10
        rows=self.rows();data=tensors(rows,torch.zeros(len(rows)).numpy());weights,_=action_weights(data[2])
        result=metrics(model,data,weights,majority=1)
        self.assertEqual(result['macro_recall'],.5)
        self.assertEqual(result['per_action']['ATTACK']['recall'],0.)
        self.assertEqual(result['per_action']['MOVE']['predicted'],80)
        self.assertIsNone(result['per_action']['RECALL']['recall'])
        _,counts=action_weights(data[2])
        reasons=candidate_rejections({'test':result},{'test':result},counts)
        self.assertTrue(any('supported_action_recall_below_ten_percent:ATTACK'==r for r in reasons))

    def test_early_selection_keeps_best_validation_and_never_promotes(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'candidate';report=fit([self.rows()],output,device='cpu',epochs=3,batch_size=32)
            self.assertEqual(report['deployment'],'shadow_only');self.assertFalse(report['deployment_approved'])
            self.assertIn('independent_match_evaluation_missing',report['rejection_reasons'])
            self.assertFalse(report['all_five_roles_observed_in_training'])
            self.assertEqual(sum(report['role_sample_counts']['train'].values()),report['samples']['train'])
            self.assertTrue(any(r.startswith('training_roles_missing:') for r in report['rejection_reasons']))
            scores=[validation_score(report['before']['validation'])]+[h['selection_score'] for h in report['history']]
            self.assertAlmostEqual(validation_score(report['after']['validation']),min(scores),places=5)
            shadow=NativeShadow(output/'candidate.pt')
            self.assertFalse(shadow.predict(self.rows()[0]['features'],1)['controls_device'])


if __name__=='__main__':unittest.main()
