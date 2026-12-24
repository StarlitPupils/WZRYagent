from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import torch
from test_bot_observer import example_rows
from hok_ai.observer_replay import (replay_policy,tag_rows,compatibility_audit,experience_weights,merge_registry)
from hok_ai.bot_observer_training import unique_transitions,make_windows,train_once,losses,tensor_batch
from hok_ai.bot_storage import open_text


POLICY=dict(schema='observer-experience-replay-v1',primary_tier='professional',
    target_training_mass=dict(professional=.8,historical=.2))


class ReplayTests(unittest.TestCase):
    def test_volume_does_not_override_professional_priority_and_holdouts_do_not_set_weights(self):
        pro=example_rows(20,'pro');old=example_rows(80,'old');held=example_rows(40,'held')
        tag_rows(pro,'professional');tag_rows(old,'historical');tag_rows(held,'historical')
        rows=pro+old+held;windows=make_windows(rows)
        train=[i for i,w in enumerate(windows) if rows[w[-1]]['match_id']!='held']
        factors,report=experience_weights(rows,windows,train,[1.]*6,POLICY)
        self.assertGreater(factors['professional'],factors['historical'])
        self.assertAlmostEqual(report['effective_mass_after_role_balance']['professional'],.8)
        self.assertAlmostEqual(report['effective_mass_after_role_balance']['historical'],.2)
        self.assertEqual(sum(report['eligible_train_windows'].values()),len(train))
        # Conflicting directions make the relative training gradient observable.
        batch=list(tensor_batch(pro+old,make_windows(pro+old),[0,5],torch.device('cpu')))
        batch[4]=torch.tensor([0,1]);outputs=tuple(torch.zeros(2,n,requires_grad=True) for n in (17,7,7,3))
        losses(outputs,tuple(batch),torch.ones(7),example_weights=torch.tensor([4.,1.])).backward()
        self.assertAlmostEqual(float(outputs[0].grad[0].abs().sum()/outputs[0].grad[1].abs().sum()),4.,places=4)

    def test_compatibility_preserves_unknowns_and_true_hero_and_refuses_bad_layout(self):
        rows=example_rows(2);tag_rows(rows,'historical');before=deepcopy(rows)
        report=compatibility_audit(rows)
        self.assertEqual(rows,before);self.assertGreater(report['unknown_skill_labels']['historical'],0)
        for field,value in [('features',[0.]*127),('slot_order',[0,1,2,3,4,5,6]),
                ('actor_identity',[1,2,175,2]),('skill_transition_known',[0]*7)]:
            changed=deepcopy(rows);changed[0][field]=value
            with self.assertRaises(ValueError):compatibility_audit(changed)

    def test_dedup_keeps_professional_provenance_and_still_rejects_changed_labels(self):
        old=example_rows(1);pro=deepcopy(old);tag_rows(old,'historical');tag_rows(pro,'professional')
        rows,duplicates=unique_transitions(old+pro,experience_priority=True)
        self.assertEqual(duplicates,1);self.assertEqual(rows[0]['training_experience_tier'],'professional')
        changed=deepcopy(pro);changed[0]['skill_transition_known'][0]=not changed[0]['skill_transition_known'][0]
        with self.assertRaisesRegex(ValueError,'conflicting'):unique_transitions(rows+changed,experience_priority=True)

    def test_policy_and_registry_conflicts_fail_closed(self):
        self.assertEqual(replay_policy({'experience_replay':POLICY}),POLICY)
        bad=deepcopy(POLICY);bad['target_training_mass']={'professional':.2,'historical':.8}
        with self.assertRaises(ValueError):replay_policy({'experience_replay':bad})
        with self.assertRaises(ValueError):merge_registry({'match':'test'},{'match':'train'})

    def test_actual_training_replays_legacy_rows_without_promoting_legacy_holdouts(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'professional';old=root/'old';cache=root/'old-cache';output=root/'output'
            output.mkdir();cache.mkdir()
            for path,rows in ((source,example_rows(180,'pro')),
                    (old,example_rows(180,'old')+example_rows(40,'held-val')+example_rows(40,'held-test'))):
                directory=path/'observer/matches';directory.mkdir(parents=True)
                with open_text(path/'observer/demonstrations.jsonl.zst','xt') as stream:
                    for row in rows:stream.write(json.dumps(row)+'\n')
                for match_id in {r['match_id'] for r in rows}:
                    match=directory/match_id;match.mkdir()
                    (match/'manifest.json').write_text(json.dumps(dict(observer_match_id=match_id,status='closed',records=0)))
                    (match/'index.jsonl').write_text('')
            (cache/'state.json').write_text(json.dumps(dict(match_splits={'old':'train','held-val':'validation','held-test':'test','pro':'train'})))
            (source/'config.json').write_text(json.dumps(dict(experience_replay=POLICY,
                demonstration_history_sources=[dict(source=str(old),output=str(cache),experience_tier='historical')])))
            result=train_once(source,output,torch.device('cpu'),epochs=1)
            self.assertEqual(result['match_splits']['held-val'],'validation')
            self.assertEqual(result['match_splits']['held-test'],'test')
            self.assertEqual(result['experience_replay']['eligible_train_windows'],dict(historical=165,professional=165))
            self.assertEqual(result['windows'],dict(train=330,validation=25,test=25))
            self.assertTrue(result['all_validation_and_test_samples_unweighted'])
            audit=json.loads((output/'replay-compatibility.json').read_text())
            self.assertEqual(audit['rows_by_tier'],dict(historical=260,professional=180))
            self.assertFalse(result['controls_device'])


if __name__=='__main__':unittest.main()
