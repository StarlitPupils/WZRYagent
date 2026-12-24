import copy
import json
from pathlib import Path
import tempfile
import unittest
from hok_ai.observer_training_recipe import recipe,seed_reclassification
from hok_ai.bot_observer_training import unique_transitions,publish_checkpoint,checkpoint_digest
import hashlib


class RecipeTests(unittest.TestCase):
    def test_old_authorized_group_receipt_is_hash_checked_and_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'.runtime').mkdir();source=root/'source';source.mkdir();output=root/'output';output.mkdir()
            receipt=root/'.runtime/receipt.json'
            receipt.write_text(json.dumps(dict(schema='observer-partition-reclassification-v1',user_authorized=True,
                authorization_text='approved old group only',from_partition='validation',to_partition='train',group='old-group')))
            reference={'path':str(receipt),'sha256':hashlib.sha256(receipt.read_bytes()).hexdigest()}
            (source/'config.json').write_text(json.dumps(dict(partition_reclassification=reference)))
            (output/'latest-training.json').write_text(json.dumps(dict(loaded_observation_sources=[dict(source=str(source))])))
            self.assertEqual(seed_reclassification(root,output/'candidate.pt'),reference)
            receipt.write_text('{}')
            with self.assertRaisesRegex(ValueError,'hash changed'):seed_reclassification(root,output/'candidate.pt')

    def test_published_snapshot_survives_next_atomic_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);first=root/'first.pt';second=root/'second.pt';latest=root/'latest.pt'
            first.write_bytes(b'original immutable batch');second.write_bytes(b'next immutable batch')
            publish_checkpoint(first,latest)
            self.assertEqual(checkpoint_digest(latest),hashlib.sha256(first.read_bytes()).hexdigest())
            publish_checkpoint(second,latest)
            self.assertEqual(first.read_bytes(),b'original immutable batch')
            self.assertEqual(latest.read_bytes(),second.read_bytes())

    def test_exact_overlap_removed_and_conflicts_rejected(self):
        row=dict(match_id='a',actor_identity=[1,2,3,4],role_id=1,from_tick_ms=100,to_tick_ms=200,features=[0.]*128)
        unique,count=unique_transitions([row,copy.deepcopy(row)])
        self.assertEqual(len(unique),1);self.assertEqual(count,1)
        changed=copy.deepcopy(row);changed['features'][0]=1.
        with self.assertRaisesRegex(ValueError,'conflicting'):unique_transitions([row,changed])

    def test_recipe_preserves_source_cache_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'configs').mkdir();source=root/'source';source.mkdir()
            history=root/'history';history.mkdir();output=root/'output';output.mkdir()
            houtput=root/'history-output';houtput.mkdir()
            (root/'configs/observer_training_defaults.json').write_text(json.dumps(dict(architecture='interaction-large',replay_history_from_seed=True)))
            (source/'config.json').write_text(json.dumps(dict(demonstration_history_sources=[dict(source=str(history),output=str(houtput))])))
            (history/'config.json').write_text('{}')
            (output/'latest-training.json').write_text(json.dumps(dict(loaded_observation_sources=[dict(source=str(source)),dict(source=str(history))])))
            opts,items=recipe(root,output/'latest-candidate.pt')
            self.assertEqual(opts,dict(architecture='interaction-large'))
            self.assertEqual(items,[dict(source=str(source),output=str(output)),dict(source=str(history),output=str(houtput))])

            # A stronger older weight seed must not silently drop newer data.
            old=root/'older-weight-seed';old.mkdir()
            (old/'latest-training.json').write_text('{"loaded_observation_sources": []}')
            separated_options,separated=recipe(root,old/'candidate.pt',history_checkpoint=output/'latest-candidate.pt')
            self.assertEqual(separated_options,opts)
            self.assertEqual(separated,items)
            self.assertEqual(recipe(root,old/'candidate.pt')[1],[])

    def test_explicit_history_is_not_silently_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,'history enabled'):
                recipe(tmp,history_checkpoint=Path(tmp)/'candidate.pt')

    def test_weighted_replay_continues_with_source_tiers_and_budgets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'configs').mkdir();primary=root/'primary';primary.mkdir();output=root/'output';output.mkdir()
            (root/'configs/observer_training_defaults.json').write_text(json.dumps(dict(architecture='interaction-large',replay_history_from_seed=True)))
            bindings=[]
            for i in range(10):
                source=root/f'old-{i}';source.mkdir();(source/'config.json').write_text('{}')
                bindings.append(dict(source=str(source),output=str(root/f'cache-{i}'),experience_tier='historical',
                    maximum_teacher_rows=180000,maximum_friendly_rows=90000))
            policy=dict(schema='observer-experience-replay-v1',primary_tier='professional',target_training_mass=dict(professional=.8,historical=.2))
            (primary/'config.json').write_text(json.dumps(dict(experience_replay=policy,demonstration_history_sources=bindings)))
            (output/'latest-training.json').write_text(json.dumps(dict(loaded_observation_sources=[dict(source=str(primary))]+bindings)))
            (output/'training-options.json').write_text(json.dumps(dict(maximum_teacher_rows_per_source=180000,maximum_friendly_rows_per_source=90000)))
            opts,history=recipe(root,output/'latest-candidate.pt')
            self.assertEqual(len(history),11);self.assertEqual(history[0]['experience_tier'],'professional')
            self.assertEqual(history[1]['experience_tier'],'historical');self.assertEqual(opts['maximum_teacher_rows_per_source'],180000)
