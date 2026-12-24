import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from hok_ai.observer_reclassification import load_receipt,reclassify_rows,reclassify_registry
from hok_ai.bot_observer_training import assign_splits


class ReclassificationTests(unittest.TestCase):
    def test_explicit_receipt_moves_whole_group_without_changing_raw_rows_or_other_holdouts(self):
        receipt={'group':'a','receipt_sha256':'verified'}
        rows=[dict(match_id=m,observation_mode='spectator',training_split_group=g,
            prospective_training_partition='validation',features=[1.,2.]) for m,g in [('a1','a'),('a2','a'),('b1','b')]]
        original=copy.deepcopy(rows)
        registry={'spectator-group:a':'validation','a1':'validation','a2':'validation',
            'spectator-group:b':'validation','b1':'validation'}
        migrated=reclassify_rows(rows,receipt);reclassify_registry(migrated,registry,receipt)
        assign_splits(migrated,registry)
        self.assertEqual(rows,original)
        self.assertEqual([r['prospective_training_partition'] for r in migrated],['train','train','validation'])
        self.assertEqual(registry['a1'],'train');self.assertEqual(registry['a2'],'train')
        self.assertEqual(registry['b1'],'validation')
        self.assertEqual(reclassify_rows(migrated,receipt),migrated)
        with self.assertRaises(ValueError):assign_splits(original,registry)
        registry['a1']='test'
        with self.assertRaises(ValueError):reclassify_registry(migrated,registry,receipt)

    def test_receipt_is_hash_pinned_and_cannot_reclassify_a_test_partition(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'.runtime').mkdir();path=root/'.runtime/receipt.json'
            value=dict(schema='observer-partition-reclassification-v1',user_authorized=True,
                authorization_text='explicit user instruction',group='a',from_partition='validation',to_partition='train')
            def publish():
                path.write_text(json.dumps(value),encoding='utf-8')
                return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            reference=publish();self.assertEqual(load_receipt(root,reference)['group'],'a')
            path.write_text('{}',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'hash changed'):load_receipt(root,reference)
            value['from_partition']='test'
            with self.assertRaises(ValueError):load_receipt(root,publish())

