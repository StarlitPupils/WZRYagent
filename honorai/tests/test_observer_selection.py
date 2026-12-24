import json
from pathlib import Path
import tempfile
import unittest
import importlib.util
import sys
from unittest.mock import patch
from hok_ai.atomic_json import save
from hok_ai.observer_selection import ready_segments,optimizer_intake
from hok_ai.observer_continuation import continuation_partition


class ObserverSelectionTests(unittest.TestCase):
    def test_prepare_cli_holdout_returns_before_dataset_or_gpu_creation(self):
        script=Path(__file__).resolve().parents[1]/'scripts/prepare-professional-shadow-training.py'
        spec=importlib.util.spec_from_file_location('_prepare_holdout_test',script)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'capture';source.mkdir();(root/'.runtime').mkdir()
            save(root/'.runtime/current-bot-training.json',{'control':{'source':str(source)}})
            save(source/'config.json',dict(spectator_training_group='heldout',
                spectator_partition_reservation=dict(group='heldout',partition='validation')))
            with patch.object(module,'ROOT',root),patch.object(module,'launch') as launch,\
                    patch.object(sys,'argv',['prepare','--source',str(source),'--epochs','1']):
                module.main()
            launch.assert_not_called()
            self.assertFalse((root/'runs').exists())
            self.assertEqual(json.loads((root/'.runtime/professional-training-preparation.json').read_text())['status'],
                'heldout_capture_evaluation_only')

    def test_holdout_intake_never_triggers_optimizer_and_bad_metadata_fails_closed(self):
        self.assertTrue(optimizer_intake({}))
        for part in ('train','validation','test'):
            cfg=dict(spectator_training_group='original-group',spectator_partition_reservation=dict(group='original-group',partition=part))
            self.assertEqual(optimizer_intake(cfg),part=='train')
            cfg['spectator_partition_reservation']['group']='different-group'
            with self.assertRaises(ValueError):optimizer_intake(cfg)
        for bad in ({},[],{'partition':'unknown','group':'original-group'}):
            with self.assertRaises(ValueError):optimizer_intake(dict(spectator_partition_reservation=bad))
    def test_unavailable_or_partial_manifest_is_deferred_and_never_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'observer/matches/000001';folder.mkdir(parents=True)
            for content in ('{}','{','null',json.dumps({'match_index':1,'status':'closed'})):
                (folder/'manifest.json').write_text(content)
                selected,pending=ready_segments(root)
                self.assertEqual(selected,[]);self.assertEqual(len(pending),1)
            save(folder/'manifest.json',dict(match_index=1,status='closed',first_tick_ms=0,last_tick_ms=600000))
            for i in range(1,4):
                path=root/'observer/consistency-audits'/f'match-000001-check-{i}'/'report.json';path.parent.mkdir(parents=True)
                save(path,dict(status='passed'))
            self.assertEqual(len(ready_segments(root)[0]),1)
            (root/'observer/consistency-audits/match-000001-check-2/report.json').write_text('{')
            self.assertFalse(ready_segments(root)[0])

    def test_stopped_continuation_preserves_reserved_group_and_rejects_reassignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'runs/old/capture';source.mkdir(parents=True);(root/'.runtime').mkdir()
            record=dict(group=str(source.resolve()),partition='validation')
            save(source/'config.json',dict(observation_mode='spectator',execute_control=False,
                spectator_training_group=record['group'],spectator_partition_reservation=record))
            save(source/'summary.json',dict(execute=False,frames=10))
            path=root/'.runtime/spectator-partitions.json';save(path,dict(captures={record['group']:record}))
            self.assertEqual(continuation_partition(root,source)['partition'],'validation')
            self.assertFalse(continuation_partition(root,source)['new_original_match_independence_claimed'])
            save(path,dict(captures={record['group']:{**record,'partition':'test'}}))
            with self.assertRaisesRegex(ValueError,'differs'):continuation_partition(root,source)
