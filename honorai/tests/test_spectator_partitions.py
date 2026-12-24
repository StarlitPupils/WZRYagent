import copy
import json
from pathlib import Path
import tempfile
import unittest
from hok_ai.spectator_partitions import reserve_capture
from hok_ai.bot_observer_training import assign_splits
from hok_ai.spectator_observation import SpectatorObservation
from test_spectator_observation import spectator_rows,spectator_frame


class ProspectivePartitionTests(unittest.TestCase):
    def test_priority_evaluation_sessions_are_consumed_once_and_leave_history_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);reserve_capture(root,root/'runs/original')
            path=root/'.runtime/spectator-partitions.json';state=json.loads(path.read_text())
            original=copy.deepcopy(state['captures']);state['priority_reservations']=[
                dict(partition='validation',purpose='fresh professional validation'),dict(partition='test',purpose='sealed professional test')]
            path.write_text(json.dumps(state))
            self.assertEqual(reserve_capture(root,root/'runs/new-validation')['partition'],'validation')
            self.assertEqual(reserve_capture(root,root/'runs/new-test')['partition'],'test')
            state=json.loads(path.read_text());self.assertEqual(state['priority_reservations'],[])
            for key,value in original.items():self.assertEqual(state['captures'][key],value)
            state['priority_reservations']=[dict(partition='train',purpose='unsupported priority')]
            path.write_text(json.dumps(state));before=path.read_bytes()
            with self.assertRaises(ValueError):reserve_capture(root,root/'runs/invalid')
            self.assertEqual(path.read_bytes(),before)

    def test_future_sessions_are_reserved_before_creation_and_existing_capture_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);parts=[]
            for i in range(7):
                source=root/'runs'/str(i);record=reserve_capture(root,source);parts.append(record['partition'])
                self.assertFalse(source.exists());self.assertTrue(record['reserved_before_capture_creation'])
                self.assertFalse(record['original_replay_identity_disjoint_verified'])
                with self.assertRaises(ValueError):reserve_capture(root,source)
                source.mkdir(parents=True)
                with self.assertRaises(ValueError):reserve_capture(root,source)
            self.assertEqual(parts,['validation','test','train','train','validation','test','train'])
            with self.assertRaises(ValueError):reserve_capture(root,root.parent/'outside-capture')

    def test_reserved_partition_covers_whole_session_and_cannot_relabel_history(self):
        rows=spectator_rows(2);rows[1]['match_id']='another-match'
        for row in rows:row['prospective_training_partition']='validation'
        registry=assign_splits(rows,{})
        self.assertEqual(set(registry.values()),{'validation'})
        changed=copy.deepcopy(rows);changed[0]['prospective_training_partition']='train'
        with self.assertRaisesRegex(ValueError,'cannot be changed'):assign_splits(changed,registry)
        trained={'spectator-group:session-a':'train'}
        with self.assertRaises(ValueError):assign_splits(rows,trained)
        rows[0]['prospective_training_partition']='invalid'
        with self.assertRaises(ValueError):assign_splits(rows,{})

    def test_partition_annotation_preserves_native_wire_fields(self):
        frame,_,_=spectator_frame();before=copy.deepcopy(frame)
        observer=SpectatorObservation('future',partition='test');observer.annotate(frame)
        self.assertEqual(frame['match_clock'],before['match_clock'])
        self.assertEqual(frame['entities'],before['entities'])
        self.assertEqual(frame['spectator_observation']['prospective_training_partition'],'test')


if __name__=='__main__':unittest.main()
