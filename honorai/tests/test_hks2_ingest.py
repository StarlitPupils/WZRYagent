from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hok_ai.game_stream import decode_frame
from hok_ai.hks2_ingest import HKS2ObservationStore, capture_observations, replay_packets, ROOT


class HKS2IngestTests(unittest.TestCase):
    def setUp(self):
        self.raw = (ROOT/'tests/fixtures/hks2-training-frame.bin').read_bytes()
        self.frame = decode_frame(self.raw)
        self.roster = json.loads((ROOT/'configs/mumu_room.json').read_text(encoding='utf-8'))
        self.config = json.loads((ROOT/'configs/hks2_ingest.json').read_text(encoding='utf-8'))

    def advance(self, frame):
        result = deepcopy(frame)
        result['sequence'] += 1
        result['collector_start_guest_ns'] = frame['collector_end_guest_ns'] + 1
        result['collector_end_guest_ns'] = result['collector_start_guest_ns'] + 100
        return result

    def test_hks4_preserves_client_fields_without_claiming_full_vision(self):
        frame=decode_frame((ROOT/'tests/fixtures/hks4-training-frame.bin').read_bytes())
        record=HKS2ObservationStore(self.roster).append(frame)
        self.assertEqual(record['snapshot'],frame)
        self.assertIn('hero_visibility_unknown',record['quality']['semantic_blockers'])
        self.assertTrue(any(e['client_buffs'] for e in record['snapshot']['entities']))

    def test_lossless_unknown_fields_and_sentinels(self):
        self.frame['future_producer_field'] = {'unknown': [None, 0]}
        record = HKS2ObservationStore(self.roster).append(self.frame)
        self.assertEqual(record['snapshot'], self.frame)
        self.frame['future_producer_field']['unknown'].append(1)
        self.assertEqual(record['snapshot']['future_producer_field']['unknown'], [None, 0])
        self.assertFalse(record['quality']['policy_ready'])
        self.assertEqual(record['quality']['hero_placement_counts']['off_map_sentinel'], 6)
        for entity in record['snapshot']['entities']:
            self.assertIsNone(entity['alive'])
            self.assertIsNone(entity['visibility'])
        self.assertIn('world_coordinate_transform_unverified', record['quality']['semantic_blockers'])

    def test_roster_annotation_is_expected_binding_only(self):
        hero = next(e for e in self.frame['entities'] if e['kind'] == 'heroes')
        hero.update(camp=1, config_id=166, placement_hint='off_map_sentinel')
        record = HKS2ObservationStore(self.roster).append(self.frame)
        annotation = next(a for a in record['entity_annotations'] if a['id'] == hero['id'] and a['kind'] == 'heroes')
        self.assertEqual(annotation['expected_roster_slot'], 'blue_clash')
        self.assertIsNone(record['snapshot']['entities'][0]['alive'])

    def test_duplicate_sequence_and_regressed_clocks_rejected(self):
        store = HKS2ObservationStore(self.roster)
        self.frame['host_receive_perf_ns'] = 100
        store.append(self.frame)
        for change in ('sequence', 'guest', 'host', 'source'):
            frame = self.advance(self.frame)
            if change == 'sequence':
                frame['sequence'] = self.frame['sequence']
            elif change == 'guest':
                frame['collector_start_guest_ns'] = self.frame['collector_end_guest_ns'] - 1
            elif change == 'host':
                frame['host_receive_perf_ns'] = 99
            else:
                frame['source'] += 1
            with self.subTest(change=change), self.assertRaises(ValueError):
                store.append(frame)
        self.assertEqual(len(store.history), 1)

    def test_session_and_slot_generations_do_not_merge(self):
        store = HKS2ObservationStore(self.roster, capacity=2)
        store.append(self.frame)
        following = self.advance(self.frame)
        following['entities'][0]['local_slot_generation'] += 1
        record = store.append(following)
        self.assertEqual(record['quality']['observation_lineages_added'], 1)
        self.assertEqual(record['quality']['observation_lineages_removed'], 1)
        self.assertTrue(record['entity_annotations'][0]['new_observation_lineage'])
        new_session = deepcopy(self.frame)
        new_session['session_id'] += 1
        new_session['sequence'] = 1
        self.assertTrue(store.append(new_session)['quality']['session_changed'])
        self.assertEqual(len(store.history), 1)
        with self.assertRaises(ValueError):
            store.append(self.advance(following))

    def test_wire_replay_and_truncation(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'frames.hks2'
            path.write_bytes(self.raw + self.raw)
            self.assertEqual(list(replay_packets(path)), [self.frame, self.frame])
            for raw in (self.raw[:-1], self.raw + self.raw[:20]):
                path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    list(replay_packets(path))

    def test_existing_output_refused_before_connect(self):
        with tempfile.TemporaryDirectory() as temporary, patch('hok_ai.hks2_ingest.GameClient') as client:
            with self.assertRaises(FileExistsError):
                capture_observations(self.config, Path(temporary))
            client.assert_not_called()

    def test_disconnect_preserves_completed_frames_and_report(self):
        frame = deepcopy(self.frame)
        frame.update(request_round_trip_ms=2.0, host_receive_perf_ns=100)
        with tempfile.TemporaryDirectory() as temporary, patch('hok_ai.hks2_ingest.GameClient') as client:
            client.return_value.__enter__.return_value.pull.side_effect = [(frame, self.raw), ConnectionError('test disconnect')]
            output = Path(temporary)/'new-capture'
            with self.assertRaises(ConnectionError):
                capture_observations(self.config, output, seconds=1, hz=240)
            report = json.loads((output/'report.json').read_text(encoding='utf-8'))
            self.assertEqual(report['status'], 'interrupted')
            self.assertEqual(report['frames'], 1)
            self.assertFalse(report['producer_restarted'])
            self.assertEqual(list(replay_packets(output/'frames.hks2')), [self.frame])
            self.assertEqual(len((output/'observations.jsonl').read_text(encoding='utf-8').splitlines()), 1)


if __name__ == '__main__':
    unittest.main()
