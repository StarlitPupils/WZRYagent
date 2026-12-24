import json
from pathlib import Path
import tempfile
import unittest

from hok_ai.game_stream import ResourceTimeline, replay_recording

FIXTURE = Path(__file__).parent/'fixtures/hks3-training-frame.bin'


def observation(sequence, hp, counter, *, identity=7, generation=1, status='read', issue=0, config=266010):
    return {'session_id': 1, 'sequence': sequence, 'clock_domain': 'android_CLOCK_MONOTONIC',
            'groups': [{'kind': 'resources', 'status': status}], 'entities': [
                {'kind': 'resources', 'id': identity, 'config_id': config, 'related_actor_id': 99,
                 'local_slot_generation': generation, 'observed_guest_ns': sequence*100_000_000,
                 'hp': hp, 'issues': issue, 'resource_timer': {'counter_ms': counter,
                 'configured_interval_ms': 90000, 'respawn_remaining_seconds': None}}]}


class ResourceTimelineTests(unittest.TestCase):
    def test_missing_health_keeps_observed_respawn_counter_and_return_event(self):
        tracker = ResourceTimeline()
        tracker.apply(observation(1, 100, 90000))
        zero = tracker.apply(observation(2, 0, 90000))
        self.assertEqual(zero['game_events'][0]['type'], 'resource_health_reached_zero')
        frame = tracker.apply(observation(3, None, 89900, issue=1))
        entity = frame['entities'][0]
        self.assertEqual(entity['resource_lifecycle']['phase'], 'respawn_countdown_observed')
        self.assertEqual(entity['resource_timer']['respawn_remaining_seconds'], 89.9)
        self.assertIsNone(entity['hp'])
        frame = tracker.apply(observation(4, 100, 90000))
        self.assertEqual({event['type'] for event in frame['game_events']},
                         {'resource_positive_health_returned', 'resource_timer_reset'})
        self.assertIsNone(frame['entities'][0]['resource_lifecycle']['respawn_remaining_seconds'])

    def test_joining_mid_countdown_does_not_invent_death(self):
        frame = ResourceTimeline().apply(observation(1, None, 50000))
        self.assertEqual(frame['entities'][0]['resource_lifecycle']['phase'], 'countdown_without_zero_health_anchor')
        self.assertIsNone(frame['entities'][0]['resource_lifecycle']['respawn_remaining_seconds'])
        self.assertEqual(frame['game_events'], [])

    def test_read_failure_session_identity_and_gap_reset_evidence(self):
        for change in ('group', 'session', 'generation', 'config', 'gap', 'torn', 'backwards', 'interval'):
            with self.subTest(change=change):
                tracker = ResourceTimeline();tracker.apply(observation(1, 0, 80000))
                next_frame = observation(2, None, 79900)
                if change == 'group':
                    tracker.apply(observation(2, None, 79950, status='read_failed'))
                    next_frame = observation(3, None, 79900)
                elif change == 'session': next_frame['session_id'] = 2
                elif change == 'generation': next_frame['entities'][0]['local_slot_generation'] = 2
                elif change == 'config': next_frame['entities'][0]['config_id'] = 266011
                elif change == 'gap': next_frame['entities'][0]['observed_guest_ns'] += 3_000_000_000
                elif change == 'torn': next_frame['entities'][0]['issues'] = 2
                elif change == 'backwards': next_frame['sequence'] = 1
                elif change == 'interval': next_frame['entities'][0]['resource_timer']['configured_interval_ms'] = 100000
                tracker.apply(next_frame)
                self.assertIsNone(next_frame['entities'][0]['resource_lifecycle']['respawn_remaining_seconds'])

    def test_counter_reset_and_disappearance_do_not_reuse_zero_anchor(self):
        tracker = ResourceTimeline();tracker.apply(observation(1, 0, 50000))
        frame = tracker.apply(observation(2, None, 90000))
        self.assertIsNone(frame['entities'][0]['resource_lifecycle']['respawn_remaining_seconds'])
        empty = observation(3, None, 89000);empty['entities'] = []
        tracker.apply(empty)
        frame = tracker.apply(observation(4, None, 89000))
        self.assertIsNone(frame['entities'][0]['resource_lifecycle']['respawn_remaining_seconds'])

    def test_zero_timer_does_not_assert_respawn(self):
        tracker = ResourceTimeline();tracker.apply(observation(1, 0, 100))
        frame = tracker.apply(observation(2, None, 0))
        self.assertEqual(frame['entities'][0]['resource_lifecycle']['phase'], 'timer_elapsed_health_unconfirmed')
        self.assertEqual(frame['game_events'], [])

    def test_real_frame_replay_and_truncation(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'replay'
            report = replay_recording(FIXTURE, output)
            self.assertEqual(report['frames'], 1)
            latest = json.loads(output.with_suffix('.latest.json').read_text(encoding='utf-8'))
            self.assertTrue(any('resource_lifecycle' in e for e in latest['entities'] if e['kind']=='resources'))
            broken = Path(directory)/'truncated.hks';broken.write_bytes(FIXTURE.read_bytes()[:-1])
            with self.assertRaises(ValueError): replay_recording(broken, output)
            same = output.with_suffix('.latest.json');same.write_bytes(FIXTURE.read_bytes())
            with self.assertRaises(ValueError): replay_recording(same, output)


if __name__ == '__main__':
    unittest.main()
