import copy
import unittest

from hok_ai.hero_position_evidence import HeroPositionConsistency, hero_position_evidence
from hok_ai.paired_state_index import project_alignment_frame
from test_snapshot_phase import phase_fixture


def frames(numbers=(11, 11, 12)):
    states, commands = phase_fixture(numbers)
    for i, state in enumerate(states):
        frame = state['frame']
        frame['entities'] = [frame['entities'][0]]
        frame['entities'][0].update(config_id=166, validity=15, issues=17, position_backend=1,
             placement_hint='world_coordinate_candidate', observed_guest_ns=104 + i * 100,
             managed_observed_guest_ns=98 + i * 100, local_slot_generation=1,
             position_raw=[10, 0, 20])
    return states


class HeroPositionReadTests(unittest.TestCase):
    def test_row_read_envelope_and_binding_evidence_are_not_absolute_truth(self):
        frame = frames()[0]['frame']
        row = hero_position_evidence(frame)['heroes'][0]
        self.assertTrue(row['read_envelope_checked'])
        self.assertTrue(row['eligible_for_same_frame_comparison'])
        self.assertEqual(row['position_read_envelope_guest_ns'], [98, 104])
        for field in ('position_sample_time_exact', 'atomic_position_verified', 'world_position_verified', 'training_enabled'):
            self.assertFalse(row[field])
        # issues=17 includes an unrelated read failure; valid position evidence remains.
        self.assertEqual(row['row_evidence']['issues'], 17)

    def test_torn_or_backend_changed_rows_reject(self):
        for key, value in [('issues', 2), ('issues', 64), ('position_backend', 2),
                           ('validity', 11), ('local_slot_generation', 0)]:
            frame = frames()[0]['frame'];frame['entities'][0][key] = value
            self.assertEqual(hero_position_evidence(frame)['heroes'][0]['reason'], 'position_backend_or_row_integrity_unavailable')

    def test_missing_and_invalid_position_not_zero_filled(self):
        for value in (None, [], [True, 0, 1], [0, 0, 2**33]):
            frame = frames()[0]['frame'];frame['entities'][0]['position_raw'] = value
            row = hero_position_evidence(frame)['heroes'][0]
            self.assertEqual(row['reason'], 'position_unavailable_or_invalid')
            self.assertEqual(row['position_raw'], value)

    def test_off_map_diagnostic_rejects_without_interpreting_visibility(self):
        frame = frames()[0]['frame'];frame['entities'][0]['position_raw'] = [1000000, -100000, 1000000]
        self.assertEqual(hero_position_evidence(frame)['heroes'][0]['reason'], 'off_map_or_unclassified_position')

    def test_managed_identity_must_precede_row_end_inside_hks_interval(self):
        for key, value in [('managed_observed_guest_ns', None), ('managed_observed_guest_ns', 110),
                           ('observed_guest_ns', 1000), ('managed_observed_guest_ns', 1)]:
            frame = frames()[0]['frame'];frame['entities'][0][key] = value
            self.assertEqual(hero_position_evidence(frame)['heroes'][0]['reason'], 'hero_read_envelope_unavailable_or_reordered')

    def test_duplicate_and_mismatched_hero_identity_not_joined(self):
        for duplicate in (True, False):
            frame = frames()[0]['frame']
            if duplicate:frame['entities'].append(copy.deepcopy(frame['entities'][0]))
            else:frame['entities'][0]['config_id'] = 225
            self.assertEqual(hero_position_evidence(frame)['heroes'][0]['reason'], 'hero_identity_missing_or_ambiguous')

    def test_clock_crossing_retains_read_envelope_but_disables_comparison(self):
        frame = frames()[0]['frame']
        frame['player_binding_observation']['after'].update(game_frame_interval=[12, 12], game_tick_interval_ms=[792, 792])
        row = hero_position_evidence(frame)['heroes'][0]
        self.assertTrue(row['read_envelope_checked'])
        self.assertFalse(row['eligible_for_same_frame_comparison'])
        self.assertEqual(row['reason'], 'snapshot_phase_not_eligible')

    def test_changed_captain_generation_is_not_guessed(self):
        frame = frames()[0]['frame'];frame['player_binding_observation']['after']['players'][0]['captain_pool_generation'] += 1
        self.assertEqual(hero_position_evidence(frame)['heroes'][0]['reason'], 'hero_captain_binding_changed_or_unavailable')

    def test_compact_projection_preserves_metadata_and_recomputed_annotation(self):
        frame = frames()[0]['frame'];frame['hero_position_read_observation'] = hero_position_evidence(frame)
        projected = project_alignment_frame(frame)
        self.assertEqual(hero_position_evidence(projected), frame['hero_position_read_observation'])
        projected['entities'][0]['issues'] = 64
        self.assertEqual(frame['entities'][0]['issues'], 17)

    def test_extra_read_metadata_is_limited_to_heroes_in_compact_index(self):
        frame=frames()[0]['frame'];other=copy.deepcopy(frame['entities'][0]);other.update(kind='resources', id=999)
        frame['entities'].append(other)
        projected=project_alignment_frame(frame)
        self.assertIn('observed_guest_ns',projected['entities'][0])
        self.assertNotIn('observed_guest_ns',projected['entities'][1])


class HeroPositionConsistencyTests(unittest.TestCase):
    def test_repeated_equal_positions_and_nonadvancing_clock_are_not_faults(self):
        tracker = HeroPositionConsistency();recorded = frames()
        first = tracker.observe(recorded[0], state_index=0)
        second = tracker.observe(recorded[1], state_index=1)
        self.assertEqual(first['same_frame_comparisons'][0]['status'], 'first_observation_in_frame')
        self.assertEqual(second['same_frame_comparisons'][0]['status'], 'repeated_same_frame_position_equal')
        self.assertEqual(second['clock_advance'], 'not_advancing_observed_not_proof_of_capture_fault')
        self.assertFalse(second['source_fault_verified'])

    def test_conflict_is_retained_if_later_position_returns_to_first(self):
        recorded = frames((11, 11, 11));tracker = HeroPositionConsistency()
        recorded[1]['frame']['entities'][0]['position_raw'] = [99, 0, 20]
        results = [tracker.observe(s, state_index=i) for i, s in enumerate(recorded)]
        self.assertEqual(results[1]['same_frame_comparisons'][0]['status'], 'same_frame_position_difference_observed')
        self.assertEqual(results[2]['same_frame_comparisons'][0]['status'], 'earlier_same_frame_conflict_retained')
        self.assertEqual(results[1]['same_frame_comparisons'][0]['first']['state_index'], 0)

    def test_unavailable_state_scope_and_rewind_reset_comparison(self):
        for variant in ('unavailable', 'process', 'rewind', 'match'):
            recorded = frames((11, 11, 11));tracker = HeroPositionConsistency()
            tracker.observe(recorded[0], state_index=0)
            if variant == 'unavailable':
                recorded[1]['state_available'] = False
                tracker.observe(recorded[1], state_index=1)
            elif variant == 'process':recorded[2]['context']['start_stat'] = 'new'
            elif variant == 'match':recorded[2]['match_id'] = 'new'
            else:
                f=recorded[2]['frame'];f['match_clock'].update(frame_number=10,logic_tick_ms=660)
                for p in f['player_binding_observation'].values():p.update(game_frame_interval=[10,10],game_tick_interval_ms=[660,660])
                for k in ('native_core_observation','native_vision_observation','native_mechanics_observation'):f[k]['core_logic_tick_ms']=660
            result=tracker.observe(recorded[2], state_index=2)
            self.assertEqual(result['same_frame_comparisons'][0]['status'], 'first_observation_in_frame')

    def test_generation_changes_are_unknown_and_clear_on_next_frame(self):
        recorded=frames();tracker=HeroPositionConsistency();tracker.observe(recorded[0], state_index=0)
        recorded[1]['frame']['entities'][0]['local_slot_generation'] = 2
        result=tracker.observe(recorded[1], state_index=1)
        self.assertEqual(result['same_frame_comparisons'][0]['status'], 'generation_changed_within_frame_unknown')
        result=tracker.observe(recorded[2], state_index=2)
        self.assertEqual(result['same_frame_comparisons'][0]['status'], 'first_observation_in_frame')

    def test_tracker_memory_retains_only_current_frame_population(self):
        tracker=HeroPositionConsistency()
        for i,s in enumerate(frames((10,11,12))):
            tracker.observe(s,state_index=i)
            self.assertEqual(len(tracker.observed),1)


if __name__ == '__main__':unittest.main()
