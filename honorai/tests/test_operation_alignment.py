import copy
import unittest

from hok_ai.operation_alignment import (OperationAligner, RequestIntervals, StateEnvelopeBuilder, StateIndex)
from hok_ai.paired_operation_capture import verify_collector_args, verify_forward


MS = 1_000_000
CONTEXT = {'capture_id': 'run-A', 'host_clock_id': 'clock-A', 'clock_domain': 'host_monotonic_ns',
           'serial': 'device-A', 'pid': 42, 'start_stat': '77', 'process_identity_verified': True}


def actor(oid, hero=166, camp=1):
    return {'id': oid + 1000, 'kind': 'heroes', 'game_object_id': oid, 'managed_core_sequence': 3,
            'presentation_config_id': hero, 'camp': camp, 'relation_to_self': 'self' if oid == 1 else 'enemy',
            'position_raw': None}  # Missing position does not erase actor identity.


def frame(tick=100):
    return {'session_id': 8, 'self_id': 1001, 'self_camp': 1,
            'match_clock': {'source_identity': 19, 'logic_tick_ms': tick},
            **{name: {'session_id': 8, 'core_logic_tick_ms': tick} for name in
               ('native_core_observation', 'native_vision_observation', 'native_mechanics_observation')},
            'entities': [actor(1), actor(2, hero=123, camp=2)]}


def event(kind='directional_skill_request', **fields):
    return {'outer_sequence': 7, 'ring_index': 12, 'decode_status': 'decoded',
            'operation': {'kind': kind, 'source': 'local_command', 'fields': fields}}


def batch(start, end, *, baseline=False, events=None):
    return {'schema': 'hok-player-operations-v1', 'session_key': 'device-A:42:77',
            'observed_host_start_ns': start * MS, 'observed_host_end_ns': end * MS,
            'status': 'baseline' if baseline else 'observed', 'coverage_complete': not baseline,
            'alignment_context': copy.deepcopy(CONTEXT), 'events': events or []}


class AlignmentTests(unittest.TestCase):
    def states(self, mode='player'):
        builder = StateEnvelopeBuilder(CONTEXT, mode=mode)
        return [builder.wrap(frame(t), a * MS, b * MS, source_ref={'state_index': i})
                for i, (a, b, t) in enumerate([(80, 90, 100), (120, 130, 200), (220, 230, 500)])]

    def align(self, states=None, current=None):
        aligner = OperationAligner(self.states() if states is None else states)
        aligner.update(batch(100, 110, baseline=True))
        rows = aligner.update(current or batch(200, 210, events=[event(degree_raw=-90, target_object_id=2)]))
        return aligner, rows

    def test_conservative_interval_and_positive_identity_join(self):
        aligner, rows = self.align()
        r = rows[1]
        self.assertEqual(r['request_host_interval_ns'], [100 * MS, 210 * MS])
        self.assertEqual(r['game_tick_interval_ms'], [100, 500])
        self.assertEqual((r['hero_id'], r['actor_identity']), (166, [1, 3, 166, 1]))
        self.assertEqual(r['field_checks']['target']['identity'], [2, 3, 123, 2])
        self.assertEqual(r['field_checks']['direction']['raw'], -90)
        self.assertTrue(r['training_masks']['raw_direction'])
        self.assertFalse(r['training_masks']['world_direction'])
        self.assertFalse(r['training_enabled'])
        self.assertEqual(aligner.summary()['counts']['identity_aligned_requests'], 1)

    def test_no_state_or_provenance_does_not_guess(self):
        _, rows = self.align(states=[])
        self.assertEqual(rows[1]['identity_status'], 'unknown')
        current = batch(200, 210, events=[event(degree_raw=0)])
        current.pop('alignment_context')
        _, rows = self.align(current=current)
        self.assertIn('process_or_host_clock_provenance_unverified', rows[1]['reasons'])

    def test_empty_baseline_or_window_is_never_noop(self):
        aligner = OperationAligner(self.states())
        base = aligner.update(batch(100, 110, baseline=True))
        empty = aligner.update(batch(200, 210))
        for rows in (base, empty):
            self.assertEqual(len(rows), 1)
            self.assertFalse(rows[0]['no_operation_verified'])
            self.assertFalse(rows[0]['training_mask'])
            self.assertFalse(rows[0]['absence_is_noop'])

    def test_failed_reads_bound_positive_requests_but_not_coverage(self):
        intervals = RequestIntervals()
        intervals.update(batch(100, 110, baseline=True))
        bad = batch(140, 150); bad.update(status='unknown', coverage_complete=False)
        self.assertIsNone(intervals.update(bad))
        recovered = batch(200, 210); recovered.update(coverage_complete=False, previous_read_interrupted=True)
        self.assertEqual(intervals.update(recovered), [100 * MS, 210 * MS])
        self.assertEqual(intervals.update(batch(220, 230)), [200 * MS, 230 * MS])

    def test_interrupted_or_unknown_payload_coverage_blocks_labels(self):
        for patch in ({'previous_read_interrupted': True}, {'coverage_complete': False}):
            current = batch(200, 210, events=[event(degree_raw=0)])
            current.update(patch)
            _, rows = self.align(current=current)
            self.assertFalse(rows[1]['training_masks']['request_kind'])
            self.assertEqual(rows[1]['identity_status'], 'verified_local_player_interval')

    def test_successful_rebase_is_a_new_anchor_without_historical_events(self):
        intervals = RequestIntervals()
        intervals.update(batch(100, 110, baseline=True))
        rebased = batch(140, 150); rebased.update(status='unknown', coverage_complete=False,
                                               rebased_without_emitting_history=True)
        self.assertIsNone(intervals.update(rebased))
        recovered = batch(200, 210); recovered.update(coverage_complete=False, previous_read_interrupted=True)
        self.assertEqual(intervals.update(recovered), [140 * MS, 210 * MS])

    def test_session_change_rebases_time_interval(self):
        current = batch(200, 210, events=[event(degree_raw=0)])
        current['session_key'] = 'device-A:43:77'
        _, rows = self.align(current=current)
        self.assertIsNone(rows[1]['request_host_interval_ns'])

    def test_actor_change_and_target_reuse_are_different_failures(self):
        states = self.states()
        states[-1]['frame']['entities'][1]['managed_core_sequence'] += 1
        _, rows = self.align(states=states)
        self.assertEqual(rows[1]['identity_status'], 'verified_local_player_interval')
        self.assertFalse(rows[1]['training_masks']['target_identity'])
        self.assertEqual(rows[1]['field_checks']['target']['reason'], 'target_object_id_reused_or_generation_changed')
        states = self.states()
        states[-1]['owner_identity'] = [1, 4, 166, 1]
        _, rows = self.align(states=states)
        self.assertIn('local_actor_identity_unavailable_or_changed', rows[1]['reasons'])

    def test_same_id_missing_or_duplicate_target_does_not_resolve(self):
        for variant in ('missing', 'duplicate', 'incomplete'):
            states = self.states()
            if variant == 'missing':
                states[1]['frame']['entities'].pop()
            elif variant == 'duplicate':
                states[1]['frame']['entities'].append(copy.deepcopy(states[1]['frame']['entities'][-1]))
            else:
                states[1]['frame']['entities'][-1]['managed_core_sequence'] = None
            _, rows = self.align(states=states)
            self.assertEqual(rows[1]['field_checks']['target']['status'], 'unknown')

    def test_spectator_followed_hero_is_never_owner(self):
        _, rows = self.align(states=self.states(mode='spectator'))
        self.assertEqual(rows[1]['identity_status'], 'unknown')
        self.assertFalse(any(rows[1]['training_masks'].values()))

    def test_spectator_annotation_overrides_incorrect_player_setting(self):
        states = self.states()
        states[1]['frame']['spectator_observation'] = {'observer_is_player': False}
        _, rows = self.align(states=states)
        self.assertEqual(rows[1]['identity_status'], 'unknown')

    def test_owner_tag_is_cross_checked_against_wire(self):
        states = self.states()
        states[1]['frame']['self_id'] = 1002
        _, rows = self.align(states=states)
        self.assertIn('owner_tag_not_supported_by_wire_state', rows[1]['reasons'])

    def test_match_end_reset_scope_and_gap_block_join(self):
        for change, reason in [({'match_id': 'new-match'}, 'match_boundary_or_scope_ambiguous'),
                               ({'state_available': False}, 'state_read_gap_or_match_inactive'),
                               ({'game_tick_ms': 1}, 'game_clock_invalid_or_reset')]:
            states = self.states(); states[1].update(change)
            _, rows = self.align(states=states)
            self.assertIn(reason, rows[1]['reasons'])

    def test_context_pid_start_or_clock_mismatch(self):
        for field, value in [('pid', 43), ('start_stat', '78'), ('host_clock_id', 'other'),
                             ('serial', 'other'), ('capture_id', 'other')]:
            states = self.states(); states[1]['context'][field] = value
            _, rows = self.align(states=states)
            self.assertIn('state_process_or_host_clock_mismatch', rows[1]['reasons'])

    def test_long_interval_and_state_gap_are_not_interpolated(self):
        aligner = OperationAligner(self.states(), max_interval_ms=50)
        aligner.update(batch(100, 110, baseline=True))
        rows = aligner.update(batch(200, 210, events=[event(degree_raw=0)]))
        self.assertIn('request_interval_too_wide', rows[1]['reasons'])
        states = self.states(); states[-1]['host_end_ns'] = 5000 * MS
        _, rows = self.align(states=states)
        self.assertIn('state_coverage_gap_too_wide', rows[1]['reasons'])

    def test_sentinels_zero_and_signed_target_retained(self):
        for value in (-1, 0, 0xffffffff):
            name = 'target_object_id_raw' if value < 0 else 'target_object_id'
            _, rows = self.align(current=batch(200, 210, events=[event(**{name: value})]))
            self.assertEqual(rows[1]['field_checks']['target']['raw'], value)
            self.assertEqual(rows[1]['field_checks']['target']['status'], 'unknown')

    def test_raw_position_never_assumes_world_coordinates(self):
        e = event('position_skill_request', position_raw=[-12000, 9000], target_object_id=2, secure_raw=[1, 2, 3])
        _, rows = self.align(current=batch(200, 210, events=[e]))
        self.assertEqual(rows[1]['field_checks']['cast_position']['raw'], [-12000, 9000])
        self.assertIsNone(rows[1]['field_checks']['cast_position']['world_position'])
        self.assertFalse(rows[1]['field_checks']['secure_raw_is_world_position_verified'])

    def test_bad_field_types_do_not_get_direction_position_masks(self):
        for value in (True, -32769, 32768, 1.5, None):
            _, rows = self.align(current=batch(200, 210, events=[event(degree_raw=value, position_raw=[1, True])]))
            self.assertFalse(rows[1]['training_masks']['raw_direction'])
            self.assertFalse(rows[1]['training_masks']['raw_cast_position'])

    def test_unknown_command_is_retained_and_masked(self):
        unknown = {'decode_status': 'unknown', 'ccsync_raw_hex': '0300', 'operation': None}
        _, rows = self.align(current=batch(200, 210, events=[unknown]))
        self.assertEqual(rows[1]['request'], unknown)
        self.assertFalse(any(rows[1]['training_masks'].values()))

    def test_same_outer_sequence_produces_distinct_request_ids(self):
        e = event(degree_raw=0)
        _, rows = self.align(current=batch(200, 210, events=[e, e]))
        self.assertNotEqual(rows[1]['request_id'], rows[2]['request_id'])

    def test_builder_new_epoch_after_settlement_clock_reset_or_scope_change(self):
        builder = StateEnvelopeBuilder(CONTEXT, mode='player')
        first = builder.wrap(frame(), 1, 2)
        self.assertEqual(builder.wrap(frame(120), 3, 4)['match_id'], first['match_id'])
        self.assertIsNone(builder.wrap({}, 5, 6)['match_id'])
        second = builder.wrap(frame(140), 7, 8)
        self.assertNotEqual(first['match_id'], second['match_id'])
        third = builder.wrap(frame(0), 9, 10)
        self.assertNotEqual(second['match_id'], third['match_id'])
        f = frame(100); f['session_id'] = 9
        for name in ('native_core_observation', 'native_vision_observation', 'native_mechanics_observation'):
            f[name]['session_id'] = 9
        self.assertNotEqual(third['match_id'], builder.wrap(f, 11, 12)['match_id'])

    def test_stale_managed_clock_after_settlement_cannot_keep_match_active(self):
        for variant in ('missing', 'incoherent', 'session_changed'):
            f = frame()
            if variant == 'missing':
                f['native_core_observation']['core_logic_tick_ms'] = None
            elif variant == 'incoherent':
                f['native_core_observation']['core_logic_tick_ms'] += 251
            else:
                f['native_core_observation']['session_id'] += 1
            row = StateEnvelopeBuilder(CONTEXT, mode='player').wrap(f, 1, 2)
            self.assertFalse(row['state_available'])
            self.assertIsNone(row['match_id'])

    def test_state_index_rejects_overlap_or_clock_reset_instead_of_sorting(self):
        states = self.states(); states.reverse()
        with self.assertRaises(ValueError):
            StateIndex(states)

    def test_paired_port_and_process_verification_fail_closed(self):
        verify_forward('device-A tcp:18768 tcp:18768\n', 'device-A', 18768, 18768)
        with self.assertRaises(ValueError):
            verify_forward('device-B tcp:18768 tcp:18768', 'device-A', 18768, 18768)
        argv = ['/data/local/tmp/game-collector-test/game-collector-x86_64', '--pid', '42',
                '--layout', 'sgame-12.1.1.1', '--port', '18768']
        verify_collector_args(argv, 42, 18768)
        for bad in [argv + ['--pid', '43'], argv[:-1] + ['18769'], argv[:-1]]:
            with self.assertRaises(ValueError):
                verify_collector_args(bad, 42, 18768)


if __name__ == '__main__':
    unittest.main()
