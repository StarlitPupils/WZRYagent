"""Per-hero saved-read integrity and bounded same-frame comparisons.

The interval between managed identity sampling and row completion encloses
the position read in this collector implementation; it is not a position
timestamp, an atomic snapshot or an independent coordinate reference.
"""
from collections import Counter

from .controlled_actor_evidence import observed_captain
from .operation_alignment import actor_key, integer, process_key
from .snapshot_phase import snapshot_phase_evidence

POSITION_KEYS = ('position_backend', 'validity', 'issues', 'placement_hint',
                 'observed_guest_ns', 'managed_observed_guest_ns', 'local_slot_generation')


def hero_position_evidence(frame):
    phase = snapshot_phase_evidence(frame)
    entities = frame.get('entities') or []
    object_counts = Counter(e.get('game_object_id') for e in entities if e.get('game_object_id'))
    before_after = frame.get('player_binding_observation') or {}
    rows = []
    for index, entity in enumerate(entities):
        if entity.get('kind') != 'heroes':
            continue
        identity = actor_key(entity)
        row = {'entity_index': index, 'actor_identity': identity,
               'position_raw': entity.get('position_raw'),
               'row_evidence': {key: entity.get(key) for key in POSITION_KEYS},
               'status': 'unknown', 'reason': None, 'read_envelope_checked': False,
               'eligible_for_same_frame_comparison': False,
               'position_sample_time_exact': False, 'atomic_position_verified': False,
               'world_position_verified': False, 'training_enabled': False}
        rows.append(row)

        def reject(reason):
            row['reason'] = reason

        if (not identity or any(v <= 0 for v in identity[:3]) or identity[3] not in (1, 2) or
                entity.get('config_id') != identity[2] or object_counts[identity[0]] != 1):
            reject('hero_identity_missing_or_ambiguous'); continue
        raw = row['position_raw']
        if not isinstance(raw, list) or len(raw) != 3 or any(not integer(v) or abs(v) > 2**31 - 1 for v in raw):
            reject('position_unavailable_or_invalid'); continue
        valid, issues, generation = (entity.get(k) for k in ('validity', 'issues', 'local_slot_generation'))
        if (not integer(valid) or valid < 0 or not valid & 4 or not integer(issues) or issues < 0 or
                issues & (2 | 64) or entity.get('position_backend') != 1 or
                not integer(generation) or generation <= 0):
            reject('position_backend_or_row_integrity_unavailable'); continue
        if (issues & 8 or entity.get('placement_hint') != 'world_coordinate_candidate' or
                any(abs(v) > 200000 for v in raw)):
            reject('off_map_or_unclassified_position'); continue
        start, managed, end, finish = (frame.get('collector_start_guest_ns'),
            entity.get('managed_observed_guest_ns'), entity.get('observed_guest_ns'), frame.get('collector_end_guest_ns'))
        if any(not integer(v) or v <= 0 for v in (start, managed, end, finish)) or not start <= managed <= end <= finish:
            reject('hero_read_envelope_unavailable_or_reordered'); continue
        row.update(read_envelope_checked=True, position_read_envelope_guest_ns=[managed, end])
        if not phase['clock_bracket_eligible_for_position_pairing']:
            reject('snapshot_phase_not_eligible'); continue
        packets = [before_after[name] for name in ('before', 'after')]
        matches = [p for p in packets[0].get('players', []) if p.get('actor_identity') == identity]
        if len(matches) != 1:
            reject('hero_player_binding_missing_or_ambiguous'); continue
        sender = matches[0]
        binding = observed_captain(packets, player_id=sender.get('player_id'), compressed_key=sender.get('compressed_key'))
        if binding['status'] != 'observed_same_frame' or binding['actor_identity'] != identity:
            reject('hero_captain_binding_changed_or_unavailable'); continue
        row.update(status='read_envelope_and_clock_bracket_observed',
                   eligible_for_same_frame_comparison=True, player_id=sender['player_id'],
                   captain_pool_generation=binding['captain_pool_generation'])
    return {'schema': 'hok-hero-position-read-evidence-v1',
            'clock_phase_status': phase['status'], 'heroes': rows,
            'world_position_verified': False, 'atomic_snapshot_verified': False, 'training_enabled': False}


class HeroPositionConsistency:
    """Keep at most the current game frame's heroes; no synthetic movement labels."""
    def __init__(self):
        self.scope = None
        self.current_frame = None
        self.current_tick = None
        self.observed = {}

    def observe(self, state, *, state_index):
        frame = state.get('frame') or {}
        evidence = hero_position_evidence(frame)
        result = {'state_index': state_index, 'read_evidence': evidence, 'same_frame_comparisons': [],
                  'clock_advance': 'unknown', 'source_fault_verified': False, 'training_enabled': False}
        clock = frame.get('match_clock') or {}
        number, tick = clock.get('frame_number'), clock.get('logic_tick_ms')
        context = process_key(state.get('context'))
        scope = (context, state.get('match_id'), frame.get('session_id'), clock.get('source_identity'))
        if (state.get('state_available') is not True or context is None or not state.get('match_id') or
                not integer(number) or number < 0 or not integer(tick) or tick < 0):
            self.scope = self.current_frame = self.current_tick = None; self.observed.clear()
            result['reason'] = 'state_scope_or_availability_unknown'
            return result
        if self.scope != scope or self.current_frame is None or number < self.current_frame or tick < self.current_tick:
            self.observed.clear(); result['clock_advance'] = 'baseline_or_scope_reset'
        elif number == self.current_frame and tick == self.current_tick:
            result['clock_advance'] = 'not_advancing_observed_not_proof_of_capture_fault'
        elif number > self.current_frame and tick > self.current_tick:
            self.observed.clear(); result['clock_advance'] = 'advancing'
        else:
            self.observed.clear(); self.scope = None
            result['reason'] = 'frame_tick_advance_disagreement'
            return result
        self.scope, self.current_frame, self.current_tick = scope, number, tick
        for row in evidence['heroes']:
            if not row['eligible_for_same_frame_comparison']:
                continue
            identity = tuple(row['actor_identity']); local = row['row_evidence']['local_slot_generation']
            current = {'state_index': state_index, 'sequence': frame['sequence'],
                       'position_raw': row['position_raw'], 'captain_pool_generation': row['captain_pool_generation'],
                       'local_slot_generation': local, 'read_envelope_guest_ns': row['position_read_envelope_guest_ns']}
            previous = self.observed.get(identity)
            status = 'first_observation_in_frame'
            if previous:
                if previous['first']['captain_pool_generation'] != current['captain_pool_generation'] or previous['first']['local_slot_generation'] != local:
                    status = 'generation_changed_within_frame_unknown'; previous['conflicted'] = True
                elif previous['first']['position_raw'] != current['position_raw']:
                    status = 'same_frame_position_difference_observed'; previous['conflicted'] = True
                elif previous['conflicted']:
                    status = 'earlier_same_frame_conflict_retained'
                else:
                    status = 'repeated_same_frame_position_equal'
            else:
                self.observed[identity] = {'first': current, 'conflicted': False}
            result['same_frame_comparisons'].append({'actor_identity': list(identity), 'status': status,
                'game_frame': number, 'game_tick_ms': tick, 'first': previous['first'] if previous else current,
                'current': current, 'world_position_verified': False})
        return result
