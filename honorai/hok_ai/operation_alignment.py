"""Conservative local-request/state joins. Missing evidence is never a NOOP.

All times are intervals on ONE declared host monotonic clock. Game time is
bounded by state observations, never interpolated from wall time or replay speed.
This sidecar does not change the command journal or enable a training consumer.
"""
from bisect import bisect_left, bisect_right
from collections import Counter
import copy
import hashlib
import json


SCHEMA = 'hok-operation-state-alignment-v1'
STATE_SCHEMA = 'hok-operation-state-envelope-v1'
IDENTITY_KEYS = ('game_object_id', 'managed_core_sequence', 'presentation_config_id', 'camp')
NATIVE_CHANNELS = ('native_core_observation', 'native_vision_observation', 'native_mechanics_observation')


def integer(value):
    return type(value) is int


def interval(start, end):
    return integer(start) and integer(end) and 0 <= start <= end


def actor_key(actor):
    values = [actor.get(k) for k in IDENTITY_KEYS]
    return values if all(integer(v) for v in values) and values[0] > 0 else None


def process_key(context):
    if not isinstance(context, dict):
        return None
    keys = ('capture_id', 'host_clock_id', 'serial', 'pid', 'start_stat')
    if (any(context.get(k) in (None, '') for k in keys) or
            not integer(context.get('pid')) or context['pid'] <= 0 or
            context.get('clock_domain') != 'host_monotonic_ns' or
            context.get('process_identity_verified') is not True):
        return None
    return tuple(context[k] for k in keys)


def coherent_clock(frame):
    clock = frame.get('match_clock') or {}
    tick = clock.get('logic_tick_ms')
    if not integer(tick) or tick < 0:
        return False
    ticks = [tick]
    for name in NATIVE_CHANNELS:
        native = frame.get(name) or {}
        value = native.get('core_logic_tick_ms')
        if not integer(value) or value < 0 or native.get('session_id') != frame.get('session_id'):
            return False
        ticks.append(value)
    return max(ticks) - min(ticks) <= 250


class StateEnvelopeBuilder:
    """Called by the SAME paired capture, after process/collector identity checks.

    Invalid/settlement frames break the match epoch. A scope change, clock reset
    or acquisition recording epoch change also forces a new match segment.
    A segment ID is an archive-local identity, not a claimed server match ID.
    """
    def __init__(self, context, *, mode='unknown'):
        if process_key(context) is None or mode not in ('player', 'spectator', 'unknown'):
            raise ValueError('Verified capture context and explicit mode required')
        self.context = copy.deepcopy(context)
        self.mode = mode
        self.previous = None
        self.epoch = 0

    def wrap(self, frame, start_ns, end_ns, *, source_ref=None, error=None):
        if not interval(start_ns, end_ns):
            raise ValueError('Invalid state read interval')
        frame = copy.deepcopy(dict(frame)) if frame else {}
        clock = frame.get('match_clock') or {}
        tick = clock.get('logic_tick_ms')
        entities = frame.get('entities') or []
        heroes = [e for e in entities if e.get('kind') == 'heroes' and actor_key(e)]
        scope = (frame.get('session_id'), clock.get('source_identity'),
                 (frame.get('source_capture') or {}).get('recording_epoch'))
        ready = (not error and coherent_clock(frame) and all(v is not None for v in scope[:2]) and
                 integer(tick) and tick >= 0 and bool(heroes))
        match_id = None
        if ready:
            if self.previous is None or scope != self.previous[0] or tick < self.previous[1]:
                self.epoch += 1
            self.previous = scope, tick
            match_id = f"{self.context['capture_id']}:segment:{self.epoch}"
        else:
            self.previous = None
        own = [e for e in heroes if e.get('id') == frame.get('self_id') and
               e.get('relation_to_self') == 'self' and e.get('camp') == frame.get('self_camp')]
        spectator = bool(frame.get('spectator_observation')) or self.mode == 'spectator'
        owner = actor_key(own[0]) if ready and self.mode == 'player' and not spectator and len(own) == 1 else None
        return {'schema': STATE_SCHEMA, 'context': copy.deepcopy(self.context),
                'host_start_ns': start_ns, 'host_end_ns': end_ns, 'match_id': match_id,
                'match_scope': list(scope), 'game_tick_ms': tick if ready else None,
                'state_available': ready, 'error': error or (None if ready else 'active_heroes_or_coherent_four_channel_clock_unavailable'), 'mode': self.mode,
                'owner_identity': owner,
                'owner_evidence': 'operator_confirmed_player_mode_and_wire_self_identity' if owner else None,
                'source_ref': source_ref, 'frame': frame}


class RequestIntervals:
    """The boundary was read sometime DURING the preceding snapshot.

    Thus previous START to current END is conservative. Current read timestamp
    alone is not an action timestamp. A retained, subsequently matched boundary
    can still bound a positively observed request across failed reads. Coverage
    of that period remains unknown and its training masks remain disabled.
    """
    def __init__(self):
        self.previous = None

    def update(self, batch):
        start, end = batch.get('observed_host_start_ns'), batch.get('observed_host_end_ns')
        session = batch.get('session_key')
        prior = self.previous
        valid = interval(start, end)
        good = valid and (batch.get('status') in ('baseline', 'observed') or
                          batch.get('rebased_without_emitting_history') is True)
        if good:
            self.previous = (session, start, end)
        elif not valid or (prior and prior[0] != session):
            self.previous = None
        # An unstable read did not replace OperationJournal's last boundary.
        # A successful explicit rebase DID replace it, without emitting history.
        if (not valid or batch.get('status') != 'observed' or
                not prior or
                prior[0] != session or prior[2] > start):
            return None
        return [prior[1], end]


class StateIndex:
    def __init__(self, states, *, max_gap_ms=2000, max_interval_ms=5000):
        if not 0 < max_gap_ms <= 60000 or not 0 < max_interval_ms <= 60000:
            raise ValueError('Alignment bounds must be in (0, 60000] ms')
        # Do not sort away clock resets, duplicate times or malformed envelopes.
        self.states = []
        for state in states:
            # The authoritative sidecar retains full frames. The join index only
            # keeps identity/timing fields, not ten players' skill/effect arrays.
            item = {k: v for k, v in state.items() if k != 'frame'}
            frame = state.get('frame') or {}
            item['frame'] = {k: frame.get(k) for k in ('self_id', 'self_camp', 'spectator_observation')}
            item['frame']['entities'] = [{k: a.get(k) for k in (*IDENTITY_KEYS, 'id', 'kind', 'relation_to_self')}
                                         for a in frame.get('entities') or []]
            self.states.append(item)
        last_end = -1
        for state in self.states:
            if (state.get('schema') != STATE_SCHEMA or
                    not interval(state.get('host_start_ns'), state.get('host_end_ns')) or
                    state['host_start_ns'] < last_end):
                raise ValueError('State envelopes must be ordered, nonoverlapping host intervals')
            last_end = state['host_end_ns']
        self.starts = [s['host_start_ns'] for s in self.states]
        self.ends = [s['host_end_ns'] for s in self.states]
        self.max_gap_ns = int(max_gap_ms * 1e6)
        self.max_interval_ns = int(max_interval_ms * 1e6)

    def bracket(self, bounds, context):
        key = process_key(context)
        if key is None:
            return None, 'process_or_host_clock_provenance_unverified'
        if bounds is None:
            return None, 'request_occurrence_interval_unknown'
        lo, hi = bounds
        if hi - lo > self.max_interval_ns:
            return None, 'request_interval_too_wide'
        left = bisect_right(self.ends, lo) - 1
        right = bisect_left(self.starts, hi)
        if left < 0 or right >= len(self.states):
            return None, 'bracketing_states_missing'
        window = self.states[left:right + 1]
        if any(process_key(s.get('context')) != key for s in window):
            return None, 'state_process_or_host_clock_mismatch'
        if any(s.get('state_available') is not True for s in window):
            return None, 'state_read_gap_or_match_inactive'
        match = window[0].get('match_id')
        if not match or any(s.get('match_id') != match or s.get('match_scope') != window[0].get('match_scope') for s in window):
            return None, 'match_boundary_or_scope_ambiguous'
        if (lo - window[0]['host_start_ns'] > self.max_gap_ns or
                window[-1]['host_end_ns'] - hi > self.max_gap_ns or
                any(b['host_end_ns'] - a['host_start_ns'] > self.max_gap_ns for a, b in zip(window, window[1:]))):
            return None, 'state_coverage_gap_too_wide'
        ticks = [s.get('game_tick_ms') for s in window]
        if any(not integer(t) or t < 0 for t in ticks) or any(b < a for a, b in zip(ticks, ticks[1:])):
            return None, 'game_clock_invalid_or_reset'
        return window, None


def _target_check(fields, states):
    field = 'target_object_id_raw' if 'target_object_id_raw' in fields else 'target_object_id'
    if field not in fields:
        return {'status': 'not_applicable'}
    raw = fields[field]
    result = {'raw': raw, 'field': field, 'status': 'unknown', 'identity': None}
    signed = field.endswith('_raw')
    if not integer(raw) or not (-(1 << 31) <= raw < (1 << 31) if signed else 0 <= raw < (1 << 32)):
        return dict(result, reason='target_id_outside_payload_type')
    if raw <= 0 or raw == 0xffffffff:
        return dict(result, reason='zero_or_sentinel_target_semantics_unverified')
    if not states:
        return dict(result, reason='state_interval_unverified')
    keys = []
    for state in states:
        matches = [a for a in state['frame'].get('entities', []) if a.get('game_object_id') == raw]
        if len(matches) != 1 or actor_key(matches[0]) is None:
            return dict(result, reason='target_absent_ambiguous_or_identity_incomplete')
        keys.append(actor_key(matches[0]))
    if any(k != keys[0] for k in keys):
        return dict(result, reason='target_object_id_reused_or_generation_changed')
    return dict(result, status='verified_identity', identity=keys[0])


def _field_checks(operation, states):
    fields = operation.get('fields') or {}
    degree = fields.get('degree_raw')
    direction = {'status': 'not_applicable'}
    if 'degree_raw' in fields:
        direction = {'raw': degree, 'status': 'raw_type_verified' if integer(degree) and -32768 <= degree <= 32767 else 'invalid',
                     'world_direction': None, 'normalized_direction': None,
                     'reason': 'world_axis_scale_and_angle_calibration_unverified'}
    position = {'status': 'not_applicable'}
    if 'position_raw' in fields:
        raw = fields['position_raw']
        valid = isinstance(raw, list) and len(raw) == 2 and all(integer(x) and -(1 << 31) <= x < (1 << 31) for x in raw)
        position = {'raw': copy.deepcopy(raw), 'status': 'raw_type_verified' if valid else 'invalid',
                    'world_position': None, 'reason': 'position_axis_scale_and_origin_calibration_unverified'}
    return {'direction': direction, 'target': _target_check(fields, states), 'cast_position': position,
            'secure_raw': copy.deepcopy(fields.get('secure_raw')),
            'secure_raw_is_world_position_verified': False}


class OperationAligner:
    def __init__(self, states, *, max_gap_ms=2000, max_interval_ms=5000):
        self.index = StateIndex(states, max_gap_ms=max_gap_ms, max_interval_ms=max_interval_ms)
        self.intervals = RequestIntervals()
        self.counts = Counter()
        self.reasons = Counter()
        self.batch_number = 0

    def update(self, batch, context=None):
        number = self.batch_number
        self.batch_number += 1
        self.counts['batches'] += 1
        bounds = self.intervals.update(batch)
        context = context if context is not None else batch.get('alignment_context')
        # Session text must agree with separately recorded process provenance.
        expected = f"{context.get('serial')}:{context.get('pid')}:{context.get('start_stat')}" if context else None
        window, reason = self.index.bracket(bounds, context)
        if window and batch.get('session_key') != expected:
            window, reason = None, 'request_process_session_mismatch'
        base = {'schema': SCHEMA, 'batch_index': number, 'session_key': batch.get('session_key'),
                'request_host_interval_ns': bounds, 'request_exact_time_known': False,
                'read_host_interval_ns': [batch.get('observed_host_start_ns'), batch.get('observed_host_end_ns')],
                'coverage_complete': batch.get('coverage_complete') is True,
                'coverage_scope': batch.get('coverage_scope'), 'absence_is_noop': False,
                'execution_verified': False, 'server_acceptance_verified': False}
        rows = []
        for event_number, event in enumerate(batch.get('events') or []):
            row = dict(base, record_type='request', event_index=event_number, request=copy.deepcopy(event),
                       match_id=None, actor_identity=None, hero_id=None, game_tick_interval_ms=None,
                       identity_status='unknown', reasons=[reason] if reason else [],
                       training_masks={'request_kind': False, 'raw_direction': False, 'target_identity': False,
                                       'raw_cast_position': False, 'world_direction': False, 'world_cast_position': False},
                       training_enabled=False)
            token = [process_key(context), number, event_number, event]
            row['request_id'] = hashlib.sha256(json.dumps(token, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            if window:
                row['match_id'] = window[0]['match_id']
                row['game_tick_interval_ms'] = [window[0]['game_tick_ms'], window[-1]['game_tick_ms']]
                row['state_refs'] = [s.get('source_ref') for s in window]
                owners = [s.get('owner_identity') for s in window]
                if any(s.get('mode') != 'player' or s['frame'].get('spectator_observation') for s in window):
                    row['reasons'].append('spectator_or_unverified_player_mode_not_request_owner')
                elif not owners[0] or any(o != owners[0] for o in owners):
                    row['reasons'].append('local_actor_identity_unavailable_or_changed')
                else:
                    # Do not trust a copied owner tag without matching the frame.
                    for s in window:
                        own = [a for a in s['frame'].get('entities', []) if actor_key(a) == owners[0]]
                        if (len(own) != 1 or own[0].get('kind') != 'heroes' or own[0].get('id') != s['frame'].get('self_id') or
                                own[0].get('camp') != s['frame'].get('self_camp') or own[0].get('relation_to_self') != 'self' or
                                not s.get('owner_evidence')):
                            row['reasons'].append('owner_tag_not_supported_by_wire_state')
                            break
                    if not row['reasons']:
                        row.update(identity_status='verified_local_player_interval', actor_identity=owners[0], hero_id=owners[0][2])
            operation = event.get('operation')
            if not isinstance(operation, dict) or event.get('decode_status') != 'decoded' or operation.get('source') != 'local_command':
                row['reasons'].append('operation_payload_unknown_or_not_local_request')
                operation = {}
            row['field_checks'] = _field_checks(operation, window)
            good = (row['identity_status'] == 'verified_local_player_interval' and bool(operation) and
                    not row['reasons'] and row['coverage_complete'] and not batch.get('previous_read_interrupted'))
            row['training_masks'].update(request_kind=good,
                raw_direction=good and row['field_checks']['direction']['status'] == 'raw_type_verified',
                target_identity=good and row['field_checks']['target']['status'] == 'verified_identity',
                raw_cast_position=good and row['field_checks']['cast_position']['status'] == 'raw_type_verified')
            # These are request-label evidence masks, not a switch to train a policy.
            self.counts['requests'] += 1
            self.counts['identity_aligned_requests'] += row['identity_status'] == 'verified_local_player_interval'
            self.counts['request_kind_eligible'] += row['training_masks']['request_kind']
            for field, check in row['field_checks'].items():
                if isinstance(check, dict) and 'status' in check:
                    self.counts[f"{field}:{check['status']}"] += 1
            self.reasons.update(row['reasons'])
            rows.append(row)
        # Emit every batch including failures, baselines and empty observations.
        # Empty observed windows are not negative-action examples.
        coverage = dict(base, record_type='coverage', status='observed_requests_only' if bounds else 'unknown',
                        request_count=len(rows), diagnostic=batch.get('diagnostic'),
                        state_alignment_status='bounded_interval' if window else 'unknown',
                        state_alignment_reason=reason,
                        training_mask=False, no_operation_verified=False)
        self.counts['unknown_coverage_batches'] += (bounds is None or batch.get('coverage_complete') is not True or
                                                   bool(batch.get('previous_read_interrupted')))
        return [coverage, *rows]

    def summary(self):
        return {'schema': SCHEMA, 'counts': dict(self.counts), 'unknown_reasons': dict(self.reasons),
                'absence_is_noop': False, 'training_enabled': False, 'all_player_requests_captured': False,
                'direction_world_calibration_verified': False, 'cast_world_calibration_verified': False,
                'max_state_gap_ms': self.index.max_gap_ns / 1e6,
                'max_request_interval_ms': self.index.max_interval_ns / 1e6}
