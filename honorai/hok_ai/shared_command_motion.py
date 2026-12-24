"""Offline request/displacement correspondence, never execution or calibration proof.

Use exact game frames and independently observed Captain generations at both
ends. A stationary actor is an observation, never a synthetic stop/NOOP label.
Fits use a purged chronological split, shared by all players in a game frame.
"""
from bisect import bisect_right
from collections import Counter, defaultdict
import math
import statistics

from .controlled_actor_evidence import observed_captain
from .operation_alignment import actor_key, integer
from .shared_command_alignment import SharedCommandStateIndex
from .snapshot_phase import snapshot_phase_evidence


def angle_error(predicted, observed):
    return abs((observed - predicted + 180) % 360 - 180)


def _sender_scope(command):
    context = command.get('command_context') or {}
    scope = command.get('observed_clock_scope')
    sender = command.get('sender_player_id') or command.get('player_id')
    if not isinstance(scope, list) or len(scope) != 2 or not integer(sender) or sender <= 0:
        return None
    return (context.get('serial'), context.get('pid'), context.get('start_stat'), *scope, sender)


def _position(state, identity):
    matches = [e for e in state['frame'].get('entities') or []
               if e.get('game_object_id') == identity[0]]
    if len(matches) != 1 or actor_key(matches[0]) != identity:
        return None
    position = matches[0].get('position_raw')
    if (not isinstance(position, list) or len(position) != 3 or
            any(not integer(v) or abs(v) > 2**31 - 1 for v in position)):
        return None
    return position


class CommandMotionIndex:
    def __init__(self, states, commands, *, max_frame_gap=3, max_tick_gap_ms=250,
                 minimum_displacement_raw=10, maximum_displacement_raw=10000, require_snapshot_phase=False):
        if not 0 < minimum_displacement_raw < maximum_displacement_raw:
            raise ValueError('Invalid diagnostic displacement bounds')
        self.states = list(states)
        self.alignment = SharedCommandStateIndex(self.states, max_frame_gap=max_frame_gap,
                                                  max_tick_gap_ms=max_tick_gap_ms)
        self.minimum = minimum_displacement_raw
        self.maximum = maximum_displacement_raw
        self.require_snapshot_phase = require_snapshot_phase
        self.phase_evidence = [snapshot_phase_evidence(s.get('frame') or {}) for s in self.states] if require_snapshot_phase else None
        self.run_by_state = {}
        for run in self.alignment.runs:
            for item in run['states']:
                self.run_by_state[item['index']] = run
        self.requests = defaultdict(lambda: defaultdict(list))
        self.commands = list(commands)
        for ordinal, command in enumerate(self.commands):
            scope = _sender_scope(command)
            number = command.get('frame_number_raw')
            if scope is not None and integer(number):
                self.requests[scope][number].append((ordinal, command.get('kind', 'unknown')))

    def observe(self, ordinal):
        command = self.commands[ordinal]
        alignment = self.alignment.align(command)
        out = {'schema': 'hok-request-motion-correspondence-v1', 'command_ordinal': ordinal,
               'source_snapshot_sha256': command.get('source_snapshot_sha256'),
               'source_command_index': command.get('source_command_index'),
               'class_name': command.get('class_name'), 'frame_number_raw': command.get('frame_number_raw'),
               'direction_raw': (command.get('fields') or {}).get('degree_raw'),
               'unresolved_flags_raw': (command.get('fields') or {}).get('unresolved_flags_raw'),
               'actor_identity': alignment.get('actor_identity'), 'status': 'unknown', 'reason': None,
               'training_enabled': False, 'execution_verified': False, 'absence_is_noop': False,
               'world_direction_calibration_verified': False, 'causal_attribution_verified': False,
               'snapshot_phase_guard_required': self.require_snapshot_phase,
               'alignment_status': alignment['status'], 'alignment_reason': alignment['reason']}

        def reject(reason):
            out['reason'] = reason
            return out

        if command.get('kind') != 'move_direction' or command.get('decode_status') != 'decoded_declared_fields':
            return reject('not_a_decoded_movement_request')
        if not integer(out['direction_raw']):
            return reject('direction_raw_unavailable')
        if not alignment['per_command_state_frame_aligned']:
            return reject('state_alignment_unavailable')
        if not alignment['controlled_actor_observed_in_command_frame']:
            return reject('same_frame_controlled_actor_unavailable')
        run = self.run_by_state[alignment['state_indices'][1]]
        number = out['frame_number_raw']
        first_after = bisect_right(run['frames'], number)
        if number not in run['frames']:
            return reject('exact_command_frame_state_unavailable')
        if first_after == len(run['frames']):
            return reject('following_state_unavailable')
        next_number = run['frames'][first_after]
        if next_number - number > self.alignment.max_frame_gap:
            return reject('following_frame_gap_exceeds_bound')
        groups = [[item for item in run['states'] if item['frame'] == n] for n in (number, next_number)]
        if self.require_snapshot_phase:
            original_indices = [[item['index'] for item in group] for group in groups]
            groups = [[item for item in group if self.phase_evidence[item['index']]['clock_bracket_eligible_for_position_pairing']]
                      for group in groups]
            out['phase_screened_endpoint_state_indices'] = original_indices
            if not all(groups):
                return reject('endpoint_snapshot_phase_not_eligible')
        out.update(match_id=alignment['match_id'], game_frame_interval=[number, next_number],
                   state_indices=[[item['index'] for item in group] for group in groups])
        if any(self.states[item['index']]['frame']['match_clock'].get('paused') is not False
               for group in groups for item in group):
            return reject('endpoint_playback_not_confirmed_advancing')
        ticks = [set(item['tick'] for item in group) for group in groups]
        if any(len(values) != 1 for values in ticks):
            return reject('same_frame_tick_conflict')
        tick1, tick2 = (next(iter(values)) for values in ticks)
        if not 0 < tick2 - tick1 <= self.alignment.max_tick_gap_ms:
            return reject('following_tick_gap_exceeds_bound')
        identity = alignment['actor_identity']
        bindings = [observed_captain(list(run['bindings'].get(n, {}).values()),
                     player_id=command.get('sender_player_id') or command.get('player_id'),
                     compressed_key=command.get('sender_compressed_key', command.get('compressed_player_key')))
                    for n in (number, next_number)]
        if any(b['status'] != 'observed_same_frame' or b['actor_identity'] != identity for b in bindings):
            return reject('endpoint_controlled_actor_unavailable_or_changed')
        if bindings[0]['captain_pool_generation'] != bindings[1]['captain_pool_generation']:
            return reject('endpoint_captain_generation_changed')
        positions = [[_position(self.states[item['index']], identity) for item in group] for group in groups]
        out['endpoint_position_observations_raw'] = positions
        if any(any(p is None for p in group) for group in positions):
            return reject('endpoint_position_or_identity_unavailable')
        if any(any(p != group[0] for p in group) for group in positions):
            return reject('same_frame_position_conflict')
        start, end = (group[0] for group in positions)
        dx, dz = end[0] - start[0], end[2] - start[2]
        distance = math.hypot(dx, dz)
        other = [(idx, kind) for frame, events in self.requests[_sender_scope(command)].items()
                 if number <= frame <= next_number for idx, kind in events if idx != ordinal]
        out.update(match_id=alignment['match_id'], game_frame_interval=[number, next_number],
                   game_tick_interval_ms=[tick1, tick2], position_before_raw=start, position_after_raw=end,
                   displacement_xz_raw=[dx, dz], displacement_length_raw=distance,
                   state_indices=[[item['index'] for item in group] for group in groups],
                   captain_pool_generation=bindings[0]['captain_pool_generation'],
                   endpoint_binding_source_sequences=[b['source_sequences'] for b in bindings],
                   other_observed_requests_in_inclusive_interval=len(other),
                   other_observed_request_kinds=dict(Counter(kind for _, kind in other)),
                   isolated_in_retained_request_log=not other,
                   retained_request_log_is_complete=False)
        same_frame_moves = [self.commands[idx] for idx, kind in other if kind == 'move_direction' and
                            self.commands[idx].get('frame_number_raw') == number]
        if any(c.get('class_name') != command.get('class_name') or
               (c.get('fields') or {}).get('degree_raw') != out['direction_raw'] for c in same_frame_moves):
            return reject('multiple_movement_directions_within_command_frame')
        if distance < self.minimum:
            out.update(status='stationary_or_below_diagnostic_threshold', reason='no_direction_label_from_stationary_state')
        elif distance > self.maximum:
            out.update(status='displacement_outlier', reason='diagnostic_displacement_bound_exceeded')
        else:
            out.update(status='motion_pair_observed_execution_unverified', observed_xz_angle_degrees=math.degrees(math.atan2(dz, dx)))
        return out


def _metrics(rows, *, sign, scale, offset):
    errors = sorted(angle_error(sign * scale * row['direction_raw'] + offset,
                                row['observed_xz_angle_degrees']) for row in rows)
    if not errors:
        return {'samples': 0}
    return {'samples': len(errors), 'mean_angle_error_degrees': statistics.mean(errors),
            'median_angle_error_degrees': statistics.median(errors),
            'p95_angle_error_degrees': errors[math.ceil(.95 * len(errors)) - 1],
            'within_10_degrees_fraction': sum(e <= 10 for e in errors) / len(errors),
            'within_20_degrees_fraction': sum(e <= 20 for e in errors) / len(errors)}


def fit_direction_hypotheses(rows, *, purge_frames=3, minimum_train=20, minimum_holdout=10):
    if not integer(purge_frames) or purge_frames < 0:
        raise ValueError('Invalid purge interval')
    rows = [r for r in rows if r['status'] == 'motion_pair_observed_execution_unverified']
    # All actors at one game frame share a partition. A window reaching the
    # holdout boundary is purged too; no endpoint displacement crosses it.
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['match_id']].append(row)
    parts = {'train': [], 'holdout': [], 'purged': []}
    boundaries = []
    for match, records in sorted(grouped.items()):
        frames = sorted({r['game_frame_interval'][0] for r in records})
        cutoff = frames[min(len(frames) - 1, int(len(frames) * .7))]
        boundaries.append({'match_id': match, 'holdout_from_frame': cutoff, 'purge_frames': purge_frames})
        for row in records:
            start, end = row['game_frame_interval']
            partition = 'holdout' if start >= cutoff else ('train' if end < cutoff - purge_frames else 'purged')
            parts[partition].append(row)
    result = {'scope': 'same_recording_temporal_diagnostic_not_independent_match_evaluation',
              'boundaries': boundaries, 'partition_counts': {k: len(v) for k, v in parts.items()},
              'training_enabled': False, 'execution_verified': False,
              'world_direction_calibration_verified': False, 'models_by_command_class': {}}
    for name in sorted({r['class_name'] for r in rows}):
        train = [r for r in parts['train'] if r['class_name'] == name]
        holdout = [r for r in parts['holdout'] if r['class_name'] == name]
        model = {'train_samples': len(train), 'holdout_samples': len(holdout), 'hypotheses': []}
        result['models_by_command_class'][name] = model
        if len(train) < minimum_train or len(holdout) < minimum_holdout:
            model['status'] = 'insufficient_temporal_partitions'
            continue
        for sign in (1, -1):
            for scale in (1., .01):
                differences = [math.radians(r['observed_xz_angle_degrees'] - sign * scale * r['direction_raw']) for r in train]
                cosine, sine = sum(map(math.cos, differences)), sum(map(math.sin, differences))
                offset = math.degrees(math.atan2(sine, cosine))
                model['hypotheses'].append({'sign': sign, 'scale': scale, 'offset_degrees_fit_on_train_only': offset,
                    'train_circular_residual_concentration': math.hypot(cosine, sine) / len(train),
                    'train': _metrics(train, sign=sign, scale=scale, offset=offset),
                    'holdout': _metrics(holdout, sign=sign, scale=scale, offset=offset)})
        best = min(model['hypotheses'], key=lambda m: m['train']['mean_angle_error_degrees'])
        model.update(status='hypothesis_only_not_deployable', selected_by='training_mean_angular_error_only', selected=best)
        settings = {'sign': best['sign'], 'scale': best['scale'], 'offset': best['offset_degrees_fit_on_train_only']}
        model['holdout_by_hero'] = {str(hero): _metrics([r for r in holdout if r['actor_identity'][2] == hero], **settings)
                                    for hero in sorted({r['actor_identity'][2] for r in holdout})}
        model['holdout_by_unresolved_flags'] = {str(flag): _metrics([r for r in holdout if r['unresolved_flags_raw'] == flag], **settings)
                                                for flag in sorted({r['unresolved_flags_raw'] for r in holdout}, key=str)}
        model['holdout_isolated_in_retained_log'] = _metrics([r for r in holdout if r['isolated_in_retained_request_log']], **settings)
    return result
