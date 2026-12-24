"""Join scheduled commands to recorded logic frames, never infer execution/NOOP.

Replay prefetch is deliberately independent of capture wall time. A join needs
the exact clock token, verified process generation, a unique continuous match
segment and the same complete actor identity in both bounding states.
"""
from bisect import bisect_left
from hok_ai.operation_alignment import actor_key, coherent_clock, integer, process_key
from hok_ai.controlled_actor_evidence import paired_binding_observations, observed_captain


class SharedCommandStateIndex:
    def __init__(self, states, *, max_frame_gap=3, max_tick_gap_ms=250):
        if not 1 <= max_frame_gap <= 60 or not 1 <= max_tick_gap_ms <= 2000:
            raise ValueError('Invalid shared-command alignment bounds')
        self.max_frame_gap = max_frame_gap
        self.max_tick_gap_ms = max_tick_gap_ms
        self.runs = []
        previous = None
        last_end = -1
        for index, state in enumerate(states):
            start, end = state.get('host_start_ns'), state.get('host_end_ns')
            if not integer(start) or not integer(end) or not last_end <= start <= end:
                raise ValueError('States must retain ordered nonoverlapping read intervals')
            last_end = end
            frame = state.get('frame') or {}
            clock = frame.get('match_clock') or {}
            number, tick = clock.get('frame_number'), clock.get('logic_tick_ms')
            context = state.get('context') or {}
            scope = state.get('match_scope') or []
            ready = (process_key(context) is not None and state.get('state_available') is True and
                     state.get('match_id') and coherent_clock(frame) and integer(number) and number >= 0 and
                     len(scope) >= 2 and scope[:2] == [frame.get('session_id'), clock.get('source_identity')] and
                     all(integer(v) and v > 0 for v in scope[:2]))
            if not ready:
                previous = None
                continue
            process = tuple(context[k] for k in ('serial', 'pid', 'start_stat'))
            key = (process, tuple(scope), state['match_id'])
            if previous is None or key != previous[0] or number < previous[1] or tick < previous[2]:
                self.runs.append({'key': key, 'frames': [], 'states': [], 'bindings': {}})
            # Keep only the small join index; full state remains in its archive.
            entities = {}
            for entity in frame.get('entities') or []:
                identity = actor_key(entity)
                if identity:
                    entities.setdefault(identity[0], []).append(identity)
            item = {'index': index, 'frame': number, 'tick': tick, 'entities': entities,
                    'source_ref': state.get('source_ref')}
            self.runs[-1]['frames'].append(number)
            self.runs[-1]['states'].append(item)
            for packet in paired_binding_observations(frame):
                number_key = packet['game_frame_interval'][0]
                self.runs[-1]['bindings'].setdefault(number_key, {})[packet['sequence']] = packet
            previous = key, number, tick

    def align(self, command):
        result = {'schema': 'hok-shared-command-state-alignment-v1',
                  'status': 'unknown', 'reason': None, 'match_id': None,
                  'actor_identity': command.get('actor_identity'),
                  'frame_number_raw': command.get('frame_number_raw'),
                  'per_command_state_frame_aligned': False, 'execution_verified': False,
                  'controlled_actor_at_command_frame_verified': False,
                  'controlled_actor_observed_in_command_frame': False,
                  'training_enabled': False, 'absence_is_noop': False,
                  'target_status': 'unknown', 'target_identity': None,
                  'world_coordinates_calibrated': False}
        def reject(reason, status='unknown'):
            result.update(reason=reason, status=status)
            return result
        if (command.get('source') != 'shared_scheduled_frame_command' or
                command.get('read_stability_verified') is not True or
                command.get('code_fingerprints_verified') is not True):
            return reject('command_source_or_stability_unverified')
        context = command.get('command_context') or {}
        if (context.get('process_identity_verified') is not True or
                not context.get('serial') or type(context.get('pid')) is not int or
                context['pid'] <= 0 or not context.get('start_stat')):
            return reject('command_process_generation_unverified')
        process = tuple(context[k] for k in ('serial', 'pid', 'start_stat'))
        scope = command.get('observed_clock_scope')
        if not isinstance(scope, list) or len(scope) != 2 or not all(integer(v) and v > 0 for v in scope):
            return reject('exact_clock_scope_unverified')
        number = command.get('frame_number_raw')
        identity = command.get('actor_identity')
        sender = command.get('sender_player_id') or command.get('player_id')
        identity_valid = isinstance(identity, list) and len(identity) == 4 and all(integer(v) for v in identity)
        if not integer(number) or number < 0 or (not identity_valid and not (integer(sender) and sender > 0)):
            return reject('command_frame_or_actor_unknown')
        runs = [r for r in self.runs if r['key'][0] == process and list(r['key'][1][:2]) == scope]
        if not runs:
            return reject('no_states_for_exact_process_and_clock')
        candidates = [r for r in runs if r['frames'][0] <= number <= r['frames'][-1]]
        if not candidates:
            return reject('future_frame_waiting_for_states', 'pending') if number > max(r['frames'][-1] for r in runs) else reject('state_interval_missing')
        if len(candidates) != 1:
            return reject('ambiguous_match_segment_after_rewind_or_reset')
        run = candidates[0]
        at = bisect_left(run['frames'], number)
        if at == 0:
            return reject('preceding_state_missing')
        before, after = run['states'][at - 1], run['states'][at]
        if (after['frame'] - before['frame'] > self.max_frame_gap or
                after['tick'] - before['tick'] > self.max_tick_gap_ms):
            return reject('state_bracket_gap_exceeds_bound')
        binding = observed_captain(list(run['bindings'].get(number, {}).values()), player_id=sender,
                                  compressed_key=command.get('sender_compressed_key', command.get('compressed_player_key')))
        if binding['status'] == 'unknown':
            return reject(binding['reason'])
        if binding['status'] == 'observed_same_frame':
            result['captured_roster_actor_identity'] = identity
            identity = binding['actor_identity']
            result.update(actor_identity=identity, controlled_actor_observed_in_command_frame=True,
                          controlled_actor_observation=binding)
        elif not identity_valid:
            return reject('controlled_actor_identity_unknown_without_same_frame_evidence')
        if any(s['entities'].get(identity[0]) != [identity] for s in (before, after)):
            return reject('actor_identity_missing_changed_or_ambiguous')
        result.update(status='scheduled_frame_aligned_execution_unverified', reason=None,
                      match_id=run['key'][2], match_scope=list(run['key'][1]),
                      per_command_state_frame_aligned=True,
                      state_indices=[before['index'], after['index']],
                      game_frame_interval=[before['frame'], after['frame']],
                      game_tick_interval_ms=[before['tick'], after['tick']],
                      state_source_refs=[before['source_ref'], after['source_ref']])
        target = (command.get('fields') or {}).get('target_object_id')
        if integer(target) and target not in (0, 65535, 4294967295):
            left, right = (s['entities'].get(target, []) for s in (before, after))
            if len(left) == 1 and left == right:
                result.update(target_status='stable_identity_in_bounding_states', target_identity=left[0])
        return result
