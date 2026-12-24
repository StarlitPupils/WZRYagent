"""Clock bracketing around recorded reads; never claim an atomic game snapshot.

PBID before -> HKS plus three native channels -> PBID after use one socket.
All timestamps are guest CLOCK_MONOTONIC, never host/replay time estimates.
An unchanged clock excludes observed frame crossings, but cannot exclude
updates within one frame or establish an independent absolute position truth.
"""
from .operation_alignment import integer


def snapshot_phase_evidence(frame):
    result = {'schema': 'hok-snapshot-phase-v1', 'status': 'unknown', 'reason': None,
              'clock_bracket_eligible_for_position_pairing': False,
              'atomic_snapshot_verified': False, 'world_position_verified': False,
              'execution_verified': False, 'training_enabled': False}

    def reject(reason):
        result['reason'] = reason
        return result

    pair = frame.get('player_binding_observation')
    clock = frame.get('match_clock')
    if not isinstance(pair, dict) or set(pair) != {'before', 'after'} or not isinstance(clock, dict):
        return reject('bracketing_clock_evidence_unavailable')
    before, after = pair['before'], pair['after']
    if not isinstance(before, dict) or not isinstance(after, dict):
        return reject('bracketing_clock_evidence_unavailable')
    packets = (before, after)
    if any(p.get('protocol') != 'HPB1' or p.get('status') != 0 or p.get('flags') != 7 for p in packets):
        return reject('binding_packet_clock_not_stable')
    if frame.get('clock_domain') != 'android_CLOCK_MONOTONIC' or clock.get('clock_domain') != 'FrameSynchr.LogicFrameTick':
        return reject('guest_clock_domains_unverified')
    session, source = frame.get('session_id'), clock.get('source_identity')
    if (not integer(session) or session <= 0 or not integer(source) or source <= 0 or
            any(not integer(p.get('session_id')) or not integer(p.get('clock_source_identity')) or
                p.get('session_id') != session or p.get('clock_source_identity') != source for p in packets)):
        return reject('collector_or_clock_source_mismatch')
    sequence = [before.get('sequence'), frame.get('sequence'), after.get('sequence')]
    if any(not integer(s) or s <= 0 for s in sequence) or not sequence[0] < sequence[1] < sequence[2]:
        return reject('bracketing_sequence_order_unverified')
    frame_number, tick = clock.get('frame_number'), clock.get('logic_tick_ms')
    if not integer(frame_number) or frame_number < 0 or not integer(tick) or tick < 0:
        return reject('hks_clock_unavailable')
    result.update(collector_session_id=session, clock_source_identity=source,
                  source_sequences=sequence, hks_logic_frame=frame_number, hks_logic_tick_ms=tick,
                  bracketing_frame_intervals=[p.get('game_frame_interval') for p in packets],
                  bracketing_tick_intervals_ms=[p.get('game_tick_interval_ms') for p in packets])
    for p in packets:
        for key in ('game_frame_interval', 'game_tick_interval_ms'):
            values = p.get(key)
            if not isinstance(values, list) or len(values) != 2 or any(not integer(v) or v < 0 for v in values):
                return reject('bracketing_clock_interval_unavailable')
    if any(p.get('game_frame_interval') != [frame_number, frame_number] or
           p.get('game_tick_interval_ms') != [tick, tick] for p in packets):
        result['status'] = 'clock_crossing_or_disagreement_observed'
        return reject('bracketing_frame_or_tick_changed')
    if clock.get('paused') is not False:
        return reject('playback_not_confirmed_advancing')
    times = [before.get('observed_guest_start_ns'), before.get('observed_guest_end_ns'),
             frame.get('collector_start_guest_ns'), clock.get('observed_guest_ns'),
             frame.get('collector_end_guest_ns'), after.get('observed_guest_start_ns'),
             after.get('observed_guest_end_ns')]
    if any(not integer(t) or t <= 0 for t in times) or times != sorted(times):
        return reject('guest_read_interval_not_inside_clock_bracket')
    for name in ('native_core_observation', 'native_vision_observation', 'native_mechanics_observation'):
        native = frame.get(name)
        if not isinstance(native, dict) or native.get('session_id') != session or native.get('core_logic_tick_ms') != tick:
            return reject('native_channel_tick_or_session_mismatch')
    result.update(status='same_clock_frame_bracket_observed',
                  clock_bracket_eligible_for_position_pairing=True,
                  guest_bracket_interval_ns=[times[0], times[-1]],
                  hks_guest_read_interval_ns=[times[2], times[4]])
    return result
