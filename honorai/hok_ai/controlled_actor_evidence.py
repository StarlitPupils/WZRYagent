"""Same-frame Captain observations, distinguished from execution-order proof."""


def paired_binding_observations(frame):
    pair = frame.get('player_binding_observation') or {}
    before, after = pair.get('before') or {}, pair.get('after') or {}
    clock = frame.get('match_clock') or {}
    try:
        if any(packet.get('protocol') != 'HPB1' or packet.get('status') != 0 or packet.get('flags') != 7 or
               packet.get('session_id') != frame.get('session_id') or
               packet.get('clock_source_identity') != clock.get('source_identity') or
               packet['game_frame_interval'][0] != packet['game_frame_interval'][1] or
               packet['game_tick_interval_ms'][0] != packet['game_tick_interval_ms'][1] for packet in (before, after)):
            return []
        first, last = before['game_frame_interval'][0], after['game_frame_interval'][0]
        tick1, tick2 = before['game_tick_interval_ms'][0], after['game_tick_interval_ms'][0]
        if (not first <= clock['frame_number'] <= last or last - first > 3 or
                not tick1 <= clock['logic_tick_ms'] <= tick2 or tick2 - tick1 > 250 or
                not before['observed_guest_end_ns'] <= clock['observed_guest_ns'] <= after['observed_guest_start_ns']):
            return []
        return [before, after]
    except (KeyError, TypeError, IndexError):
        return []


def observed_captain(packets, *, player_id, compressed_key):
    """One conflicting/unavailable observation prevents choosing an actor."""
    if type(player_id) is not int or player_id <= 0:
        return {'status': 'unavailable', 'reason': 'sender_player_id_unknown'}
    rows = []
    for packet in packets:
        matches = [row for row in packet['players'] if row['compressed_key'] == compressed_key] if compressed_key is not None else [row for row in packet['players'] if row['player_id'] == player_id]
        if len(matches) != 1:
            return {'status': 'unknown', 'reason': 'player_missing_or_ambiguous_in_binding_packet'}
        rows.append((packet['sequence'], matches[0]))
    if not rows:
        return {'status': 'unavailable', 'reason': 'no_same_frame_binding_snapshot'}
    if any(row.get('row_status') != 0 or row.get('same_frame_binding_observed') is not True or row.get('player_id') != player_id or not row.get('actor_identity') for _, row in rows):
        return {'status': 'unknown', 'reason': 'controlled_actor_read_unavailable_or_changed'}
    identities = {(tuple(row['actor_identity']), row['captain_pool_generation']) for _, row in rows}
    if len(identities) != 1:
        return {'status': 'unknown', 'reason': 'controlled_actor_changed_within_logic_frame'}
    identity, generation = next(iter(identities))
    return {'status': 'observed_same_frame', 'actor_identity': list(identity), 'captain_pool_generation': generation,
            'source_sequences': sorted({sequence for sequence, _ in rows}),
            'execution_order_verified': False}
