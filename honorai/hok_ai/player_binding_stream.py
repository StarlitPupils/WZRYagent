"""Optional HPB1 same-logic-frame Captain snapshots; never execution evidence."""
import struct
import zlib

HEADER, ROW, MAX_PLAYERS = 112, 48, 40
STATUSES = {0: 'same_frame_read', 1: 'unavailable', 2: 'changed_during_read', 4: 'bounds_or_identity_rejected', 5: 'inactive_or_empty'}


def frame_size(header):
    if len(header) != HEADER or header[:6] != b'HPB1\x01\x01':
        raise ValueError('Unsupported player-binding header')
    size = struct.unpack_from('<I', header, 8)[0]
    count, width = struct.unpack_from('<HH', header, 84)
    if struct.unpack_from('<H', header, 6)[0] != HEADER or count > MAX_PLAYERS or width != ROW or size != HEADER + count * ROW or any(header[100:]):
        raise ValueError('Invalid player-binding frame bounds')
    return size


def decode_frame(raw):
    if len(raw) < HEADER or len(raw) != frame_size(raw[:HEADER]):
        raise ValueError('Incomplete player-binding frame')
    crc = zlib.crc32(raw[:12]); crc = zlib.crc32(bytes(4), crc); crc = zlib.crc32(raw[16:], crc) & 0xffffffff
    if crc != struct.unpack_from('<I', raw, 12)[0]:
        raise ValueError('Player-binding checksum differs')
    session, sequence, start, end, source, tick1, tick2 = struct.unpack_from('<7Q', raw, 16)
    frame1, frame2, status = struct.unpack_from('<3I', raw, 72)
    count = struct.unpack_from('<H', raw, 84)[0]
    dictionary = struct.unpack_from('<Q', raw, 88)[0]
    flags = struct.unpack_from('<I', raw, 96)[0]
    if not session or not sequence or end < start or status not in STATUSES or flags & ~7:
        raise ValueError('Invalid player-binding scope or status')
    if (flags & 1 and not source) or (flags & 4 and (frame1 != frame2 or tick1 != tick2)):
        raise ValueError('Player-binding clock flags contradict fields')
    if status == 0 and (flags != 7 or not dictionary or not count):
        raise ValueError('Positive binding status lacks stable evidence')
    players, keys, ids = [], set(), set()
    for i in range(count):
        key, player, oid, core, hero, camp, generation, row_status, pos, reserved = struct.unpack_from('<6IQIIQ', raw, HEADER + i * ROW)
        if reserved or row_status not in (0, 1, 2, 4) or key in keys or (player and player in ids):
            raise ValueError('Duplicate or invalid player-binding row')
        keys.add(key)
        if player:
            ids.add(player)
        if row_status == 0 and (not player or not oid or not core or not hero or not generation or camp not in (1, 2) or key > 31):
            raise ValueError('Positive player binding lacks full identity')
        usable = status == 0 and row_status == 0
        players.append({'compressed_key': key, 'player_id': player, 'row_status': row_status,
                        'actor_identity': [oid, core, hero, camp] if usable else None,
                        'actor_identity_raw': [oid, core, hero, camp], 'captain_pool_generation': generation,
                        'camp_position': pos, 'same_frame_binding_observed': usable})
    return {'schema': 'hok-player-binding-observation-v1', 'protocol': 'HPB1', 'session_id': session,
            'sequence': sequence, 'observed_guest_start_ns': start, 'observed_guest_end_ns': end,
            'clock_source_identity': source, 'game_frame_interval': [frame1, frame2],
            'game_tick_interval_ms': [tick1, tick2], 'status': status, 'status_name': STATUSES[status],
            'dictionary_source_identity': dictionary, 'flags': flags, 'players': players,
            'same_logic_frame_observed': status == 0, 'execution_verified': False,
            'controlled_actor_at_command_frame_verified': False, 'training_enabled': False}


def pull_on_client(client):
    client.socket.sendall(b'PBID')
    header = client.exact(HEADER)
    raw = header + client.exact(frame_size(header) - HEADER)
    frame = decode_frame(raw)
    if client.session == frame['session_id'] and frame['sequence'] <= client.sequence:
        raise ValueError('Non-monotonic player-binding sequence')
    client.session, client.sequence = frame['session_id'], frame['sequence']
    return frame, raw
