"""Typed shared/replay commands for ANY participating hero, never screen input.

Queued commands can be in the FUTURE. Decoding/owner attribution does not prove
execution and does not enable training. Coordinate world calibration is separate.
"""
import struct

MASK = 0x00ffffffffffffff
BASE = {'_playerID': 0x1c, '_frameNum': 0x20, '_cmdId': 0x24, '_cmdType': 0x28}
LAYOUTS = {
    'PlayerSCMoveDirCommand': ({'info': 0x2a}, 0x2c),
    'PlayerSCCommonAttackCommand': ({'start': 0x29, 'objID': 0x2a}, 0x2c),
    'MoveDirectionCommand': ({'Degree': 0x2a, 'nSeq': 0x2c}, 0x2d),
    'RotateDirectionCommand': ({'Degree': 0x2a, 'nSeq': 0x2c}, 0x2d),
    'UseCommonAttackCommand': ({'Start': 0x29, 'uiRealObjID': 0x2c}, 0x30),
    'UseDirectionalSkillCommand': ({'Degree': 0x3a, 'secData1': 0x3c, 'secData2': 0x40, 'secData3': 0x44}, 0x48),
    'UsePositionSkillCommand': ({'Position': 0x3c, 'iSkillID': 0x44}, 0x48),
    'UseObjectiveSkillCommand': ({'CustomInt': 0x39}, 0x3a),
    'StopMoveCommand': ({}, 0x29),
    'StopRotateCommand': ({}, 0x29),
}
SKILL = {'SlotType': 0x2c, 'SkillSeq': 0x30, 'dwObjectID': 0x34, 'bDraged': 0x38}


class PlayerBindingUnavailable(ValueError):
    """Captain released or roster changed: unknown coverage, never empty action."""


def stable_player_bindings(before, after):
    """Only exact per-player endpoint agreement, no captain-transition guesses."""
    def index(rows):
        result = {}
        for row in rows:
            key = row['compressed_key'], row['player_id']
            if key in result:
                raise ValueError('Duplicate player binding key')
            result[key] = row
        if len({key[0] for key in result}) != len(result) or len({key[1] for key in result}) != len(result):
            raise ValueError('Ambiguous player binding map')
        return result
    left, right = index(before), index(after)
    stable = [row for key, row in left.items() if right.get(key) == row]
    unknown = sorted({key[1] for key in left.keys() | right.keys() if left.get(key) != right.get(key)})
    return stable, unknown


def stable_sender_binding(decoded, before, after):
    """PlayerId can be known even when this player's controlled actor changes."""
    stable_player_bindings(before, after)  # Validate uniqueness on both maps.
    right = {(row['compressed_key'], row['player_id']) for row in after}
    candidates = [row for row in before if (row['compressed_key'], row['player_id']) in right]
    key, player = decoded.get('compressed_player_key'), decoded.get('base_player_id_raw')
    matches = [row for row in candidates if row['compressed_key'] == key] if key is not None else [row for row in candidates if player and row['player_id'] == player]
    if len(matches) != 1:
        return None
    return {k: matches[0][k] for k in ('player_id', 'compressed_key')}


def collector_clock_identity(clock_pointer, collector_session):
    """Exact token(object,6) from the existing native collector, no time fit."""
    mask64 = (1 << 64) - 1
    v = (clock_pointer ^ collector_session ^ (6 << 40)) & mask64
    v = ((v ^ (v >> 30)) * 0xbf58476d1ce4e5b9) & mask64
    v = ((v ^ (v >> 27)) * 0x94d049bb133111eb) & mask64
    return (v ^ (v >> 31)) | 1


def verify_command_read_evidence(snapshot):
    """Check saved raw rows and positive stability flags against ordered reads."""
    reads = snapshot['read_capture']; cursor = 0; stable = raw_count = 0
    array = struct.unpack_from('<Q', bytes.fromhex(snapshot['queue_before_hex']), 8)[0] & MASK
    for row in snapshot['commands']:
        if row.get('status') != 'raw_observed':
            continue
        at = int(row['address'], 0); raw = bytes.fromhex(row['raw_hex'])
        while cursor < len(reads):
            r = reads[cursor]; cursor += 1
            if int(r['address'], 0) == at and r['size'] == 0x80:
                if bytes.fromhex(r['data_hex']) != raw:
                    raise ValueError('Saved command row differs from first raw read')
                break
        else:
            raise ValueError('Command raw read evidence missing')
        raw_count += 1
        if row.get('declared_bytes_stable') is not True:
            continue
        length = LAYOUTS.get(row['class_name'], ({}, 0x80))[1]
        while cursor < len(reads):
            r = reads[cursor]; cursor += 1
            if int(r['address'], 0) == at and r['size'] == length:
                if bytes.fromhex(r['data_hex']) != raw[:length]:
                    raise ValueError('Positive command stability flag differs from reread')
                break
        else:
            raise ValueError('Command stability reread missing')
        if cursor >= len(reads):
            raise ValueError('Command array slot verification missing')
        slot = reads[cursor]; cursor += 1
        expected_slot = array + 0x18 + row['array_index'] * 8
        if (int(slot['address'], 0) != expected_slot or slot['size'] != 8 or
                struct.unpack('<Q', bytes.fromhex(slot['data_hex']))[0] & MASK != at):
            raise ValueError('Command source queue slot differs')
        stable += 1
    return {'raw_command_rows_verified': raw_count, 'stable_command_rows_verified': stable}


def capture_player_bindings(read, base):
    """Actual compressed-index -> PlayerId -> Captain ActorLinker identity map.

    Field offsets are verified against live FieldInfo, dictionary entries and
    pool-handle generations are double checked. No UID/name/account data is read.
    """
    cache = {}
    def ptr(at):
        value = struct.unpack('<Q', read(at, 8))[0] & MASK
        if not 0x10000 <= value < (1 << 48):
            raise ValueError('Player mapping pointer unavailable')
        return value
    def text(at):
        return read(at, 128).split(b'\0', 1)[0].decode('ascii')
    def verify(obj, name, expected):
        cp = ptr(obj); key = cp, name, tuple(expected.items())
        if key in cache:
            return
        if text(ptr(cp + 0x10)) != name:
            raise ValueError('Player map class mismatch: ' + name)
        count = struct.unpack('<H', read(cp + 0x124, 2))[0]
        if count > 512:
            raise ValueError('Player map field count exceeds bound')
        table = read(ptr(cp + 0x80), count * 32) if count else b''
        for wanted, at in expected.items():
            found = False
            for i in range(count):
                np, _, parent, offset, _ = struct.unpack_from('<QQQiI', table, i * 32)
                if parent != cp:
                    raise ValueError('Player map field parent mismatch')
                if offset == at:
                    try:
                        found = text(np) == wanted
                    except (ValueError, UnicodeError):
                        continue
                    if found:
                        break
            if not found:
                raise ValueError('Player map field layout changed: ' + name + '.' + wanted)
        cache[key] = True
    # This MethodInfo global was resolved from PlayerSC OnReceive and checked
    # against the live Singleton<GamePlayerCenter> registration in the evidence.
    method = ptr(base + (0x4000340d4ea0 - 0x400026200000))
    singleton = ptr(method + 0x20)
    if text(ptr(singleton + 0x10)) != 'Singleton`1':
        raise ValueError('GamePlayerCenter singleton registration changed')
    center = ptr(ptr(singleton + 0xb8))
    verify(center, 'GamePlayerCenter', {'compressPlayerInfo': 0x58})
    compress = ptr(center + 0x58); verify(compress, 'CmdCompressPlayerInfo', {'m_compressPlayerList': 8})
    view = ptr(compress + 8); verify(view, 'DictionaryView`2', {'Context': 8})
    dictionary = ptr(view + 8)
    verify(dictionary, 'Dictionary`2', {'_entries': 0x10, '_count': 0x18, '_freeCount': 0x20, '_version': 0x24})
    header = read(dictionary + 0x10, 24)
    entries, count, _, free_count, version = struct.unpack('<Q4i', header)
    entries &= MASK
    capacity = struct.unpack('<Q', read(entries + 0x10, 8))[0]
    if not 0 <= free_count <= count <= 40 or not count <= capacity <= 128:
        raise ValueError('Player dictionary exceeds expected roster bound')
    raw = read(entries + 0x18, count * 24) if count else b''
    rows = []
    for i in range(count):
        code, _, key, player = struct.unpack_from('<iiI4xQ', raw, i * 24)
        if code < 0:
            continue
        player &= MASK
        verify(player, 'Player', {'playerCamp': 8, 'campPos': 0xc, 'PlayerId': 0x20,
                                 'captainConfigID': 0x1a8, 'Captain': 0x1c0})
        camp_pos = read(player + 8, 8); camp, pos = struct.unpack('<II', camp_pos)
        player_id_raw = read(player + 0x20, 4); player_id = struct.unpack('<I', player_id_raw)[0]
        hero_raw = read(player + 0x1a8, 4); hero = struct.unpack('<I', hero_raw)[0]
        captain = read(player + 0x1c0, 16); generation, linker = struct.unpack('<QQ', captain); linker &= MASK
        if not 0x10000 <= linker < (1 << 48):
            raise PlayerBindingUnavailable('Player captain released or unavailable; active match is not confirmed')
        verify(linker, 'ActorLinker', {'ObjID': 0x4ac, '<CoreSeq>k__BackingField': 0x4a8})
        pool = read(linker + 8, 8); ids = read(linker + 0x4a8, 8)
        sequence, object_id = struct.unpack('<II', ids)
        if struct.unpack('<Q', pool)[0] != generation or camp not in (1, 2) or not player_id or not hero or not object_id:
            raise ValueError('Player captain pool generation/identity unavailable')
        if (read(player + 8, 8) != camp_pos or read(player + 0x20, 4) != player_id_raw or
                read(player + 0x1a8, 4) != hero_raw or read(player + 0x1c0, 16) != captain or
                read(linker + 8, 8) != pool or read(linker + 0x4a8, 8) != ids):
            raise ValueError('Player binding changed during capture')
        rows.append({'compressed_key': key, 'player_id': player_id, 'camp_position': pos,
                     'actor_identity': [object_id, sequence, hero, camp], 'captain_pool_generation': generation,
                     'source': 'checked_GamePlayerCenter_CmdCompressPlayerInfo_Player_Captain_ActorLinker'})
    if read(dictionary + 0x10, 24) != header or (read(entries + 0x18, count * 24) if count else b'') != raw:
        raise ValueError('Player dictionary changed during capture')
    if (len({r['compressed_key'] for r in rows}) != len(rows) or
            len({r['player_id'] for r in rows}) != len(rows) or
            len({tuple(r['actor_identity']) for r in rows}) != len(rows)):
        raise ValueError('Ambiguous player/captain mapping')
    return rows


def _fields(classes, cp, name, expected):
    seen = set()
    for _ in range(8):
        key = hex(cp)
        if key in seen or key not in classes:
            break
        seen.add(key); row = classes[key]
        if row['name'] == name:
            fields = {f['name']: f['offset'] for f in row['fields']}
            if any(fields.get(k) != v for k, v in expected.items()):
                raise ValueError('Shared command field layout mismatch: ' + name)
            return
        cp = int(row.get('parent', '0'), 0)
    raise ValueError('Shared command inheritance unavailable: ' + name)


def decode_shared_command(row, classes, bindings):
    """Decode declared command fields and bind the real actor, including SC bits.

    SC movement owner key is info>>11; sign/magnitude direction uses bits 0..8.
    SC attack owner key is start>>3; lower three bits remain an unproven raw
    attack state. These operations come from replicated/replay frame commands.
    """
    out = {'source': 'shared_scheduled_frame_command', 'decode_status': 'unknown', 'kind': 'unknown',
           'fields': {}, 'actor_identity': None, 'hero_id': None, 'player_id': None,
           'execution_verified': False, 'training_enabled': False,
           'physical_input_observed': False, 'world_coordinates_calibrated': False,
           'read_stability_verified': row.get('declared_bytes_stable') is True}
    try:
        raw = bytes.fromhex(row['raw_hex']); cp = int(row['class_pointer'], 0); name = row['class_name']
        if len(raw) < 0x29 or struct.unpack_from('<Q', raw)[0] & MASK != cp:
            raise ValueError('Shared command base bytes/type identity incomplete')
        _fields(classes, cp, 'FrameCommand', BASE)
        if name not in LAYOUTS:
            player_id = struct.unpack_from('<I', raw, 0x1c)[0]
            out.update(class_name=name, reason='command_type_not_yet_decoded',
                       frame_number_raw=struct.unpack_from('<I', raw, 0x20)[0], base_player_id_raw=player_id)
            matches = [b for b in bindings if b.get('player_id') == player_id]
            if len(matches) == 1:
                identity = matches[0]['actor_identity']
                if len(identity) != 4 or any(type(v) is not int for v in identity):
                    raise ValueError('Incomplete mapped actor identity')
                out.update(actor_identity=list(identity), hero_id=identity[2], player_id=player_id,
                           owner_binding_scope='captured_player_roster_not_yet_per_command_frame_confirmation')
            return out
        own_fields, size = LAYOUTS[name]
        if len(raw) < size or struct.unpack_from('<Q', raw)[0] & MASK != cp:
            raise ValueError('Shared command bytes/type identity incomplete')
        _fields(classes, cp, 'FrameCommand', BASE); _fields(classes, cp, name, own_fields)
        player_id = struct.unpack_from('<I', raw, 0x1c)[0]
        out.update(class_name=name, frame_number_raw=struct.unpack_from('<I', raw, 0x20)[0],
                   command_id_raw=struct.unpack_from('<I', raw, 0x24)[0])
        fields = {}; compressed = None
        if name == 'PlayerSCMoveDirCommand':
            info = struct.unpack_from('<H', raw, 0x2a)[0]; magnitude = info & 255
            compressed = info >> 11
            fields = {'info_raw': info, 'degree_raw': -magnitude if info & 0x100 else magnitude,
                      'unresolved_flags_raw': (info >> 9) & 3}
            kind = 'move_direction'
        elif name == 'PlayerSCCommonAttackCommand':
            start = raw[0x29]; compressed = start >> 3
            fields = {'start_raw': start, 'attack_state_raw': start & 7,
                      'target_object_id': struct.unpack_from('<H', raw, 0x2a)[0]}
            kind = 'basic_attack'
        elif name in ('MoveDirectionCommand', 'RotateDirectionCommand'):
            fields = {'degree_raw': struct.unpack_from('<h', raw, 0x2a)[0], 'sequence_raw': raw[0x2c]}
            kind = 'move_direction' if name == 'MoveDirectionCommand' else 'rotate_direction'
        elif name == 'UseCommonAttackCommand':
            fields = {'start_raw': raw[0x29], 'target_object_id': struct.unpack_from('<I', raw, 0x2c)[0]}
            kind = 'basic_attack'
        elif name in ('StopMoveCommand', 'StopRotateCommand'):
            kind = 'stop_move' if name == 'StopMoveCommand' else 'stop_rotate'
        else:
            _fields(classes, cp, 'SkillCommand', SKILL)
            fields = {'slot_raw': struct.unpack_from('<I', raw, 0x2c)[0],
                      'skill_sequence_raw': struct.unpack_from('<H', raw, 0x30)[0],
                      'target_object_id': struct.unpack_from('<I', raw, 0x34)[0], 'drag_flag_raw': raw[0x38]}
            if name == 'UseDirectionalSkillCommand':
                fields.update(degree_raw=struct.unpack_from('<h', raw, 0x3a)[0], secure_raw=list(struct.unpack_from('<3i', raw, 0x3c)))
                kind = 'directional_skill'
            elif name == 'UsePositionSkillCommand':
                fields.update(position_raw=list(struct.unpack_from('<2i', raw, 0x3c)), skill_id_raw=struct.unpack_from('<i', raw, 0x44)[0])
                kind = 'position_skill'
            else:
                fields.update(custom_int_byte_raw=raw[0x39]); kind = 'target_skill'
        candidates = [b for b in bindings if b.get('compressed_key') == compressed] if compressed is not None else [b for b in bindings if b.get('player_id') == player_id]
        out.update(decode_status='decoded_declared_fields', kind=kind, fields=fields,
                   base_player_id_raw=player_id, compressed_player_key=compressed)
        if len(candidates) != 1:
            return dict(out, reason='sender_binding_missing_or_ambiguous')
        binding = candidates[0]; identity = binding['actor_identity']
        if len(identity) != 4 or any(type(v) is not int for v in identity):
            raise ValueError('Incomplete mapped actor identity')
        out.update(actor_identity=list(identity), hero_id=identity[2], player_id=binding['player_id'],
                   owner_binding_scope='captured_player_roster_not_yet_per_command_frame_confirmation')
    except (ValueError, KeyError, IndexError, struct.error) as error:
        out.update(decode_status='unknown', reason=str(error), actor_identity=None, hero_id=None)
    return out
