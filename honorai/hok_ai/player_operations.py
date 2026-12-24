"""Opt-in player command observations; the legacy receiver API is unchanged.

Layouts are specific to the saved 12.1.1.1 managed objects, not network bytes.
Requests do not establish execution, hits, rejection, or server acceptance.
"""
import copy
import json
import struct
import time

from .local_commands import capture_local_commands


SCHEMA = 'hok-player-operations-v1'
SIZES = {'CSDT_CMD_MOVE': 0x10, 'CSDT_CMD_BASEATTACK': 0x14,
         'CSDT_CMD_USEOBJECTIVESKILL': 0x1c, 'CSDT_CMD_USEDIRECTIONALSKILL': 0x28,
         'CSDT_CMD_USEPOSITIONSKILL': 0x24,
         'FRAMEPKG_CMD_PLAYER_CANCEL_SKILL': 0x18, 'FRAMEPKG_CMD_STOPMOVE': 0x10}


def decode_operation(payload_class, data, *, position=None):
    """Decode an explicitly typed managed object. Unknown classes stay unknown.

    FRAMEPKG cancellation is a separate protocol shape; it is not evidence that
    a local aim-cancel generated a command in the FrameWindow ring.
    """
    if payload_class not in SIZES:
        return None
    if len(data) < SIZES[payload_class]:
        raise ValueError('Truncated managed operation object')
    u32 = lambda at: struct.unpack_from('<I', data, at)[0]
    i32 = lambda at: struct.unpack_from('<i', data, at)[0]
    u16 = lambda at: struct.unpack_from('<H', data, at)[0]
    i16 = lambda at: struct.unpack_from('<h', data, at)[0]
    kind, fields = None, None
    if payload_class == 'CSDT_CMD_MOVE':
        kind, fields = 'move_request', {'degree_raw': i16(0xc), 'move_sequence': data[0xe]}
    elif payload_class == 'CSDT_CMD_BASEATTACK':
        kind, fields = 'basic_attack_request', {'start_raw': data[0xc], 'target_object_id': u32(0x10)}
    elif payload_class == 'CSDT_CMD_USEOBJECTIVESKILL':
        kind, fields = 'target_skill_request', {'slot': data[0xc], 'target_object_id_raw': i32(0x10),
            'custom_int_raw': data[0x14], 'skill_sequence': u16(0x16), 'drag_flag_raw': u32(0x18)}
    elif payload_class == 'CSDT_CMD_USEDIRECTIONALSKILL':
        kind, fields = 'directional_skill_request', {'slot': data[0xc], 'degree_raw': i16(0xe),
            'target_object_id': u32(0x10), 'secure_raw': list(struct.unpack_from('<3i', data, 0x14)),
            'skill_sequence': u16(0x20), 'drag_flag_raw': data[0x22]}
    elif payload_class == 'CSDT_CMD_USEPOSITIONSKILL':
        if position is None or len(position) < 0x14:
            raise ValueError('Position-skill nested object unavailable')
        kind, fields = 'position_skill_request', {'slot': data[0xc],
            'position_raw': list(struct.unpack_from('<2i', position, 0xc)),
            'skill_sequence': u16(0x18), 'target_object_id': u32(0x1c), 'drag_flag_raw': data[0x20]}
    elif payload_class == 'FRAMEPKG_CMD_PLAYER_CANCEL_SKILL':
        kind, fields = 'protocol_cancel_skill', {'object_id': u32(0xc), 'parameter_raw': i32(0x10), 'slot': data[0x14]}
    elif payload_class == 'FRAMEPKG_CMD_STOPMOVE':
        kind, fields = 'protocol_stop_move', {'reserve_raw': data[0xc]}
    return {'kind': kind, 'fields': fields, 'payload_class': payload_class,
            'source': 'local_command' if payload_class.startswith('CSDT_') else 'frame_protocol_object',
            'execution_verified': False, 'server_acknowledgement_verified': False,
            'manual_touch_verified': False, 'live_semantics_verified': False}


def capture_player_commands(read, frame_window, *, recent=64, include_raw=False):
    """Extend a copy of a legacy observation; default legacy reads never change."""
    result = capture_local_commands(read, frame_window, recent=recent, include_raw=True)
    result['operation_schema'] = SCHEMA
    if result['success']:
        ranges = {(int(r['address'], 0), r['size']): bytes.fromhex(r['data_hex']) for r in result['read_capture']}

        def take(address, size):
            if not 0x10000 <= address <= (1 << 48) - size or not 0 < size <= 65536:
                raise ValueError('Invalid operation read range')
            key = address, size
            if key not in ranges:
                if len(ranges) >= 2048:
                    raise ValueError('Operation read budget exhausted')
                raw = bytes(read(address, size))
                if len(raw) != size:
                    raise OSError('Short operation read')
                ranges[key] = raw
            return ranges[key]

        for command in result['commands']:
            if command.get('diagnostic') == 'Unexpected local command chain class: CSDT_GAMING_CCSYNCINFO_EXTEND':
                try:
                    def ptr(at):
                        return struct.unpack('<Q', take(at, 8))[0] & 0x00ffffffffffffff
                    def name(at):
                        return take(ptr(ptr(at) + 0x10), 128).split(b'\0', 1)[0].decode('ascii')
                    outer = int(command['outer'], 0)
                    union = ptr(outer + 0x18)
                    payload = ptr(union + 0x10)
                    if (name(outer), name(union), name(payload)) != (
                            'CSDT_GAMING_UPER_INFO_EXTEND', 'UN_GAMING_UPER_DT_EXTEND',
                            'CSDT_GAMING_CCSYNCINFO_EXTEND'):
                        raise ValueError('CCSync class chain changed')
                    length = struct.unpack('<H', take(payload + 0xc, 2))[0]
                    array = ptr(payload + 0x10)
                    capacity = struct.unpack('<Q', take(array + 0x10, 8))[0]
                    if not 0 <= length <= capacity <= 4096:
                        raise ValueError('CCSync bounded buffer length mismatch')
                    command.update(status='typed', payload=hex(payload),
                                   payload_class='CSDT_GAMING_CCSYNCINFO_EXTEND',
                                   outer_sequence=struct.unpack('<I', take(outer + 0xc, 4))[0],
                                   ccsync_raw_hex=take(array + 0x18, length).hex() if length else '',
                                   ccsync_semantics_verified=False)
                    command.pop('diagnostic', None)
                except (OSError, ValueError, UnicodeError, struct.error) as error:
                    command['operation_diagnostic'] = str(error)
            if command.get('status') != 'typed':
                continue
            payload_class = command['payload_class']
            command['operation'] = None
            # FRAMEPKG objects do not belong to the proven CSDT local chain.
            if payload_class not in SIZES or not payload_class.startswith('CSDT_'):
                continue
            try:
                at = int(command['payload'], 0)
                raw = take(at, SIZES[payload_class])
                nested = None
                if payload_class == 'CSDT_CMD_USEPOSITIONSKILL':
                    pointer = struct.unpack_from('<Q', raw, 0x10)[0] & 0x00ffffffffffffff
                    nested = take(pointer, 0x14)
                command['operation'] = decode_operation(payload_class, raw, position=nested)
            except (ValueError, OSError, struct.error) as error:
                command['operation_diagnostic'] = str(error)
        try:
            if any(bytes(read(at, n)) != raw for (at, n), raw in ranges.items()):
                raise ValueError('Operation ranges changed during capture')
        except (ValueError, OSError) as error:
            result.update(success=False, commands=None, diagnostic=str(error))
        result['read_capture'] = [{'address': hex(at), 'size': n, 'data_hex': raw.hex()}
                                  for (at, n), raw in ranges.items()]
    if not include_raw:
        result.pop('read_capture', None)
    result['observed_host_end_ns'] = time.monotonic_ns()
    return result


class OperationJournal:
    """Incremental ring observations; outer sequence is not a unique action ID.

    A previous boundary must still exist unchanged in the next saved window.
    Missing boundaries are coverage gaps, never inferred rejection/cancellation.
    """
    def __init__(self):
        self.session = None
        self.boundary = None
        self.interrupted = False

    @staticmethod
    def token(command):
        return json.dumps(command, sort_keys=True, separators=(',', ':'), allow_nan=False)

    def update(self, snapshot, *, session_key):
        if not isinstance(session_key, str) or not session_key:
            raise ValueError('A nonempty process/session identity is required')
        out = {'schema': SCHEMA, 'events': [], 'status': 'unknown', 'coverage_complete': False,
               'observed_host_start_ns': snapshot.get('observed_host_start_ns'),
               'observed_host_end_ns': snapshot.get('observed_host_end_ns'),
               'session_key': session_key, 'execution_verified': False,
               'all_player_actions_captured': False}
        if not snapshot.get('success'):
            self.interrupted = True
            return dict(out, diagnostic=snapshot.get('diagnostic', 'snapshot_unavailable'))
        key = session_key, snapshot.get('frame_window')
        commands = [c for c in snapshot['commands'] if c.get('status') != 'empty']
        tokens = [self.token(c) for c in commands]
        if key != self.session or self.boundary is None:
            self.session = key
            self.boundary = tokens[0] if tokens else None
            self.interrupted = False
            return dict(out, status='baseline', historical_commands_not_emitted=len(commands))
        hits = [i for i, token in enumerate(tokens) if token == self.boundary]
        if len(hits) != 1:
            self.boundary = tokens[0] if tokens else None
            self.interrupted = True
            return dict(out, diagnostic='previous_ring_boundary_absent_or_ambiguous',
                        rebased_without_emitting_history=True)
        pending = commands[:hits[0]]
        unknown = any(c.get('status') != 'typed' for c in pending)
        for command in reversed(pending):
            operation = command.get('operation')
            out['events'].append({'outer_sequence': command.get('outer_sequence'),
                                  'ring_index': command.get('ring_index'),
                                  'payload_class': command.get('payload_class'),
                                  'operation': copy.deepcopy(operation),
                                  'ccsync_raw_hex': command.get('ccsync_raw_hex'),
                                  'decode_status': 'decoded' if operation else 'unknown'})
        if tokens:
            self.boundary = tokens[0]
        out.update(status='observed', coverage_complete=not unknown and not self.interrupted,
                   previous_read_interrupted=self.interrupted, command_read_unknown=unknown,
                   coverage_scope='overlapping_sampled_ring_window_only',
                   outer_sequence_is_unique_action_id=False)
        self.interrupted = False
        return out


def encode_operation_batch(batch):
    """Compact UTF-8 JSONL; a versioned sidecar, without legacy wire changes."""
    if batch.get('schema') != SCHEMA:
        raise ValueError('Unsupported operation schema')
    return (json.dumps(batch, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')
