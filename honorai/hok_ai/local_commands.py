"""Typed observations of the local FrameWindow ring, without game invocation.

Only directional-skill payloads receive skill-field decoding. Other command
classes retain their type and outer sequence, avoiding invented skill values.
"""
import struct
import time

MASK = 0x00ffffffffffffff
CHAIN = ('CSDT_GAMING_UPER_INFO_EXTEND', 'UN_GAMING_UPER_DT_EXTEND',
         'CSDT_GAMING_CSSYNCINFO', 'CSDT_GAMING_CSSYNCUN')


def capture_local_commands(read, frame_window, *, recent=12, include_raw=False):
    if type(recent) is not int or not 1 <= recent <= 64:
        raise ValueError('recent must be in 1..64')
    result = dict(success=False, commands=None, frame_window=hex(frame_window),
                  atomic_snapshot=False, target_writes=False, game_code_called=False,
                  observed_host_start_ns=time.monotonic_ns())
    captured, names = {}, {}

    def take(at, size):
        if not 0x10000 <= at <= (1 << 48)-size or not 0 < size <= 65536:
            raise ValueError('Invalid local command read')
        if (at, size) not in captured:
            if len(captured) >= 2048:
                raise ValueError('Local command read budget exhausted')
            data = bytes(read(at, size))
            if len(data) != size:
                raise OSError('Short local command read')
            captured[at, size] = data
        return captured[at, size]

    def ptr(at):
        p = struct.unpack('<Q', take(at, 8))[0] & MASK
        if not 0x10000 <= p < (1 << 48):
            raise ValueError('Invalid local command pointer')
        return p

    def name(obj):
        klass = ptr(obj)
        if klass not in names:
            raw = take(ptr(klass+0x10), 128)
            if b'\0' not in raw:
                raise ValueError('Unterminated command class name')
            names[klass] = raw.split(b'\0', 1)[0].decode('ascii')
        return names[klass]

    try:
        if name(frame_window) != 'FrameWindow':
            raise ValueError('FrameWindow class mismatch')
        fields = take(frame_window+0x214, 44)
        general = struct.unpack_from('<H', fields)[0]
        array = struct.unpack_from('<Q', fields, 4)[0] & MASK
        now, next_index = struct.unpack_from('<II', fields, 12)
        send = struct.unpack_from('<i', fields, 40)[0]
        capacity = struct.unpack('<Q', take(array+0x10, 8))[0]
        if capacity != 900 or not 0 <= next_index < capacity or not 0 <= now < capacity:
            raise ValueError('Invalid local command ring bounds')
        commands = []
        for i in range(min(recent, capacity)):
            index = (next_index-1-i) % capacity
            raw = struct.unpack('<Q', take(array+0x18+index*8, 8))[0] & MASK
            entry = dict(ring_index=index, outer=hex(raw), status='empty')
            commands.append(entry)
            if not raw:
                continue
            try:
                at, chain = raw, []
                for depth, expected in enumerate(CHAIN):
                    actual = name(at)
                    if actual != expected:
                        raise ValueError('Unexpected local command chain class: '+actual)
                    chain.append(dict(object=hex(at), class_name=actual))
                    at = ptr(at+(0x18 if depth == 0 else 0x10))
                payload_name = name(at)
                entry.update(status='typed', chain=chain, payload=hex(at), payload_class=payload_name,
                             outer_sequence=struct.unpack('<I', take(raw+0xc, 4))[0])
                if payload_name == 'CSDT_CMD_USEDIRECTIONALSKILL':
                    payload = take(at, 0x28)
                    entry['directional_skill'] = dict(slot=payload[0xc],
                        degree=struct.unpack_from('<h', payload, 0xe)[0],
                        target_object_id=struct.unpack_from('<I', payload, 0x10)[0],
                        secure_raw=list(struct.unpack_from('<3i', payload, 0x14)),
                        skill_sequence=struct.unpack_from('<H', payload, 0x20)[0], drag_flag=payload[0x22])
            except (OSError, ValueError, UnicodeError, struct.error) as error:
                entry.update(status='unavailable', diagnostic=str(error))
        if any(bytes(read(at, n)) != data for (at, n), data in captured.items()):
            raise ValueError('Local command ring changed during capture')
        result.update(success=True, commands=commands, general_skill_sequence=general,
                      ring_read_index=now, ring_write_index=next_index, send_command_sequence=send)
    except (OSError, ValueError, UnicodeError, struct.error) as error:
        result.update(success=False, commands=None, diagnostic=str(error))
    result['observed_host_end_ns'] = time.monotonic_ns()
    if include_raw:
        result['read_capture'] = [dict(address=hex(at), size=n, data_hex=data.hex())
                                  for (at, n), data in captured.items()]
    return result


def correlate_local_skill(before, after, slot):
    """Associate exactly one skill-sequence increment with a new typed command.

    This proves neither the executed target nor server acceptance. Returning
    no unique match is unknown, rather than a command rejection.
    """
    result = dict(verified=False, command=None, server_input_acknowledgement_verified=False,
                  full_input_command_verified=False, explicit_game_input_rejection_event_verified=False)
    if (not before.get('success') or not after.get('success') or
            before.get('frame_window') != after.get('frame_window')):
        return dict(result, diagnostic='missing_or_changed_window')
    seq = before['general_skill_sequence']
    if (after['general_skill_sequence']-seq) & 0xffff != 1:
        return dict(result, diagnostic='not_exactly_one_skill_sequence_increment')
    old = {c.get('outer_sequence') for c in before['commands'] if c.get('status') == 'typed'}
    found = [c for c in after['commands'] if c.get('status') == 'typed' and
             c.get('outer_sequence') not in old and c.get('directional_skill', {}).get('slot') == slot and
             c['directional_skill']['skill_sequence'] == seq]
    if len(found) != 1:
        return dict(result, diagnostic='missing_or_ambiguous_new_directional_command')
    return dict(result, verified=True, command=found[0])
