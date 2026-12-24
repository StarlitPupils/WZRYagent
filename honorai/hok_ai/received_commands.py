"""Read replicated frame packets from the shared receive window, not local input.

This is a RAW acquisition layer. Payload action/player semantics are deliberately
unknown until separately decoded and verified. No hooks, code calls or writes.
"""
import copy
import hashlib
import struct
import time

MASK = 0x00ffffffffffffff
SCHEMA = 'received-frame-packets-v1'


def capture_received_packets(read, window, *, max_packets=64, byte_budget=4 * 1024 * 1024):
    if type(max_packets) is not int or not 1 <= max_packets <= 900 or not 16384 <= byte_budget <= 32 * 1024 * 1024:
        raise ValueError('Invalid receive-window capture bounds')
    result = {'schema': SCHEMA, 'success': False, 'packets': [], 'coverage_complete': False,
              'operation_fields_decoded': False, 'all_player_requests_captured': False,
              'absence_is_noop': False, 'target_writes': False, 'game_code_called': False,
              'observed_host_start_ns': time.monotonic_ns(), 'read_capture': [],
              'capture_limits': {'max_packets': max_packets, 'byte_budget': byte_budget}}
    consumed = 0
    classes = {}

    def take(at, n):
        nonlocal consumed
        if (not 0x10000 <= at <= (1 << 48) - n or not 0 < n <= 65536 or
                consumed + n > byte_budget or len(result['read_capture']) >= 8192):
            raise ValueError('Received packet read range/budget exceeded')
        raw = bytes(read(at, n))
        if len(raw) != n:
            raise OSError('Short receive-window read')
        consumed += n
        result['read_capture'].append({'address': hex(at), 'size': n, 'data_hex': raw.hex()})
        return raw

    def ptr(at):
        value = struct.unpack('<Q', take(at, 8))[0] & MASK
        if not 0x10000 <= value < (1 << 48):
            raise ValueError('Receive-window pointer unavailable')
        return value

    def string(at):
        data = take(at, 128)
        if b'\0' not in data:
            raise ValueError('Unterminated managed class/field name')
        return data.split(b'\0', 1)[0].decode('ascii')

    def klass(at):
        cp = ptr(at)
        if cp not in classes:
            name = string(ptr(cp + 0x10))
            classes[cp] = {'name': name}
        return cp, classes[cp]

    def fields(at, expected):
        cp, desc = klass(at)
        if desc['name'] != expected:
            raise ValueError('Received packet class mismatch: ' + desc['name'])
        if 'fields' not in desc:
            table = take(ptr(cp + 0x80), 8192)
            rows = {}
            for i in range(256):
                np, _, parent, offset, _ = struct.unpack_from('<QQQiI', table, i * 32)
                if parent & MASK != cp:
                    break
                if 8 <= offset <= 0x1000:
                    name = string(np & MASK)
                    if name in rows:
                        raise ValueError('Ambiguous managed field name')
                    rows[name] = offset
            desc['fields'] = rows
        return desc['fields']

    try:
        offsets = fields(window, 'FrameWindow')
        if '_receiveWindow' not in offsets:
            raise ValueError('Shared receive window field unavailable')
        array = ptr(window + offsets['_receiveWindow'])
        _, array_class = klass(array)
        if array_class['name'] != 'SCPKG_FRAPBOOT_SINGLE[]':
            raise ValueError('Unexpected receive-window element type')
        capacity = struct.unpack('<Q', take(array + 0x10, 8))[0]
        if capacity != 900:
            raise ValueError('Receive-window capacity changed')
        slots = take(array + 0x18, capacity * 8)
        selected = [(i, p & MASK) for i, (p,) in enumerate(struct.iter_unpack('<Q', slots)) if p & MASK]
        result.update(frame_window=hex(window), receive_array=hex(array), capacity=capacity,
                      nonnull_slots=len(selected), packet_limit=max_packets)
        # Read headers of all occupied slots to choose newest frame numbers,
        # rather than assuming physical array order equals game frame order.
        headers = []
        for index, packet in selected:
            layout = fields(packet, 'SCPKG_FRAPBOOT_SINGLE')
            if not {'dwKFrapsNo', 'wLen', 'szInfoBuff'}.issubset(layout):
                raise ValueError('Received packet fields unavailable')
            if max(layout[k] for k in ('dwKFrapsNo', 'wLen', 'szInfoBuff')) > 0x78:
                raise ValueError('Unexpected received packet header bounds')
            raw = take(packet, 0x80)
            frame = struct.unpack_from('<I', raw, layout['dwKFrapsNo'])[0]
            headers.append((frame, index, packet, layout, raw))
        for frame, index, packet, layout, raw in sorted(headers, reverse=True)[:max_packets]:
            if ptr(array + 0x18 + index * 8) != packet:
                raise ValueError('Received packet slot was replaced')
            length = struct.unpack_from('<H', raw, layout['wLen'])[0]
            data = struct.unpack_from('<Q', raw, layout['szInfoBuff'])[0] & MASK
            payload = b''
            if length:
                _, data_class = klass(data)
                if data_class['name'] not in ('Byte[]', 'byte[]'):
                    raise ValueError('Received payload is not a managed byte array')
                capacity_bytes = struct.unpack('<Q', take(data + 0x10, 8))[0]
                if not length <= capacity_bytes <= 65535:
                    raise ValueError('Received payload length exceeds bounded byte array')
                payload = take(data + 0x18, length)
            # Only compare declared header fields, not unrelated neighbouring
            # pooled objects returned by the bounded header read.
            header_fields = [(layout['dwKFrapsNo'], 4), (layout['wLen'], 2), (layout['szInfoBuff'], 8)]
            if (any(take(packet + off, size) != raw[off:off + size] for off, size in header_fields) or
                    (take(data + 0x18, length) if length else b'') != payload or
                    ptr(array + 0x18 + index * 8) != packet):
                raise ValueError('Received packet changed during capture')
            result['packets'].append({'frame_number_raw': frame, 'array_index': index,
                'payload_hex': payload.hex(), 'payload_sha256': hashlib.sha256(payload).hexdigest(),
                'operation_fields_decoded': False, 'sender_object_id': None,
                'source': 'shared_received_frame_packet', 'training_enabled': False})
        if ptr(window + offsets['_receiveWindow']) != array or struct.unpack('<Q', take(array + 0x10, 8))[0] != capacity:
            raise ValueError('Receive window root/capacity changed during capture')
        # Completed selected packets may be stable while NEW frames arrive in
        # other slots. Such arrivals are expected; do not require the entire
        # global command stream to stop for a read to succeed.
        result['receive_array_changed_during_capture'] = take(array + 0x18, capacity * 8) != slots
        result.update(success=True, sampled_packet_window_stable=True,
                      packet_window_truncated=len(selected) > max_packets)
    except (OSError, ValueError, UnicodeError, struct.error) as error:
        # Preserve partial raw evidence but never emit partially verified packets.
        result.update(diagnostic=str(error), packets=[], sampled_packet_window_stable=False)
    result['observed_host_end_ns'] = time.monotonic_ns()
    result['captured_bytes'] = consumed
    return result


class ReceivedPacketJournal:
    """Retain raw received frames; absence and unparsed payloads remain unknown."""
    def __init__(self):
        self.context = None
        self.last = {}
        self.interrupted = False

    def update(self, snapshot, *, session_key):
        if not isinstance(session_key, str) or not session_key:
            raise ValueError('Process/session key required')
        result = {'schema': SCHEMA, 'status': 'unknown', 'events': [], 'coverage_complete': False,
                  'session_key': session_key, 'absence_is_noop': False,
                  'operation_fields_decoded': False, 'all_player_requests_captured': False,
                  'observed_host_start_ns': snapshot.get('observed_host_start_ns'),
                  'observed_host_end_ns': snapshot.get('observed_host_end_ns')}
        if not snapshot.get('success'):
            self.interrupted = True
            return dict(result, diagnostic=snapshot.get('diagnostic', 'receive_snapshot_unavailable'))
        context = session_key, snapshot.get('frame_window'), snapshot.get('receive_array')
        packets = snapshot.get('packets') or []
        current = {p['frame_number_raw']: p['payload_sha256'] for p in packets}
        if len(current) != len(packets):
            self.interrupted = True
            return dict(result, diagnostic='duplicate_received_frame_numbers')
        if self.context != context:
            self.context, self.last = context, current
            self.interrupted = False
            return dict(result, status='baseline', historical_packets_not_emitted=len(packets))
        revised = [number for number, digest in current.items() if number in self.last and self.last[number] != digest]
        reset = bool(current and self.last and max(current) < max(self.last))
        if revised or reset:
            self.last = current
            self.interrupted = True
            return dict(result, diagnostic='received_frame_revision_or_rewind', rebased_without_emitting_history=True)
        high = max(self.last) if self.last else None
        # First occupancy after an empty probe is also a baseline: old retained
        # server frames must not become newly generated player operations.
        if high is None:
            self.last = current
            return dict(result, status='baseline', historical_packets_not_emitted=len(packets))
        for packet in sorted(packets, key=lambda p: p['frame_number_raw']):
            if packet['frame_number_raw'] > high:
                result['events'].append(copy.deepcopy(packet))
        overlap = bool(set(current) & set(self.last))
        if current:
            self.last = current
        result.update(status='observed_raw_packets', previous_read_interrupted=self.interrupted,
                      retained_window_overlap=overlap, raw_packet_gap_possible=not overlap or self.interrupted)
        self.interrupted = False
        return result
