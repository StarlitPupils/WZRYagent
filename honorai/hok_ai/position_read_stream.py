"""Opt-in HPR1/HPR2 read intervals; HPR2 adds an independent native clock."""
import struct
import zlib
from collections import Counter

HEADER, ROW, MAX_ROWS = 64, 256, 256
PHASE_ROW = 320


def frame_size(header):
    if len(header) != HEADER or header[:6] not in (b'HPR1\x01\x01', b'HPR2\x02\x01'):
        raise ValueError('Unsupported position-read header')
    size = struct.unpack_from('<I', header, 8)[0]
    count, width = struct.unpack_from('<HH', header, 48)
    expected_width = ROW if header[4] == 1 else PHASE_ROW
    if (struct.unpack_from('<H', header, 6)[0] != HEADER or count > MAX_ROWS or width != expected_width or
            size != HEADER + count * width or any(header[52:])):
        raise ValueError('Invalid position-read bounds')
    return size


def _clock(raw, offset):
    source, tick, frame, valid, status, flags, when, reserved = struct.unpack_from('<QQIIIIQQ', raw, offset)
    if reserved or valid not in (0, 1) or status not in (0, 1, 5) or flags & ~15:
        raise ValueError('Invalid position-read clock')
    if valid and (status or not source or flags & 14 != 6 or tick > 604800000):
        raise ValueError('Positive clock lacks active source')
    return dict(source=source, tick_ms=tick, frame=frame, valid=valid, status=status,
                flags=flags, observed_guest_ns=when)


def _core_clock(raw, offset, *, sampled):
    source, tick, status, when, reserved = struct.unpack_from('<QIIQQ', raw, offset)
    if not sampled:
        if any(raw[offset:offset+32]): raise ValueError('Native clock data without a position attempt')
        return dict(source=0, tick_ms=None, status=1, observed_guest_ns=0, sampled=False)
    if reserved or status not in (0, 1, 2, 4) or not when or status == 0 and (not source or tick > 604800000):
        raise ValueError('Invalid independent native clock')
    return dict(source=source, tick_ms=tick, status=status, observed_guest_ns=when, sampled=True)


def decode_frame(raw):
    if len(raw) < HEADER or len(raw) != frame_size(raw[:HEADER]):
        raise ValueError('Incomplete position-read frame')
    crc = zlib.crc32(raw[:12]); crc = zlib.crc32(bytes(4), crc)
    crc = zlib.crc32(raw[16:], crc) & 0xffffffff
    if crc != struct.unpack_from('<I', raw, 12)[0]:
        raise ValueError('Position-read checksum differs')
    session, sequence, start, end = struct.unpack_from('<4Q', raw, 16)
    if not session or not sequence or not start or end < start:
        raise ValueError('Invalid position-read scope')
    rows, slots = [], set()
    version, width = raw[4], struct.unpack_from('<H', raw, 50)[0]
    for i in range(struct.unpack_from('<H', raw, 48)[0]):
        offset = HEADER + i * width
        identity = list(struct.unpack_from('<4I', raw, offset))
        slot, validity, issues, managed = struct.unpack_from('<4I', raw, offset + 16)
        generation, actor, read_start, read_end = struct.unpack_from('<4Q', raw, offset + 32)
        status, attempts, pool1, pool2 = struct.unpack_from('<IIQQ', raw, offset + 160)
        xyz = list(struct.unpack_from('<3i', raw, offset + 200))
        success = struct.unpack_from('<I', raw, offset + 212)[0]
        identity1 = list(struct.unpack_from('<4I', raw, offset + 216))
        identity2 = list(struct.unpack_from('<4I', raw, offset + 232))
        if (slot >= MAX_ROWS or slot in slots or status not in (0, 1, 2) or attempts > 3 or
                success not in (0, 1) or version == 1 and (any(raw[offset+184:offset+200]) or any(raw[offset+248:offset+256])) or
                version == 2 and any(raw[offset+254:offset+256])):
            raise ValueError('Invalid position-read row')
        slots.add(slot)
        before, after = _clock(raw, offset + 64), _clock(raw, offset + 112)
        if attempts:
            if not start <= before['observed_guest_ns'] <= read_start <= read_end <= after['observed_guest_ns'] <= end:
                raise ValueError('Position read interval outside native clock bracket')
        elif read_start or read_end or success or status != 1:
            raise ValueError('Missing read must stay unavailable')
        if status == 0 and (not attempts or not pool1 or pool1 != pool2 or identity1 != identity2 or
                            any(not value for value in identity1[:3]) or identity1[3] not in (1, 2)):
            raise ValueError('Positive identity observation lacks stable evidence')
        rows.append(dict(actor_identity=identity, slot=slot, validity=validity, issues=issues,
                         managed_validity=managed, local_slot_generation=generation, actor_token=actor,
                         position_read_guest_interval_ns=[read_start, read_end], before_clock=before, after_clock=after,
                         identity_status=status, attempts=attempts, pool_generation_before=pool1,
                         pool_generation_after=pool2, position_raw=xyz, position_read_succeeded=bool(success),
                         identity_before=identity1, identity_after=identity2))
        if version == 2:
            core1 = _core_clock(raw, offset+256, sampled=bool(attempts))
            core2 = _core_clock(raw, offset+288, sampled=bool(attempts))
            target, obj = struct.unpack_from('<QQ', raw, offset+184)
            mode, index = struct.unpack_from('<IH', raw, offset+248)
            if success and (not target or not obj or index > 256) or not success and (target or obj or mode or index):
                raise ValueError('Position source evidence contradicts read result')
            if attempts and not (before['observed_guest_ns'] <= core1['observed_guest_ns'] <= read_start <= read_end <=
                                 core2['observed_guest_ns'] <= after['observed_guest_ns']):
                raise ValueError('Independent clocks do not bracket actual position read')
            rows[-1].update(native_core_clock_before=core1, native_core_clock_after=core2,
                position_source_token=target, position_object_token=obj, position_selector_mode=mode, position_selector_index=index)
    return dict(protocol='HPR'+str(version), session_id=session, sequence=sequence,
                observed_guest_interval_ns=[start, end], heroes=rows,
                exact_position_sample_time_verified=False, world_position_verified=False,
                execution_verified=False, training_enabled=False)


def pull_on_client(client, *, position_phase=False):
    from . import game_stream
    client.socket.sendall(b'PRD2' if position_phase else b'PRD1')
    header = client.exact(game_stream.HEADER_SIZE)
    hks = header + client.exact(game_stream.frame_size(header) - len(header))
    from .buff_catalog import ReadOnlyConfigurationCache
    frame = game_stream.decode_frame(hks, configuration_cache=ReadOnlyConfigurationCache())
    header = client.exact(HEADER)
    wire = header + client.exact(frame_size(header) - HEADER)
    probe = decode_frame(wire)
    if probe['protocol'] != ('HPR2' if position_phase else 'HPR1'):
        raise ValueError('Unexpected position-read response version')
    verify_paired_wire(hks, wire)
    if ((probe['session_id'], probe['sequence']) != (frame['session_id'], frame['sequence']) or
            probe['observed_guest_interval_ns'] != [frame['collector_start_guest_ns'], frame['collector_end_guest_ns']]):
        raise ValueError('Position read sidecar belongs to another snapshot')
    if client.session == frame['session_id'] and frame['sequence'] <= client.sequence:
        raise ValueError('Non-monotonic position-read sequence')
    client.session, client.sequence = frame['session_id'], frame['sequence']
    return frame, probe, hks, wire


def verify_paired_wire(hks, hpr):
    """Compare raw fields even where a decoder masks an invalid row."""
    if hks[:6] != b'HKS5\x05\x01' or len(hks) < 448:
        raise ValueError('Position probe needs an HKS5 source')
    probe = decode_frame(hpr)
    count = struct.unpack_from('<I', hks, 56)[0]
    if (struct.unpack_from('<HH', hks, 60) != (6, 1536) or
            struct.unpack_from('<HH', hks, 80) != (32, 160) or len(hks) < 448+count*1536):
        raise ValueError('Unexpected HKS5 row layout')
    if hks[16:48] != hpr[16:48]: raise ValueError('Position raw scope differs')
    rows = {}
    for i in range(count):
        raw = hks[448+i*1536:448+(i+1)*1536]
        kind, slot = struct.unpack_from('<HH', raw, 8)
        if kind == 1:
            if slot in rows: raise ValueError('Duplicate HKS5 hero slot')
            rows[slot] = raw
    if set(rows) != {r['slot'] for r in probe['heroes']}: raise ValueError('Raw hero population differs')
    width = struct.unpack_from('<H', hpr, 50)[0]
    for index, row in enumerate(probe['heroes']):
        source = rows[row['slot']]; raw = hpr[HEADER+index*width:HEADER+(index+1)*width]
        for a, b, size in ((0,228,4),(4,500,4),(8,232,4),(12,16,4),(20,20,8),(28,224,4),(32,136,8),(40,32,8)):
            if raw[a:a+size] != source[b:b+size]: raise ValueError('Position raw identity or metadata differs')
        if row['position_read_succeeded'] and raw[200:212] != source[40:52]:
            raise ValueError('Position raw coordinates differ')
    return True


def position_read_evidence(frame, probe, before, after):
    """Require exact raw-state equality and identity; crossing clocks stay unknown."""
    if ((probe['session_id'], probe['sequence']) != (frame['session_id'], frame['sequence']) or
            probe['observed_guest_interval_ns'] != [frame['collector_start_guest_ns'], frame['collector_end_guest_ns']]):
        raise ValueError('Position evidence snapshot mismatch')
    heroes = [e for e in frame['entities'] if e['kind'] == 'heroes']
    slots = {e['slot']: e for e in heroes}
    if len(slots) != len(heroes) or set(slots) != {row['slot'] for row in probe['heroes']}:
        raise ValueError('Position evidence hero population mismatch')
    identity_counts = Counter(e['game_object_id'] for e in heroes if e.get('game_object_id'))
    result = []
    for row in probe['heroes']:
        entity = slots[row['slot']]
        identity = [entity.get('game_object_id') or 0, entity.get('managed_core_sequence') or 0,
                    entity.get('presentation_config_id') or 0, entity.get('camp') or 0]
        # HKS decoder masks identities when managed_finish rejects them. The raw
        # sidecar still retains those fields; no identity assertion is then made.
        managed_ok = row['managed_validity'] & 1
        if (managed_ok and row['actor_identity'] != identity or row['validity'] != entity['validity'] or
                row['issues'] != entity['issues'] or row['local_slot_generation'] != entity['local_slot_generation'] or
                row['actor_token'] != entity['related_actor_id'] or
                row['position_read_succeeded'] and entity['position_raw'] is not None and row['position_raw'] != entity['position_raw']):
            raise ValueError('Position sidecar and HKS row differ')
        first, last = row['before_clock'], row['after_clock']
        owners = []
        reason = None
        if not row['attempts'] or not row['position_read_succeeded']:
            reason = 'position_read_unavailable'
        elif (not managed_ok or row['identity_status'] or row['identity_before'] != identity or
              row['identity_after'] != identity or entity.get('config_id') != identity[2]):
            reason = 'hero_identity_unverified'
        elif identity_counts[identity[0]] != 1:
            reason = 'hero_identity_ambiguous'
        elif (not row['validity'] & 4 or entity['position_backend'] != 1 or row['issues'] & (2 | 64 | 8) or
              not row['local_slot_generation'] or any(abs(v) > 200000 for v in row['position_raw'])):
            reason = 'position_backend_or_read_rejected'
        elif (first['valid'] != 1 or last['valid'] != 1 or first['source'] != last['source'] or
              first['flags'] & 1 or last['flags'] & 1):
            reason = 'active_clock_unavailable'
        elif (first['tick_ms'], first['frame']) != (last['tick_ms'], last['frame']):
            reason = 'logic_clock_crossed_during_position_read'
        else:
            owners = []
            for packet in (before, after):
                values = [p for p in packet['players'] if p['same_frame_binding_observed'] and
                          p['actor_identity'] == identity and p['captain_pool_generation'] == row['pool_generation_before']]
                owners.append(values[0]['player_id'] if len(values) == 1 else None)
            binding_scope = (before['session_id'] == frame['session_id'] == after['session_id'] and
                             before['sequence'] < frame['sequence'] < after['sequence'] and
                             before['observed_guest_end_ns'] <= frame['collector_start_guest_ns'] and
                             frame['collector_end_guest_ns'] <= after['observed_guest_start_ns'] and
                             before['clock_source_identity'] == first['source'] == after['clock_source_identity'])
            if not binding_scope or owners[0] is None or owners[0] != owners[1]:
                reason = 'player_captain_binding_unverified'
        result.append(dict(row, narrow_read_diagnostic_eligible=reason is None, unknown_reason=reason,
                           player_id=owners[0] if reason is None else None,
                           fixed_position_per_logic_frame_verified=False, training_enabled=False))
        if probe['protocol'] == 'HPR2':
            core1, core2 = row['native_core_clock_before'], row['native_core_clock_after']
            core_reason = 'base_position_read_unverified' if reason else None
            if core_reason is None and (core1['status'] != 0 or core2['status'] != 0 or core1['source'] != core2['source']):
                core_reason = 'native_core_clock_unavailable_changed_or_rejected'
            if core_reason is None and core1['tick_ms'] != core2['tick_ms']:
                core_reason = 'native_core_clock_crossed_during_position_read'
            result[-1].update(position_phase_diagnostic_eligible=core_reason is None, position_phase_unknown_reason=core_reason)
    return dict(schema='hero-position-narrow-read-evidence-v1', session_id=probe['session_id'],
                sequence=probe['sequence'], heroes=result, execution_verified=False,
                world_position_verified=False, training_enabled=False)


class PositionPhaseHistory:
    """Classify source/clock changes; no attribution to commands or rendering."""
    def __init__(self):
        self.session = None
        self.previous = {}

    def observe(self, evidence):
        if self.session != evidence['session_id']:
            self.previous.clear(); self.session = evidence['session_id']
        current, comparisons = {}, []
        for row in evidence['heroes']:
            if not row.get('position_phase_diagnostic_eligible'): continue
            key = tuple(row['actor_identity']); old = self.previous.get(key)
            if old:
                a, b = old['after_clock'], row['before_clock']
                ca, cb = old['native_core_clock_after'], row['native_core_clock_before']
                gap = row['position_read_guest_interval_ns'][0] - old['position_read_guest_interval_ns'][1]
                scoped = (old['pool_generation_after'] == row['pool_generation_before'] and
                          old['local_slot_generation'] == row['local_slot_generation'] and old['player_id'] == row['player_id'] and
                          a['source'] == b['source'] and ca['source'] == cb['source'] and 0 <= gap <= 250_000_000)
                if scoped and a['frame'] <= b['frame'] and a['tick_ms'] <= b['tick_ms'] and ca['tick_ms'] <= cb['tick_ms']:
                    client_same = (a['frame'], a['tick_ms']) == (b['frame'], b['tick_ms'])
                    core_same = ca['tick_ms'] == cb['tick_ms']
                    source_same = all(old[k] == row[k] for k in ('position_source_token', 'position_object_token',
                                      'position_selector_mode', 'position_selector_index'))
                    changed = old['position_raw'] != row['position_raw']
                    if not source_same:
                        category = 'position_source_changed'
                    elif client_same:
                        category = 'both_clocks_unchanged' if core_same else 'client_unchanged_core_advanced'
                    else:
                        category = 'client_advanced_core_unchanged' if core_same else 'both_clocks_advanced'
                    comparisons.append(dict(actor_identity=list(key), category=category, position_changed=changed,
                        client_clock_unchanged=client_same, native_core_clock_unchanged=core_same, position_source_unchanged=source_same,
                        client_frame_interval=[a['frame'],b['frame']], client_tick_interval_ms=[a['tick_ms'],b['tick_ms']],
                        native_core_tick_interval_ms=[ca['tick_ms'],cb['tick_ms']],
                        position_before_raw=old['position_raw'], position_after_raw=row['position_raw'],
                        previous_read_interval_ns=old['position_read_guest_interval_ns'], current_read_interval_ns=row['position_read_guest_interval_ns'],
                        phase_semantics_verified=False, source_fault_verified=False, execution_verified=False, training_enabled=False))
            current[key] = row
        self.previous = current
        return comparisons


class NarrowReadHistory:
    """One previous observation per current hero; invalid reads break comparison."""
    def __init__(self):
        self.session = None
        self.previous = {}

    def observe(self, evidence):
        if self.session != evidence['session_id']:
            self.previous.clear(); self.session = evidence['session_id']
        current, comparisons = {}, []
        for row in evidence['heroes']:
            if not row['narrow_read_diagnostic_eligible']:
                continue
            key = tuple(row['actor_identity'])
            old = self.previous.get(key)
            if old:
                a, b = old['after_clock'], row['before_clock']
                gap = row['position_read_guest_interval_ns'][0] - old['position_read_guest_interval_ns'][1]
                scope = (old['pool_generation_after'] == row['pool_generation_before'] and
                         old['local_slot_generation'] == row['local_slot_generation'] and
                         old['player_id'] == row['player_id'] and a['source'] == b['source'])
                if scope and 0 <= gap <= 250_000_000 and (a['frame'], a['tick_ms']) == (b['frame'], b['tick_ms']):
                    comparisons.append(dict(actor_identity=list(key), frame=b['frame'], tick_ms=b['tick_ms'],
                        position_changed=old['position_raw'] != row['position_raw'],
                        previous_position_raw=old['position_raw'], current_position_raw=row['position_raw'],
                        previous_read_interval_ns=old['position_read_guest_interval_ns'],
                        current_read_interval_ns=row['position_read_guest_interval_ns'],
                        source_fault_verified=False, fixed_frame_position_verified=False, training_enabled=False))
            current[key] = row
        self.previous = current
        return comparisons
