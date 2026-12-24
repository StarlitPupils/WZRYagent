"""Bounded overlap journal for shared scheduled commands; gaps remain unknown.

    This tracks observed queue entries, never physical input or execution. Frame
    command IDs are often zero, so they are deliberately NOT used as dedup IDs.
"""
import hashlib
import struct
from .shared_frame_commands import LAYOUTS, stable_player_bindings


def player_key_session(snapshot):
    """Captain transforms do not reset the whole match's command cursor."""
    import json
    identity = {k: snapshot[k] for k in ('serial', 'pid', 'start_stat', 'clock_address')}
    identity['players'] = sorted((row['compressed_key'], row['player_id']) for row in snapshot['player_bindings_before'])
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def command_token(row):
    if row.get('status') != 'raw_observed' or row.get('declared_bytes_stable') is not True:
        raise ValueError('Unverified command read')
    raw = bytes.fromhex(row['raw_hex'])
    length = LAYOUTS.get(row['class_name'], ({}, 0x80))[1]
    address = int(row['address'], 0)
    if len(raw) < length or not 0x10000 <= address < 1 << 48:
        raise ValueError('Incomplete command identity')
    # Includes pool generation, frame and command fields, excludes neighbouring
    # pooled objects outside the class declaration. Queue indices may relocate.
    return hashlib.sha256(struct.pack('<Q', address) + raw[:length]).hexdigest()


class SharedCommandJournal:
    def __init__(self, *, max_records=65536, anchor_length=3):
        if not 3 <= max_records <= 65536 or not 1 <= anchor_length <= 16:
            raise ValueError('Invalid shared command journal bounds')
        self.max_records = max_records
        self.anchor_length = anchor_length
        self.previous = None
        self.session = None
        self.last_frame = None
        self.interrupted = False

    def update(self, snapshot, decoded, *, session_key, allow_partial_bindings=False, masked_player_ids=()):
        out = {'schema': 'shared-command-journal-batch-v1', 'status': 'unknown',
               'events': [], 'reason': None, 'coverage_complete': False,
               'absence_is_noop': False, 'training_enabled': False, 'execution_verified': False,
               'retained_window_overlap_verified': False,
               'previous_read_interrupted': self.interrupted,
               'observation_count': len(decoded),
               'observed_host_interval_ns': [snapshot.get('observed_host_start_ns'), snapshot.get('observed_host_end_ns')]}
        def unknown(reason, *, rebase=False):
            out['reason'] = reason
            out['rebased_without_emitting_history'] = rebase
            self.interrupted = True
            return out
        rows = snapshot.get('commands') or []
        stable = None
        if allow_partial_bindings:
            try:
                stable, unavailable = stable_player_bindings(snapshot.get('player_bindings_before') or [], snapshot.get('player_bindings_after') or [])
            except (ValueError, KeyError, TypeError):
                return unknown('player_binding_map_ambiguous_or_incomplete')
            stable = [row for row in stable if row['player_id'] not in masked_player_ids]
            unavailable = sorted(set(unavailable) | set(masked_player_ids))
            out['unavailable_owner_player_ids'] = unavailable
            out['unavailable_owner_observations'] = sum(row.get('actor_identity') is None for row in decoded)
        if (snapshot.get('status') != 'captured_raw_nonatomic' or
                snapshot.get('process_generation_verified_after') is not True or
                (not stable if allow_partial_bindings else snapshot.get('player_binding_identity_stable') is not True) or
                len(rows) != len(decoded) or len(rows) > self.max_records):
            return unknown('snapshot_incomplete_or_unverified')
        if not rows:
            return unknown('empty_queue_is_not_no_operation')
        try:
            tokens = [command_token(row) for row in rows]
            frames = [struct.unpack_from('<I', bytes.fromhex(row['raw_hex']), 0x20)[0] for row in rows]
            if len(set(tokens)) != len(tokens) or frames != sorted(frames):
                return unknown('duplicate_identity_or_nonmonotonic_queue')
            for row, frame in zip(decoded, frames):
                if row.get('read_stability_verified') is not True or row.get('frame_number_raw') != frame:
                    return unknown('decoded_command_does_not_match_stable_source')
                if stable is not None and row.get('actor_identity') is not None and row['actor_identity'] not in [b['actor_identity'] for b in stable]:
                    return unknown('decoded_owner_not_in_stable_player_bindings')
        except (ValueError, KeyError, TypeError, struct.error):
            return unknown('command_source_identity_unavailable')
        now = snapshot.get('game_frame_before')
        if type(now) is not int or now < 0 or not session_key:
            return unknown('clock_or_session_unverified')
        reset = self.previous is not None and self.session == session_key and now < self.last_frame
        if self.previous is None or self.session != session_key or reset:
            self.previous, self.session, self.last_frame = tokens, session_key, now
            self.interrupted = reset
            out.update(status='baseline' if not reset else 'unknown',
                       reason='clock_rewind_or_match_reset' if reset else 'historical_window_baseline',
                       rebased_without_emitting_history=True, baseline_observations=len(rows))
            return out
        boundary = self.previous[-1]
        if boundary not in tokens:
            self.previous, self.last_frame = tokens, now
            return unknown('retained_boundary_missing_gap_or_revision', rebase=True)
        at = tokens.index(boundary)
        length = min(self.anchor_length, len(self.previous))
        if at + 1 < length or tokens[at + 1 - length:at + 1] != self.previous[-length:]:
            self.previous, self.last_frame = tokens, now
            return unknown('ordered_overlap_anchor_mismatch', rebase=True)
        out.update(status='observed_incremental_scheduled_commands',
                   retained_window_overlap_verified=True, retained_anchor_count=length,
                   events=[dict(row, source_command_index=i, queue_entry_token=tokens[i])
                           for i, row in enumerate(decoded) if i > at])
        self.previous, self.last_frame = tokens, now
        self.interrupted = False
        return out
