"""Small derived alignment index; complete observations stay in four wire files.

This is NOT a model state or a replacement for decoding those wire channels.
Projection must preserve every entity identity/position and clock used by joins.
"""
import copy
from .operation_alignment import IDENTITY_KEYS, NATIVE_CHANNELS

INDEX_SCHEMA = 'paired-alignment-index-v1'
FRAME_KEYS = ('session_id', 'sequence', 'self_id', 'self_camp', 'match_clock',
              'spectator_observation', 'source_capture', 'transport_mode', 'combined_observation_atomic')
FRAME_KEYS += ('player_binding_observation', 'collector_start_guest_ns', 'collector_end_guest_ns',
               'snapshot_phase_observation', 'hero_position_read_observation', 'clock_domain')
FRAME_KEYS += ('camera_matrix_raw',)
ENTITY_KEYS = ('id', 'kind', 'relation_to_self', 'config_id', 'position_raw', *IDENTITY_KEYS)
from .hero_position_evidence import POSITION_KEYS
NATIVE_KEYS = ('protocol', 'session_id', 'sequence', 'core_logic_tick_ms')


def project_alignment_frame(frame):
    if not frame:
        return {}
    out = {key: copy.deepcopy(frame[key]) for key in FRAME_KEYS if key in frame}
    out['entities'] = [{key: copy.deepcopy(entity[key]) for key in
                       (ENTITY_KEYS + POSITION_KEYS if entity.get('kind') == 'heroes' else ENTITY_KEYS) if key in entity}
                       for entity in frame.get('entities') or []]
    for name in NATIVE_CHANNELS:
        native = frame.get(name)
        out[name] = {key: copy.deepcopy(native[key]) for key in NATIVE_KEYS if key in native} if isinstance(native, dict) else native
    out['derived_frame_schema'] = INDEX_SCHEMA
    return out
