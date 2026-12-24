"""Check paired identity/position/time against all four saved wire channels."""
import argparse
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hok_ai.game_stream import decode_frame as decode_hks
from hok_ai.core_stream import decode_frame as decode_core
from hok_ai.operation_alignment import actor_key, process_key, coherent_clock
from hok_ai.player_binding_stream import decode_frame as decode_bindings
from hok_ai.snapshot_phase import snapshot_phase_evidence
from hok_ai.hero_position_evidence import hero_position_evidence, POSITION_KEYS


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    root = args.source.resolve()
    report = json.loads((root / 'verification.json').read_text(encoding='utf-8'))
    for name, expected in report['files_sha256'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or digest(path) != expected:
            raise ValueError('Recording integrity mismatch: ' + name)
    path = root / 'states.jsonl.gz' if (root / 'states.jsonl.gz').exists() else root / 'states.jsonl'
    counts = {'states': 0, 'wire_checked_states': 0, 'unavailable_states': 0, 'compact_index_states': 0,
              'binding_packets_checked': 0, 'same_logic_frame_binding_packets': 0}
    with ExitStack() as stack:
        states = stack.enter_context(gzip.open(path, 'rt', encoding='utf-8') if path.suffix == '.gz' else path.open(encoding='utf-8'))
        wires = {ext: stack.enter_context((root / f'states.{ext}').open('rb')) for ext in ('hks', 'hke', 'hkv', 'hkm')}
        binding_wire = stack.enter_context((root / 'states.hpb').open('rb')) if (root / 'states.hpb').exists() else None
        for line in states:
            row = json.loads(line)
            counts['states'] += 1
            if not row['state_available']:
                counts['unavailable_states'] += 1
                continue
            if process_key(row.get('context')) is None:
                raise ValueError('Paired process identity missing')
            refs = row['source_ref']['wire_ranges']
            decoded = {}
            for ext, stream in wires.items():
                start, size = refs[ext]
                if type(start) is not int or type(size) is not int or start < 0 or not 0 < size <= 16 * 1024 * 1024:
                    raise ValueError('Invalid bounded wire reference')
                stream.seek(start)
                raw = stream.read(size)
                if len(raw) != size:
                    raise ValueError('Truncated wire reference')
                decoded[ext] = decode_hks(raw) if ext == 'hks' else decode_core(raw)
            saved = row['frame']; hks = decoded['hks']
            pair = saved.get('player_binding_observation')
            if pair is not None:
                if binding_wire is None or set(pair) != {'before', 'after'}:
                    raise ValueError('Player binding raw evidence missing')
                for name in ('before', 'after'):
                    start, size = refs['pb_' + name]
                    if type(start) is not int or start < 0 or type(size) is not int or not 112 <= size <= 2032:
                        raise ValueError('Invalid binding wire reference')
                    binding_wire.seek(start); raw = binding_wire.read(size); packet = decode_bindings(raw)
                    if packet != pair[name] or packet['session_id'] != hks['session_id']:
                        raise ValueError('Saved player binding differs from raw wire or collector session')
                    counts['binding_packets_checked'] += 1
                    counts['same_logic_frame_binding_packets'] += packet['same_logic_frame_observed']
            if row.get('storage'):
                if (row['storage'].get('frame') != 'paired-alignment-index-v1' or
                        row['storage'].get('full_observation') != 'four_raw_wire_channels' or
                        row['storage'].get('requires_wire_decode_for_model_features') is not True or
                        saved.get('derived_frame_schema') != 'paired-alignment-index-v1'):
                    raise ValueError('Unknown or inconsistent paired frame storage schema')
                counts['compact_index_states'] += 1
            if not coherent_clock(saved):
                raise ValueError('State marked available without coherent four-channel clocks')
            for key in ('session_id', 'sequence', 'self_id', 'self_camp', 'match_clock'):
                if saved.get(key) != hks.get(key):
                    raise ValueError('HKS paired identity/time differs: ' + key)
            for key in ('collector_start_guest_ns', 'collector_end_guest_ns', 'clock_domain'):
                if key in saved and saved[key] != hks.get(key):
                    raise ValueError('HKS guest read interval/domain differs: ' + key)
            if 'snapshot_phase_observation' in saved or 'hero_position_read_observation' in saved:
                reconstructed = dict(hks, player_binding_observation=pair)
                for ext, name in [('hke', 'native_core_observation'), ('hkv', 'native_vision_observation'), ('hkm', 'native_mechanics_observation')]:
                    reconstructed[name] = decoded[ext]
                if 'snapshot_phase_observation' in saved and snapshot_phase_evidence(reconstructed) != saved['snapshot_phase_observation']:
                    raise ValueError('Snapshot phase annotation differs from original wires')
            def actors(frame):
                return [(a.get('id'), actor_key(a), a.get('position_raw')) for a in frame.get('entities', [])]
            if actors(saved) != actors(hks):
                raise ValueError('HKS paired actor identities/positions differ')
            for stored_entity, raw_entity in zip(saved.get('entities', []), hks.get('entities', [])):
                if any(key in stored_entity and stored_entity[key] != raw_entity.get(key) for key in POSITION_KEYS):
                    raise ValueError('HKS hero read metadata differs from original wire')
            if 'hero_position_read_observation' in saved:
                if hero_position_evidence(reconstructed) != saved['hero_position_read_observation']:
                    raise ValueError('Hero position read annotation differs from original wires')
            if row['game_tick_ms'] != hks['match_clock']['logic_tick_ms']:
                raise ValueError('Envelope tick differs from raw HKS')
            if row.get('owner_identity'):
                own = [a for a in hks['entities'] if a.get('id') == hks['self_id'] and a.get('relation_to_self') == 'self']
                if len(own) != 1 or actor_key(own[0]) != row['owner_identity']:
                    raise ValueError('Owner identity differs from raw HKS')
            for ext, name in [('hke', 'native_core_observation'), ('hkv', 'native_vision_observation'), ('hkm', 'native_mechanics_observation')]:
                native = decoded[ext]; stored = saved[name]
                for key in ('protocol', 'session_id', 'sequence', 'core_logic_tick_ms'):
                    if native.get(key) != stored.get(key) or native['session_id'] != hks['session_id']:
                        raise ValueError('Native paired state/time differs: ' + ext)
            counts['wire_checked_states'] += 1
    result = {'verified': True, **counts, 'independent_world_position_truth_verified': False,
              'request_execution_or_hit_verified': False,
              'all_available_states_four_wire_channels_checked': True}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
