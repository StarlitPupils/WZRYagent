"""Rebuild alignment from four original channels plus HPB, including gap frames."""
import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hok_ai.game_stream import decode_frame as decode_hks
from hok_ai.core_stream import decode_frame as decode_core
from hok_ai.player_binding_stream import decode_frame as decode_bindings
from hok_ai.shared_command_alignment import SharedCommandStateIndex
from hok_ai.snapshot_phase import snapshot_phase_evidence
from hok_ai.hero_position_evidence import hero_position_evidence, POSITION_KEYS


def lines(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.source / 'summary.json').read_text(encoding='utf-8'))
    if summary.get('status') != 'completed_bounded_session':
        raise ValueError('Completed session required')
    sources, counts = {}, Counter()
    with ExitStack() as stack:
        opened = {}
        verified_roots = set()
        def read_wire(root, extension, offset, size):
            path = root / ('states.' + extension)
            if path not in opened:
                opened[path] = stack.enter_context(path.open('rb'))
            if type(offset) is not int or offset < 0 or type(size) is not int or not 0 < size <= 16 * 1024 * 1024:
                raise ValueError('Invalid bounded wire range')
            stream = opened[path]; stream.seek(offset); raw = stream.read(size)
            if len(raw) != size:
                raise ValueError('Truncated original wire')
            return raw
        def states():
            for state in lines(args.source / 'session-states.jsonl.gz'):
                origin = state['source_ref']; root = Path(origin['archive']).parent
                if root not in verified_roots:
                    manifest = json.loads((root / 'verification.json').read_text(encoding='utf-8'))
                    for name, expected in manifest['files_sha256'].items():
                        path = (root / name).resolve()
                        if not path.is_relative_to(root.resolve()) or digest(path) != expected:
                            raise ValueError('Raw channel manifest differs')
                        sources[str(path)] = expected
                    verified_roots.add(root)
                ranges = origin['original_source_ref']['wire_ranges']
                frame = decode_hks(read_wire(root, 'hks', *ranges['hks']))
                for ext, name in (('hke', 'native_core_observation'), ('hkv', 'native_vision_observation'), ('hkm', 'native_mechanics_observation')):
                    frame[name] = decode_core(read_wire(root, ext, *ranges[ext]))
                pair = {name: decode_bindings(read_wire(root, 'hpb', *ranges['pb_' + name])) for name in ('before', 'after')}
                if pair != state['frame'].get('player_binding_observation'):
                    raise ValueError('Saved binding observations differ from their original bytes')
                if any(packet['session_id'] != frame['session_id'] for packet in pair.values()):
                    raise ValueError('Collector session mismatch')
                frame['player_binding_observation'] = pair
                saved = state['frame']
                for name in ('collector_start_guest_ns', 'collector_end_guest_ns', 'clock_domain'):
                    if name in saved and saved[name] != frame.get(name):
                        raise ValueError('Saved guest read interval/domain differs from original wire')
                if 'snapshot_phase_observation' in saved:
                    evidence = snapshot_phase_evidence(frame)
                    if evidence != saved['snapshot_phase_observation']:
                        raise ValueError('Saved snapshot phase differs from original wires')
                    frame['snapshot_phase_observation'] = evidence
                if len(saved.get('entities', [])) != len(frame['entities']):
                    raise ValueError('Saved entity count differs from original wire')
                for stored_entity, raw_entity in zip(saved.get('entities', []), frame['entities']):
                    if any(key in stored_entity and stored_entity[key] != raw_entity.get(key) for key in POSITION_KEYS):
                        raise ValueError('Saved hero read metadata differs from original wire')
                if 'hero_position_read_observation' in saved:
                    evidence = hero_position_evidence(frame)
                    if evidence != saved['hero_position_read_observation']:
                        raise ValueError('Saved hero position read annotation differs')
                    frame['hero_position_read_observation'] = evidence
                counts['states_rebuilt'] += 1; counts['binding_packets_rebuilt'] += 2
                counts['unavailable_states_retained'] += not state['state_available']
                yield dict(state, frame=frame)
        index = SharedCommandStateIndex(states())
    heroes = set()
    for command, saved in zip_longest(lines(args.source / 'observed-commands.jsonl.gz'), lines(args.source / 'alignment/alignments.jsonl.gz')):
        if command is None or saved is None:
            raise ValueError('Command and alignment row counts differ')
        actual = index.align(command)
        actual.update(source_snapshot_sha256=command.get('source_snapshot_sha256'), source_command_index=command.get('source_command_index'))
        if actual != saved:
            raise ValueError('Alignment differs after original-wire reconstruction')
        counts['alignments_recomputed'] += 1
        if actual['controlled_actor_observed_in_command_frame'] and actual['per_command_state_frame_aligned']:
            counts['same_frame_controlled_actor_and_state'] += 1
            heroes.add(tuple(actual['actor_identity']))
    result = {'verified': True, 'counts': dict(counts), 'same_frame_controlled_actor_heroes': len(heroes),
              'actors': [list(identity) for identity in sorted(heroes)], 'sources_sha256': sources,
              'execution_or_hit_verified': False, 'controlled_actor_at_actual_execution_verified': False,
              'independent_world_position_truth_verified': False, 'training_enabled': False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k not in ('sources_sha256', 'actors')}))


if __name__ == '__main__':
    main()
