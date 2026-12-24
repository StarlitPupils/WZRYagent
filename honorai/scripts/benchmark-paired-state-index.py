"""Saved-data equivalence and serialization benchmark, not live latency."""
import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hok_ai.operation_alignment import StateEnvelopeBuilder
from hok_ai.paired_operation_capture import PairedStates
from hok_ai.paired_state_index import project_alignment_frame
from hok_ai.shared_command_alignment import SharedCommandStateIndex


def rows(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def recorder(context, compact):
    result = object.__new__(PairedStates)
    result.compact_index = compact
    result.builder = StateEnvelopeBuilder(context, mode='spectator')
    result.wires = [io.BytesIO() for _ in range(4)]
    result.sink = io.BytesIO()
    result.states = gzip.open(result.sink, 'wt', encoding='utf-8', compresslevel=3)
    result.index = 0
    result.write_metrics = {'records': 0, 'wire_write_ns': 0, 'envelope_and_json_ns': 0, 'json_bytes': 0}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True, help='Completed shared command session')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    state_path = args.source / 'session-states.jsonl.gz'
    full = SharedCommandStateIndex(rows(state_path))
    compact = SharedCommandStateIndex(dict(row, frame=project_alignment_frame(row['frame'])) for row in rows(state_path))
    counts = Counter()
    for command in rows(args.source / 'observed-commands.jsonl.gz'):
        a, b = full.align(command), compact.align(command)
        if a != b:
            raise ValueError('Projected index changed alignment result')
        counts[a['status']] += 1
    samples, wire_checks = [], 0
    for number, row in enumerate(rows(state_path)):
        if number >= 12:
            break
        refs = row['source_ref']
        source_root = Path(refs['archive']).parent
        ranges = refs['original_source_ref']['wire_ranges']
        raws = []
        for ext in ('hks', 'hke', 'hkv', 'hkm'):
            at, size = ranges[ext]
            with (source_root / f'states.{ext}').open('rb') as stream:
                stream.seek(at); raw = stream.read(size)
            if len(raw) != size:
                raise ValueError('Truncated saved wire')
            raws.append(raw)
        values, buffers = [], []
        for reduced in (False, True):
            current = recorder(row['context'], reduced)
            started = time.perf_counter_ns()
            current.record(row['frame'], row['host_start_ns'], row['host_end_ns'], raws=raws,
                           error=row.get('error') if not row['state_available'] else None)
            elapsed = (time.perf_counter_ns() - started) / 1e6
            current.states.close()
            buffers.append([wire.getvalue() for wire in current.wires])
            values.append({'elapsed_ms': elapsed, 'json_bytes': current.write_metrics['json_bytes'],
                           'gzip_bytes': len(current.sink.getvalue())})
        if buffers[0] != raws or buffers[1] != raws:
            raise ValueError('Projection lost or changed wire bytes')
        wire_checks += 4
        samples.append({'full': values[0], 'compact': values[1]})
    result = {'verified': True, 'scope': 'saved_data_alignment_equivalence_and_in_memory_serialization_not_live_latency',
              'alignment_records_checked': sum(counts.values()), 'alignment_counts_unchanged': dict(counts),
              'sample_frames': len(samples), 'wire_byte_equality_checks': wire_checks,
              'full_record_median_ms': statistics.median(s['full']['elapsed_ms'] for s in samples),
              'compact_record_median_ms': statistics.median(s['compact']['elapsed_ms'] for s in samples),
              'full_json_bytes': sum(s['full']['json_bytes'] for s in samples),
              'compact_json_bytes': sum(s['compact']['json_bytes'] for s in samples),
              'samples': samples, 'input_states_sha256': hashlib.sha256(state_path.read_bytes()).hexdigest(),
              'training_enabled': False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'samples'}))


if __name__ == '__main__':
    main()
