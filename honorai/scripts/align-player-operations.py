"""Export request/state alignment without a live connection or training writes."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hok_ai.operation_alignment import OperationAligner


def rows(path):
    with (gzip.open(path, 'rt', encoding='utf-8') if path.suffix == '.gz' else path.open(encoding='utf-8')) as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
                except (ValueError, TypeError) as error:
                    raise ValueError(f'{path.name}:{number}: invalid JSON') from error


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recording', type=Path, required=True)
    p.add_argument('--states', type=Path, help='Default: recording/states.jsonl; absent means unknown')
    p.add_argument('--output', type=Path, required=True, help='New directory; sources are never overwritten')
    p.add_argument('--max-state-gap-ms', type=float, default=2000)
    p.add_argument('--max-request-interval-ms', type=float, default=5000)
    args = p.parse_args()
    source = args.recording.resolve()
    report = json.loads((source / 'verification.json').read_text(encoding='utf-8'))
    checked = {}
    for name, expected in report['files_sha256'].items():
        path = (source / name).resolve()
        if not path.is_relative_to(source) or digest(path) != expected:
            raise ValueError('Recording integrity check failed: ' + name)
        checked[name] = expected
    if 'operations.jsonl' not in checked:
        raise ValueError('Operations must be covered by recording integrity manifest')
    states = args.states or source / 'states.jsonl'
    if args.states is None and not states.exists() and (source / 'states.jsonl.gz').exists():
        states = source / 'states.jsonl.gz'
    if args.states and not states.is_file():
        raise ValueError('Explicit state file is missing')
    if states.is_file():
        if states.resolve().parent == source and states.name not in checked:
            raise ValueError('Paired state sidecar missing from recording integrity manifest')
        checked['state_source_sha256'] = digest(states)
    aligner = OperationAligner(rows(states) if states.is_file() else (),
                               max_gap_ms=args.max_state_gap_ms, max_interval_ms=args.max_request_interval_ms)
    args.output.mkdir(parents=True, exist_ok=False)
    target = args.output / 'alignment.jsonl'
    with target.open('x', encoding='utf-8') as stream:
        for batch in rows(source / 'operations.jsonl'):
            for row in aligner.update(batch):
                stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
    result = aligner.summary()
    result.update(source=str(source), state_source=str(states.resolve()) if states.is_file() else None,
                  input_sha256=checked, output_sha256=digest(target),
                  historical_identity_or_state_evidence_invented=False)
    (args.output / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
