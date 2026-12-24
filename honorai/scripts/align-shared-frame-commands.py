"""Offline scheduled-command/logic-frame join; all training masks stay disabled."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hok_ai.shared_command_alignment import SharedCommandStateIndex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commands', type=Path, required=True)
    parser.add_argument('--states', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-frame-gap', type=int, default=3)
    parser.add_argument('--max-tick-gap-ms', type=int, default=250)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('New output directory required')
    def lines(path):
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            for line in stream:
                yield json.loads(line)
    if not args.commands.is_file() or not args.states.is_file():
        raise ValueError('Existing command and state archives required')
    index = SharedCommandStateIndex(lines(args.states), max_frame_gap=args.max_frame_gap,
                                    max_tick_gap_ms=args.max_tick_gap_ms)
    args.output.mkdir(parents=True)
    counts, reasons, heroes = Counter(), Counter(), {}
    observed_controls = joint_controls = 0
    with gzip.open(args.output / 'alignments.jsonl.gz', 'xt', encoding='utf-8', compresslevel=3) as stream:
        for command in lines(args.commands):
            result = index.align(command)
            observed_controls += result['controlled_actor_observed_in_command_frame']
            joint_controls += result['controlled_actor_observed_in_command_frame'] and result['per_command_state_frame_aligned']
            result.update(source_snapshot_sha256=command.get('source_snapshot_sha256'),
                          source_command_index=command.get('source_command_index'))
            stream.write(json.dumps(result, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
            counts['records'] += 1
            counts[result['status']] += 1
            reasons[result['reason'] or 'aligned'] += 1
            if result['actor_identity']:
                key = tuple(result['actor_identity'])
                heroes.setdefault(key, Counter())[result['status']] += 1
    summary = {'schema': 'shared-command-alignment-audit-v1', 'counts': dict(counts), 'reasons': dict(reasons),
               'controlled_actor_observed_same_frame_records': observed_controls,
               'state_aligned_with_controlled_actor_observed_same_frame_records': joint_controls,
               'controlled_actor_at_command_frame_verified': False,
               'heroes': [{'actor_identity': list(k), 'counts': dict(v)} for k, v in sorted(heroes.items())],
               'training_enabled': False, 'execution_verified': False, 'absence_is_noop': False,
               'max_frame_gap': args.max_frame_gap, 'max_tick_gap_ms': args.max_tick_gap_ms,
               'inputs_sha256': {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.commands, args.states)},
               'output_sha256': hashlib.sha256((args.output / 'alignments.jsonl.gz').read_bytes()).hexdigest()}
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
