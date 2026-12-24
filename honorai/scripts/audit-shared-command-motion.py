"""Verify saved wires, then audit request/direction correspondence without devices."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import struct
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hok_ai.shared_command_motion import CommandMotionIndex, fit_direction_hypotheses
from hok_ai.snapshot_phase import snapshot_phase_evidence


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_lines(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New directory; never overwrite evidence')
    parser.add_argument('--snapshot-phase-guard', action='store_true', help='Require same-clock before/after evidence, reconstructing HKS guest intervals from verified wire headers')
    args = parser.parse_args()
    source = args.source.resolve()
    if args.output.exists():
        raise ValueError('Output directory must not exist')
    args.output.mkdir(parents=True)
    manifest = json.loads((source / 'summary.json').read_text(encoding='utf-8'))
    paths = {name: source / name for name in ('observed-commands.jsonl.gz', 'session-states.jsonl.gz')}
    hashes = {name: digest(path) for name, path in paths.items()}
    if any(manifest['output_sha256'].get(name) != value for name, value in hashes.items()):
        raise ValueError('Session command/state file hash differs')
    with (args.output / 'source-verification.log').open('w', encoding='utf-8') as log:
        subprocess.run([sys.executable, str(ROOT / 'scripts/verify-controlled-actor-recording.py'),
                        '--source', str(source), '--output', str(args.output / 'source-verification.json')],
                       stdout=log, stderr=subprocess.STDOUT, check=True, cwd=ROOT)
    verification = json.loads((args.output / 'source-verification.json').read_text(encoding='utf-8'))
    if verification.get('verified') is not True:
        raise ValueError('Original wire verification failed')
    commands = load_lines(paths['observed-commands.jsonl.gz'])
    states = load_lines(paths['session-states.jsonl.gz'])
    phase_report = None
    if args.snapshot_phase_guard:
        phase_rows = []
        for ordinal, state in enumerate(states):
            ref = state['source_ref']; root = Path(ref['archive']).parent
            offset, size = ref['original_source_ref']['wire_ranges']['hks']
            with (root / 'states.hks').open('rb') as stream:
                stream.seek(offset); header = stream.read(96)
            if (len(header) != 96 or header[:4] != b'HKS5' or struct.unpack_from('<I', header, 8)[0] != size or
                    list(struct.unpack_from('<2Q', header, 16)) != [state['frame']['session_id'], state['frame']['sequence']]):
                raise ValueError('Original HKS header and normalized state scope differ')
            start, end = struct.unpack_from('<2Q', header, 32)
            state['frame'].update(collector_start_guest_ns=start, collector_end_guest_ns=end,
                                  clock_domain='android_CLOCK_MONOTONIC')
            phase = snapshot_phase_evidence(state['frame'])
            state['frame']['snapshot_phase_observation'] = phase
            phase_rows.append({'state_index': ordinal, 'state_available': state['state_available'],
                               'source_ref': ref, 'phase': phase})
        with gzip.open(args.output / 'snapshot-phases.jsonl.gz', 'wt', encoding='utf-8') as stream:
            for row in phase_rows:
                stream.write(json.dumps(row, separators=(',', ':')) + '\n')
        phase_report = {'states': len(phase_rows),
                        'available_states': sum(r['state_available'] for r in phase_rows),
                        'eligible_available_states': sum(r['state_available'] and r['phase']['clock_bracket_eligible_for_position_pairing'] for r in phase_rows),
                        'status_counts': dict(Counter(r['phase']['status'] for r in phase_rows)),
                        'reason_counts': dict(Counter(r['phase']['reason'] for r in phase_rows if r['phase']['reason'])),
                        'atomic_snapshot_verified': False}
    index = CommandMotionIndex(states, commands, require_snapshot_phase=args.snapshot_phase_guard)
    rows = [index.observe(i) for i, c in enumerate(commands) if c.get('kind') == 'move_direction']
    with gzip.open(args.output / 'motion-pairs.jsonl.gz', 'wt', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    report = {'schema': 'hok-request-motion-audit-v1', 'source': str(source),
              'checked_unix_s': time.time(), 'commands_retained': len(commands), 'movement_requests': len(rows),
              'statuses': dict(Counter(r['status'] for r in rows)),
              'reasons': dict(Counter(r['reason'] for r in rows if r['reason'])),
              'motion_pairs_by_hero': dict(Counter(str(r['actor_identity'][2]) for r in rows
                    if r['status'] == 'motion_pair_observed_execution_unverified')),
              'same_frame_position_conflict_count_unit': 'movement_requests_not_independent_position_failures',
              'direction_hypotheses': fit_direction_hypotheses(rows),
              'snapshot_phase_guard_required': args.snapshot_phase_guard, 'snapshot_phase': phase_report,
              'diagnostic_bounds': {'minimum_displacement_raw': index.minimum, 'maximum_displacement_raw': index.maximum,
                                    'maximum_game_frame_gap': 3, 'maximum_game_tick_gap_ms': 250},
              'source_sha256': hashes, 'source_wire_verification': str(args.output / 'source-verification.json'),
              'implementation_sha256': {name: digest(ROOT / name) for name in
                    ('hok_ai/shared_command_motion.py', 'hok_ai/snapshot_phase.py', 'scripts/audit-shared-command-motion.py')},
              'training_enabled': False, 'execution_or_hit_verified': False,
              'independent_world_position_truth_verified': False, 'world_direction_calibration_verified': False,
              'absolute_position_offset_detectable_from_displacements': False,
              'skill_direction_or_cast_position_calibrated': False,
              'all_requests_captured': False, 'game_inputs_sent': 0, 'device_accessed': False}
    if any(digest(paths[name]) != value for name, value in hashes.items()):
        raise ValueError('Source changed during offline audit')
    if any(digest(Path(path)) != expected for path, expected in verification['sources_sha256'].items()):
        raise ValueError('Original wire source changed during offline audit')
    report['source_files_unchanged'] = True
    report['motion_pairs_sha256'] = digest(args.output / 'motion-pairs.jsonl.gz')
    if args.snapshot_phase_guard:
        report['snapshot_phases_sha256'] = digest(args.output / 'snapshot-phases.jsonl.gz')
    (args.output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('movement_requests', 'statuses', 'reasons', 'training_enabled')}))


if __name__ == '__main__':
    main()
