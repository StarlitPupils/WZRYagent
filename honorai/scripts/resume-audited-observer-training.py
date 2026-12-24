"""Bounded GPU shadow rehearsal from two disjoint, previously audited archives.

Preserve original rows, match partitions, archives and checkpoints. This uses
state-transition proxies, not the unaccepted all-player input request labels.
"""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.service_process import launch


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def verified_curated(source):
    source = source.resolve()
    if not source.is_relative_to(ROOT): raise ValueError('Archive must be in this workspace')
    evidence = read(source/'selection-evidence.json'); config = read(source/'config.json')
    selected = set(evidence['selected_matches'])
    if (not selected or len(selected) != len(evidence['selected_matches']) or
            evidence.get('all_three_audits_passed') is not True or
            evidence.get('promotion_to_controller_allowed') is not False or config.get('execute_control') is not False or
            config.get('observation_mode') != 'spectator' or set(config['selected_closed_segments']) != selected):
        raise ValueError('Explicit audited, closed, shadow-only spectator archive required')
    original = Path(evidence['source']).resolve()
    if not original.is_relative_to(ROOT): raise ValueError('Original source outside workspace')
    manifests, proof = [], {}
    for path in sorted((source/'observer/matches').glob('*/manifest.json')):
        manifest = read(path)
        if (manifest['status'] != 'closed' or manifest['last_tick_ms']-manifest['first_tick_ms'] <= 420000 or
                manifest['observer_match_id'] not in selected): raise ValueError('Unqualified curated segment')
        reports = sorted((original/'observer/consistency-audits').glob(f'match-{manifest["match_index"]:06d}-check-*/report.json'))
        if len(reports) != 3 or any(read(report)['status'] != 'passed' for report in reports):
            raise ValueError('All three original audit reports must still pass')
        for item in [path, path.parent/'index.jsonl', *reports]: proof[str(item)] = digest(item)
        manifests.append(manifest['observer_match_id'])
    if set(manifests) != selected or len(manifests) != len(selected): raise ValueError('Curated match population differs')
    if (source/'observer/capture-integrity-events.jsonl').read_text(encoding='utf-8').strip():
        raise ValueError('Curated archive contains integrity alerts')
    for item in [source/'config.json', source/'selection-evidence.json',
                 source/'observer/demonstrations.jsonl.zst', source/'observer/player-transitions.jsonl.zst']:
        proof[str(item)] = digest(item)
    return config, evidence, selected, proof


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--history-source', type=Path, required=True)
    p.add_argument('--history-output', type=Path, required=True)
    p.add_argument('--seed', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=3)
    args = p.parse_args()
    if not 1 <= args.epochs <= 6 or not args.seed.is_file(): raise ValueError('Existing seed and 1..6 epochs required')
    import psutil
    from hok_ai.pipeline_control import owned
    if any('hok_ai.bot_observer_training' in argv for _, argv, _ in owned(ROOT)):
        raise ValueError('GPU observer training already has an owner')
    config, primary, primary_matches, proof = verified_curated(args.source)
    history_config, history, history_matches, history_proof = verified_curated(args.history_source)
    if primary_matches & history_matches: raise ValueError('Overlapping archive segments would double-count samples')
    if config['teacher_hero_ids'] != history_config['teacher_hero_ids']: raise ValueError('Teacher vocabulary differs')
    if not (args.history_output/'skill-effect-state.json').is_file(): raise ValueError('Verified history evidence cache required')
    proof.update(history_proof); proof[str(args.seed.resolve())] = digest(args.seed)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d-%H%M%S')
    dataset = ROOT/'runs'/f'professional-rehearsal-{stamp}'
    output = ROOT/'runs'/f'professional-shadow-gpu-{stamp}-rehearsal'
    dataset.mkdir(exist_ok=False); output.mkdir(exist_ok=False)
    observer = dataset/'observer'
    for path in (args.source/'observer').rglob('*'):
        target = observer/path.relative_to(args.source/'observer')
        if path.is_symlink(): raise ValueError('Unexpected archive symlink')
        if path.is_dir(): target.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix == '.zst':
                os.link(path, target)
                if not os.path.samefile(path, target): raise ValueError('Compressed archive hardlink differs')
            else: shutil.copy2(path, target)
    for path in (observer/'matches').glob('*/manifest.json'):
        value = read(path); value.update(folder=str(path.parent), authoritative_agent_directory=str(observer))
        save(path, value)
    config.update(initial_observation_candidate=str(args.seed.resolve()), execute_control=False,
        demonstration_history_sources=[{'source': str(args.history_source.resolve()), 'output': str(args.history_output.resolve())}],
        rehearsal_from=str(args.source.resolve()), raw_input_request_labels_enabled=False)
    save(dataset/'config.json', config)
    # Copy only derived evidence caches; they are writable in the new output.
    # The primary archive and seed output already share these unchanged match IDs.
    effect_state = read(args.seed.parent/'skill-effect-state.json')
    max_row = max(json.loads(line)['run_row'] for path in (observer/'matches').glob('*/index.jsonl')
                  for line in path.read_text(encoding='utf-8').splitlines())
    if effect_state['last_run_row'] < max_row: raise ValueError('Primary evidence cache is incomplete')
    for line in (args.seed.parent/'observed-skill-effects.jsonl').read_text(encoding='utf-8').splitlines():
        if json.loads(line)['match_id'] not in primary_matches: raise ValueError('Evidence cache belongs to another archive')
    for name in ('skill-effect-state.json', 'observed-skill-effects.jsonl'):
        shutil.copy2(args.seed.parent/name, output/name)
    counts = {key: primary['record_counts'][key]+history['record_counts'][key] for key in primary['record_counts']}
    options = {'epochs_per_batch': args.epochs, 'warm_learning_rate': 5e-5, 'validation_patience': 2}
    save(output/'training-options.json', options)
    proof_now = {name: digest(name) for name in proof}
    if proof_now != proof: raise ValueError('Audited sources changed during preparation')
    evidence = dict(schema='audited-observer-shadow-rehearsal-v1', status='prepared',
        dataset=str(dataset), output=str(output), primary=str(args.source.resolve()), history=str(args.history_source.resolve()),
        selected_matches=sorted(primary_matches|history_matches), record_counts=counts,
        unique_selected_segments=len(primary_matches|history_matches), sources_sha256=proof,
        initial_checkpoint=str(args.seed.resolve()), initial_checkpoint_sha256=digest(args.seed),
        same_source_group_partitions_preserved=True, independent_validation_available=False,
        replaying_existing_verified_material=True, raw_input_request_labels_enabled=False,
        promotion_to_controller_allowed=False, input_dispatches=0, source_archives_modified=False,
        training_options=options, checked_unix_s=time.time())
    save(dataset/'selection-evidence.json', evidence); save(output/'selection-evidence.json', evidence)
    child = launch([str(ROOT/'.venv-gpu/Scripts/python.exe'), '-m', 'hok_ai.bot_observer_training',
        '--source', str(dataset), '--output', str(output), '--device', 'cuda', '--epochs', str(args.epochs), '--once'],
        ROOT/'.runtime', output.name, cwd=ROOT)
    evidence.update(status='running_audited_proxy_gpu_shadow_rehearsal', pid=child.pid)
    save(output/'selection-evidence.json', evidence)
    pointer = ROOT/'.runtime/current-bot-training.json'; runtime = read(pointer)
    runtime['training_before_rehearsal'] = runtime['training']
    runtime['professional_shadow_training'] = evidence
    runtime['training'].update(pid=child.pid, source=str(dataset), output=str(output), device='cuda',
        status=evidence['status'], controls_device=False, latest_candidate=str(output/'latest-candidate.pt'),
        module='hok_ai.bot_observer_training', new_operation_request_labels_enabled=False)
    save(pointer, runtime)
    print(json.dumps({key: evidence[key] for key in ('status', 'pid', 'dataset', 'output', 'record_counts', 'unique_selected_segments')}, ensure_ascii=False))


if __name__ == '__main__': main()
