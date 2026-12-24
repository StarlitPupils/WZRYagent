"""Read-only research dashboard projections. Never load weights or touch game ports.

Heavy inventory is cached off the HTTP request path. Counts from distinct units
and overlapping training runs are deliberately not added together.
"""
import json
import math
import os
import shutil
import threading
import time
from pathlib import Path
import psutil


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError):
        return {} if default is None else default


def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite(v) for v in value]
    return value


def training_live(root, training, now=None):
    """Small, owned progress projection; never import Torch or read weights."""
    now=time.time() if now is None else now
    reference=training.get('output')
    if not reference:return {}
    output=Path(reference).resolve()
    if not output.is_relative_to((Path(root)/'runs').resolve()):return {}
    def small(name):
        path=output/name
        try:
            if path.stat().st_size>2*1024*1024:return {}
        except OSError:return {}
        value=read(path);return value if isinstance(value,dict) else {}
    progress=small('training-progress-live.json');mixture=small('replay-training-mixture.json');report=small('latest-training.json')
    running=False;pid=training.get('pid')
    if type(pid) is int:
        try:
            args=psutil.Process(pid).cmdline()
            running=('hok_ai.bot_observer_training' in args and '--output' in args and
                Path(args[args.index('--output')+1]).resolve()==output)
        except (psutil.Error,ValueError,IndexError,OSError):pass
    stamp=progress.get('checked_unix_s');age=max(0,now-stamp) if type(stamp) in (int,float) and math.isfinite(stamp) else None
    complete=bool(training.get('status')=='completed_scaled_observer_shadow_only' and
        report.get('status')=='trained_shadow_only' and report.get('checkpoint_sha256') and
        report['checkpoint_sha256']==training.get('checkpoint_sha256'))
    return finite(dict(output_name=output.name,progress=progress,mixture=mixture,owner_running=running,
        age_s=age,stale=bool(running and (age is None or age>30)),completion_verified=complete,
        completed_epochs=len(report.get('epochs',[])) if complete else None,
        selected_epoch=report.get('selected_epoch') if complete else None,controls_device=False))


def normalize_report(path, current_output):
    report = read(path)
    if not report:
        return None
    temporal = str(report.get('schema', '')).startswith('native-observer-temporal')
    samples = report.get('samples')
    windows = report.get('windows', {}) if temporal else (samples if isinstance(samples, dict) else {})
    epochs = report.get('epochs', [])
    if not isinstance(epochs, list):
        epochs = []
    completed = report.get('completed_unix_s', report.get('completed_utc_unix_s', path.stat().st_mtime))
    result = {
        'id': path.parent.name, 'name': path.parent.name,
        'family': ('十人交互时序网络' if report.get('architecture','legacy')!='legacy' else '时序观测网络') if temporal else '历史动作模仿网络',
        'architecture': report.get('architecture','legacy'), 'precision': report.get('precision','fp32'),
        'schema': report.get('schema'), 'report_path': str(path),
        'current': path.parent.resolve() == Path(current_output).resolve() if current_output else False,
        'completed_unix_s': completed, 'batch': report.get('batch'),
        'samples': samples if isinstance(samples, int) else None,
        'windows': windows, 'count_unit': '时序窗口' if temporal else '记录行',
        'epochs': epochs, 'selected_epoch': report.get('selected_epoch'),
        'parameters': report.get('parameters'), 'device': report.get('device'),
        'warm_started': report.get('warm_started'), 'checkpoint_sha256': report.get('checkpoint_sha256'),
        'checkpoint_path': str(path.parent / 'latest-candidate.pt') if (path.parent / 'latest-candidate.pt').exists() else None,
        'validation': report.get('validation', {}), 'test': report.get('test', {}),
        'before_training': report.get('before_training', {}),
        'sources': report.get('loaded_observation_sources', []),
        'role_hero_pairs': report.get('trained_role_hero_pairs', []),
        'rejections': report.get('deployment_rejections', report.get('rejection_reasons', [])),
        'deployment': report.get('deployment', report.get('status', 'unknown')),
        'controls_device': report.get('controls_device') is True,
        'training_seconds': report.get('training_and_epoch_validation_seconds'),
        'excluded_samples': report.get('capture_integrity', {}).get('excluded_samples'),
        'skill_positives': report.get('skill_training_positives', []),
        'skill_negatives': report.get('skill_training_negatives', []),
        'skill_slots': report.get('skill_slot_order', []),
        'experience_replay': report.get('experience_replay'),
        'effect_events': report.get('observed_attributable_effect_events'),
        'effect_windows': report.get('effect_training_windows'),
        'whole_match_partitioning': report.get('whole_match_partitioning'),
        'aliases': [],
    }
    # Legacy feature comparisons are a different task, not temporal direction scores.
    result['feature_comparison'] = report.get('expanded_feature_comparison', {}).get('summary', {})
    if not temporal:
        preferred = report.get('expanded_feature_comparison', {}).get('preferred_features_by_validation')
        feature = result['feature_comparison'].get(preferred, {})
        if feature:
            result['test'] = report.get('test') or feature.get('test', {})
            result['parameters'] = result['parameters'] or feature.get('parameters')
            result['evaluation_origin'] = f'特征对照 {preferred} · 测试报告'
        result['split_note'] = '历史时间切分报告，缺少独立对局效果验收'
    result['candidates'] = {k: report.get(k) for k in ('recurrent_candidate', 'cooperative_candidate') if report.get(k)}
    return result


def inventory(root, runtime):
    runs = root / 'runs'
    models = []
    current = runtime.get('training', {}).get('output')
    for path in runs.glob('*/latest-training.json'):
        model = normalize_report(path, current)
        if model:
            models.append(model)
    for kind, family in [('recurrent-candidate', '五分路 GRU 动作网络'), ('cooperative-candidate', '五智能体协同 CTDE')]:
        candidates = list(runs.glob(f'*/batch-*/{kind}/evaluation.json'))
        if not candidates:
            continue
        path = max(candidates, key=lambda p: p.stat().st_mtime)
        report = read(path)
        after = report.get('after', {})
        models.append({'id': kind, 'name': family, 'family': family, 'current': False,
                       'report_path': str(path), 'completed_unix_s': path.stat().st_mtime,
                       'schema': report.get('schema'), 'parameters': report.get('parameters', report.get('model_parameters')),
                       'checkpoint_sha256': report.get('checkpoint_sha256'),
                       'checkpoint_path': next((str(p) for p in path.parent.glob('*.pt')), None),
                       'windows': report.get('samples', {}), 'samples': None, 'epochs': [],
                       'count_unit': '团队时间行' if kind == 'cooperative-candidate' else '记录行',
                       'selected_epoch': report.get('best_epoch'), 'device': report.get('hardware', {}).get('device'),
                       'validation': after.get('validation', {}), 'test': after.get('test', {}),
                       'before_training': report.get('before', {}), 'feature_comparison': {},
                       'sources': [], 'role_hero_pairs': [], 'aliases': [],
                       'training_seconds': report.get('training_s'),
                       'deployment': report.get('deployment'), 'controls_device': report.get('controls_device', False),
                       'rejections': report.get('rejection_reasons', []),
                       'split_evidence': report.get('split', {}),
                       'split_note': '同局时间切分，不能代替独立对局泛化评估',
                       'on_policy_mappo_performed': report.get('on_policy_MAPPO_performed', False)})
    models.sort(key=lambda x: (x['current'], x['completed_unix_s']), reverse=True)
    # Copied checkpoints are aliases, not independently trained models.
    unique, hashes = [], {}
    for model in models:
        key = model['checkpoint_sha256']
        if key and key in hashes:
            hashes[key]['aliases'].append(model['id'])
        else:
            unique.append(model)
            if key:
                hashes[key] = model
    file_ids, by_kind, files, hardlinks = set(), {}, 0, 0
    errors = 0
    for directory, _, names in os.walk(runs, followlinks=False):
        for name in names:
            path = Path(directory) / name
            try:
                stat = path.stat()
                identity = (stat.st_dev, stat.st_ino) if stat.st_ino else str(path.resolve())
                if identity in file_ids:
                    hardlinks += 1
                    continue
                file_ids.add(identity)
                files += 1
                if name.startswith('frames.'):
                    category = '四通道原始记录'
                elif name.endswith(('.pt', '.npz')):
                    category = '模型权重'
                elif name.endswith(('.zst', '.jsonl')):
                    category = '观测、标签与索引'
                else:
                    category = '报告及其他'
                by_kind[category] = by_kind.get(category, 0) + stat.st_size
            except OSError:
                errors += 1
    volume_runs = []
    # One row per acquisition/analysis archive; no cross-row unique-frame assertion.
    for path in runs.glob('*/live-status.json'):
        live = read(path)
        if 'actual_capture_hz' in live and 'frames' in live:
            volume_runs.append({'name': path.parent.name, 'kind': '原始采集', 'frames': live['frames'],
                                'hz': live.get('actual_capture_hz'), 'target_hz': live.get('target_capture_hz'),
                                'gaps': live.get('capture_gaps'), 'checked_unix_s': live.get('checked_unix_s'),
                                'source': str(path.parent)})
    for path in runs.glob('*/observer/live-status.json'):
        live = read(path)
        if 'frames' in live:
            volume_runs.append({'name': path.parent.parent.name, 'kind': '分析观测', 'frames': live['frames'],
                                'hz': None, 'target_hz': live.get('target_capture_hz'),
                                'gaps': live.get('capture_gaps'), 'checked_unix_s': live.get('checked_unix_s'),
                                'source': str(path.parent.parent)})
    volume_runs.sort(key=lambda r: r.get('checked_unix_s') or 0, reverse=True)
    usage = shutil.disk_usage(root)
    index = read(root / '.runtime/current-models.json')
    artifacts = []
    current_source = runtime.get('control', {}).get('source')
    current_artifacts = list((Path(current_source) / 'observer').glob('camp-*-latest-model.npz')) if current_source else []
    if current_artifacts:
        for path in sorted(current_artifacts):
            stat = path.stat()
            artifacts.append({'name': path.name, 'family': '当前逐阵营 / 分路轻量观测器',
                              'path': str(path), 'bytes': stat.st_size, 'modified_unix_s': stat.st_mtime,
                              'controls_device': False, 'performance_evaluation': None})
    else:
        for key, value in index.get('observer_models', {}).items():
            artifacts.append({'name': key, 'family': '历史索引 · 逐阵营 / 分路轻量观测器', **value})
    return finite({'checked_unix_s': time.time(), 'models': unique, 'report_count': len(models),
                   'artifacts': artifacts, 'volume_runs': volume_runs,
                   'disk': {'root': str(runs), 'unique_file_bytes': sum(by_kind.values()),
                            'categories': by_kind, 'unique_files': files, 'duplicate_hardlinks': hardlinks,
                            'unreadable_files': errors, 'volume_free_bytes': usage.free, 'volume_total_bytes': usage.total,
                            'basis': 'runs目录去重文件逻辑字节；不等于磁盘分配空间，统计过程中持续增长'},
                   'controls_device': False})


class ResearchOverview:
    def __init__(self, root, runtime_path, data):
        self.root, self.runtime_path, self.data = Path(root), Path(runtime_path), Path(data)
        self.lock = threading.Lock()
        self.snapshot = None
        self.scanning = False
        self.last_attempt = 0
        self.error = None

    def refresh(self):
        try:
            value = inventory(self.root, read(self.runtime_path))
            with self.lock:
                self.snapshot, self.error = value, None
        except Exception as exc:
            with self.lock:
                self.error = f'{type(exc).__name__}: {exc}'
        finally:
            with self.lock:
                self.scanning = False

    def get(self):
        now = time.time()
        with self.lock:
            if not self.scanning and now - self.last_attempt >= 60:
                self.scanning, self.last_attempt = True, now
                threading.Thread(target=self.refresh, daemon=True).start()
            snapshot, error, scanning = self.snapshot, self.error, self.scanning
        r = read(self.runtime_path)
        capture_root = r.get('high_rate_acquisition', {}).get('source')
        analysis_root = r.get('control', {}).get('source')
        raw = read(Path(capture_root) / 'live-status.json') if capture_root else {}
        raw.setdefault('target_capture_hz',r.get('high_rate_acquisition',{}).get('target_hz'))
        analysis = read(Path(analysis_root) / 'observer/live-status.json') if analysis_root else {}
        audit = read(Path(analysis_root) / 'observer/consistency-audit-status.json') if analysis_root else {}
        dataset = r.get('training', {}).get('source')
        selection = read(Path(dataset) / 'selection-evidence.json') if dataset else {}
        build = read(self.data / 'build-status.json')
        diagnostics_pointer=read(self.root/'.runtime/policy-diagnostics.json')
        def owned_summary(key):
            reference=diagnostics_pointer.get(key)
            if not reference:return {}
            path=Path(reference).resolve()
            if not path.is_relative_to((self.root/'runs').resolve()):return {}
            try:
                if path.stat().st_size>2*1024**2:return {}
            except OSError:return {}
            return read(path)
        motion_diagnostics=owned_summary('motion_dashboard')
        if motion_diagnostics:
            motion_diagnostics['matches_current_checkpoint']=bool(motion_diagnostics.get('checkpoint_sha256') and
                motion_diagnostics['checkpoint_sha256']==r.get('training',{}).get('checkpoint_sha256'))
        request_diagnostics=owned_summary('request_summary')
        fresh_evaluation=owned_summary('fresh_evaluation')
        corrector=owned_summary('corrector_report')
        corrector_progress=owned_summary('corrector_progress')
        motion_objectives=owned_summary('motion_objectives')
        if motion_objectives:
            motion_objectives['matches_current_checkpoint']=bool(motion_objectives.get('base_checkpoint_sha256') and
                motion_objectives['base_checkpoint_sha256']==r.get('training',{}).get('checkpoint_sha256'))
        hero_names=owned_summary('hero_names')
        if corrector:
            corrector['matches_current_checkpoint']=bool(corrector.get('base_checkpoint_sha256') and
                corrector['base_checkpoint_sha256']==r.get('training',{}).get('checkpoint_sha256'))
        if fresh_evaluation:
            fresh_evaluation['current_checkpoint_sha256']=r.get('training',{}).get('checkpoint_sha256')
            fresh_evaluation['matches_current_checkpoint']=any(
                m.get('checkpoint_sha256')==fresh_evaluation['current_checkpoint_sha256']
                for m in fresh_evaluation.get('models',{}).values())
        return finite({'schema': 'honor-research-dashboard-v1', 'checked_unix_s': now,
                       'inventory': snapshot, 'inventory_refreshing': scanning, 'inventory_error': error,
                       'live': {'raw': raw, 'raw_source': capture_root, 'analysis': analysis,
                                'analysis_source': analysis_root,
                                'raw_age_s': max(0, now - raw['checked_unix_s']) if raw.get('checked_unix_s') else None,
                                'analysis_age_s': max(0, now - analysis['checked_unix_s']) if analysis.get('checked_unix_s') else None},
                       'training': r.get('training', {}), 'training_live': training_live(self.root,r.get('training',{}),now), 'selection': selection,
                       'audit': audit, 'build': build,
                       'diagnostics':{'motion':motion_diagnostics,'requests':request_diagnostics,'fresh_evaluation':fresh_evaluation,
                                      'corrector':corrector,'corrector_progress':corrector_progress,'hero_names':hero_names,
                                      'motion_objectives':motion_objectives},
                       'adoption': r.get('neural_adoption', {}),
                       'mappo_rollouts_ready': r.get('training', {}).get('native_mappo_online_rollouts_ready') is True,
                       'metrics_update': '实时状态5秒；模型和目录清单60秒；英雄统计每局归档',
                       'game_inputs_enabled': r.get('control', {}).get('execute') is True})
