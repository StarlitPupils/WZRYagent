"""Read-only five-account inventory; never connects to a game collector."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from .bot_match import ROOT, validate_config
from .mumu import MuMuClient


def parse_forwards(text):
    rows = set()
    for line in text.splitlines():
        fields = line.split()
        if fields:
            if len(fields) != 3:
                raise ValueError('Unexpected ADB forward inventory')
            rows.add(tuple(fields))
    return rows


def readiness(config, instances, forwards, *, live_run=None, now=None):
    validate_config(config)
    agents = config['agents']
    if len(agents) != 5 or {a['role_id'] for a in agents} != set(range(5)):
        raise ValueError('Keep one account slot for every planned role, including disabled slots')
    if len({a['slot_id'] for a in agents}) != 5:
        raise ValueError('Account slot names must be unique')
    roles = {r['role_id']: r for r in config['roster']}
    inventory = {i.index: i for i in instances}
    now = time.time() if now is None else now
    run_bindings = {}
    if live_run is not None:
        live_run = Path(live_run)
        snapshot = json.loads((live_run / 'config.json').read_text(encoding='utf-8'))
        run_bindings = {a['slot_id']: a for a in snapshot['agents'] if a.get('enabled')}
    rows = []
    for binding in sorted(agents, key=lambda a: a['role_id']):
        role = roles[binding['role_id']]
        if binding['hero_id'] != role['hero_id']:
            raise ValueError('Disabled account slots must also match the planned hero')
        row = {'slot_id': binding['slot_id'], 'role_id': role['role_id'],
               'role': role['role'], 'hero_id': role['hero_id'], 'hero_name': role['hero_name'],
               'enabled': bool(binding.get('enabled')), 'vm_index': binding.get('vm_index'),
               'serial': binding.get('serial'), 'port': binding.get('port'),
               'binding_ready': False, 'collector_forward_present': False,
               'touch_calibrated': False, 'recent_controller_status': None,
               'account_login_verified': False, 'in_match_identity_verified': False,
               'blockers': []}
        if not row['enabled']:
            row['blockers'].append('account_not_enabled')
        elif binding['vm_index'] not in inventory:
            row['blockers'].append('instance_missing')
        else:
            instance = inventory[binding['vm_index']]
            if not (instance.process_started and instance.android_started):
                row['blockers'].append('android_not_running')
            else:
                try:
                    serial = instance.serial
                except ValueError:
                    serial = None
                if serial != binding['serial']:
                    row['blockers'].append('adb_binding_changed')
                else:
                    row['binding_ready'] = True
                    row['collector_forward_present'] = (serial, 'tcp:' + str(binding['port']),
                                                         'tcp:18768') in forwards
                    if not row['collector_forward_present']:
                        row['blockers'].append('collector_forward_missing')
            profile = config.get('touch_profiles', {}).get(binding.get('touch_profile'), {})
            row['touch_calibrated'] = profile.get('calibrated') is True and profile.get('projection_calibrated') is True
            if not row['touch_calibrated']:
                row['blockers'].append('touch_profile_not_calibrated')
        prior = run_bindings.get(binding['slot_id'])
        if prior and all(prior.get(k) == binding.get(k) for k in ('vm_index', 'serial', 'port', 'hero_id', 'role_id')):
            # Only read published status: a second collector client could disrupt control.
            path = live_run / binding['slot_id'] / 'live-status.json'
            if path.is_file():
                age = now - path.stat().st_mtime
                status = json.loads(path.read_text(encoding='utf-8'))
                row['controller_status_age_s'] = round(age, 3)
                if 0 <= age <= 15:
                    row['recent_controller_status'] = status.get('status')
                    row['controller_frames'] = status.get('frames')
                    row['controller_execute'] = status.get('execute')
        rows.append(row)
    return {'schema': 'five-account-readiness-v1',
            'checked_at_utc': datetime.fromtimestamp(now, timezone.utc).isoformat(),
            'target_accounts': 5, 'enabled_accounts': sum(r['enabled'] for r in rows),
            'binding_ready_accounts': sum(r['binding_ready'] for r in rows),
            'forwarded_accounts': sum(r['collector_forward_present'] for r in rows),
            'recent_executing_controllers': sum(r['controller_execute'] is True and
                r['recent_controller_status'] in ('running', 'waiting_for_manual_restart')
                for r in rows if 'controller_execute' in r),
            'pending_roles': [r['role'] for r in rows if not r['enabled']],
            'five_bindings_ready': all(r['binding_ready'] for r in rows),
            'five_account_match_verified': False,
            'collector_health_probed': False,
            'scope': 'MuMu inventory, ADB forward table and published controller status only; not account login or game identity proof',
            'accounts': rows, 'instances': [asdict(i) for i in instances]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/bot_match.json')
    parser.add_argument('--live-run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new readiness report path')
    config = json.loads(args.config.read_text(encoding='utf-8'))
    client = MuMuClient(Path(config['adb']).resolve().parents[1])
    instances = client.instances()
    forwards = parse_forwards(client.run(client.adb, 'forward', '--list').decode('utf-8'))
    report = readiness(config, instances, forwards, live_run=args.live_run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({k: report[k] for k in ('target_accounts', 'enabled_accounts', 'binding_ready_accounts',
          'forwarded_accounts', 'recent_executing_controllers', 'pending_roles', 'five_account_match_verified')},
          ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
