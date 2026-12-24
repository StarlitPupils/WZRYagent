from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from hok_ai.bot_match import ROOT, run
from hok_ai.bot_roster import readiness, parse_forwards
from hok_ai.mumu import Instance


class FiveAccountTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / 'configs/bot_match.json').read_text(encoding='utf-8'))
        self.instances = [Instance(1, 'roam', '15', True, True, '127.0.0.1', 16416),
                          Instance(4, 'jungle', '15', True, True, '127.0.0.1', 16512)]
        self.forwards = parse_forwards('127.0.0.1:16416 tcp:18768 tcp:18768\n'
                                       '127.0.0.1:16512 tcp:18769 tcp:18768\n')

    def test_two_accounts_keep_three_explicit_pending_roles(self):
        report = readiness(self.config, self.instances, self.forwards)
        self.assertEqual(report['target_accounts'], 5)
        self.assertEqual(report['binding_ready_accounts'], 2)
        self.assertEqual(report['forwarded_accounts'], 2)
        self.assertEqual(report['pending_roles'], ['clash', 'mid', 'farm'])
        self.assertFalse(report['five_account_match_verified'])
        self.assertFalse(report['collector_health_probed'])
        self.assertTrue(all(not a['account_login_verified'] for a in report['accounts']))

    def test_changed_adb_and_missing_forward_are_distinct(self):
        changed = [Instance(1, 'roam', '15', True, True, '127.0.0.1', 16999), self.instances[1]]
        report = readiness(self.config, changed, set())
        by_role = {r['role']: r for r in report['accounts']}
        self.assertIn('adb_binding_changed', by_role['roam']['blockers'])
        self.assertIn('collector_forward_missing', by_role['jungle']['blockers'])
        self.assertEqual(report['binding_ready_accounts'], 1)

    def test_disabled_hero_and_duplicate_slot_cannot_hide_in_plan(self):
        for field, value in [('hero_id', 178), ('slot_id', 'roam')]:
            config = deepcopy(self.config)
            config['agents'][2][field] = value
            with self.assertRaises(ValueError): readiness(config, self.instances, self.forwards)

    def test_status_must_be_recent_and_match_this_binding(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path / 'config.json').write_text(json.dumps(self.config), encoding='utf-8')
            (path / 'roam').mkdir()
            status = path / 'roam/live-status.json'
            status.write_text(json.dumps({'status': 'waiting_for_manual_restart', 'frames': 12, 'execute': True}), encoding='utf-8')
            now = time.time()
            os.utime(status, (now, now))
            result = readiness(self.config, self.instances, self.forwards, live_run=path, now=now + 5)
            self.assertEqual(result['recent_executing_controllers'], 1)
            result = readiness(self.config, self.instances, self.forwards, live_run=path, now=now + 16)
            self.assertEqual(result['recent_executing_controllers'], 0)
            changed = deepcopy(self.config)
            changed['agents'][0]['serial'] = '127.0.0.1:16999'
            result = readiness(changed, self.instances, self.forwards, live_run=path, now=now + 5)
            self.assertEqual(result['recent_executing_controllers'], 0)

    def test_stopped_android_is_not_binding_ready(self):
        inactive = [Instance(1, 'roam', '15', False, False, None, None), self.instances[1]]
        result = readiness(self.config, inactive, self.forwards)
        self.assertEqual(result['binding_ready_accounts'], 1)
        self.assertIn('android_not_running', result['accounts'][4]['blockers'])

    def test_five_workers_start_together_and_keep_distinct_leases(self):
        config = deepcopy(self.config)
        for role in config['agents']:
            index = role['role_id']
            role.update(enabled=True, vm_index=100 + index, serial=f'127.0.0.1:{19000 + index}', port=20000 + index)
        barrier = threading.Barrier(5)
        leased, finished, released = [], [], []
        lock = threading.Lock()

        @contextmanager
        def lease(path, serial):
            leased.append(serial)
            try: yield
            finally: released.append(serial)

        def worker(cfg, binding, output, seconds, execute, stop):
            self.assertEqual(len(leased), 5)
            barrier.wait(timeout=5)  # A serial scheduler cannot satisfy this barrier.
            with lock: finished.append(binding['role_id'])
            return {'agent': binding['slot_id'], 'status': 'completed'}

        with tempfile.TemporaryDirectory() as temporary, patch('hok_ai.bot_match.DeviceLease', lease), \
                patch('hok_ai.bot_match.run_agent', worker):
            output = Path(temporary) / 'five'
            reports = run(config, output, seconds=1, execute=False)
            self.assertEqual(len(reports), 5)
            summary = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
            self.assertFalse(summary['five_account_match_verified'])
        self.assertEqual(sorted(finished), list(range(5)))
        self.assertEqual(set(leased), set(released))
        self.assertEqual(len(set(leased)), 5)


if __name__ == '__main__':
    unittest.main()
