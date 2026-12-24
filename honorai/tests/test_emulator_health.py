from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from hok_ai.bot_health_controls import InputBackoff
from hok_ai.emulator_health import HealthTracker,IncidentCollector
from hok_ai.training_resources import resource_decision
from hok_ai.bot_match import ROOT,run_agent
from test_bot_match import frame


class EmulatorHealthTests(unittest.TestCase):
    def test_normal_lobby_pause_and_fresh_progress_do_not_report_freeze(self):
        tracker=HealthTracker()
        for now,state in ((0,'waiting_for_manual_restart'),(100,'armed_waiting_for_match')):
            self.assertFalse(tracker.observe({'frames':0,'game_time_s':None,'status':state},now)['request_probe'])
        before={'frames':10,'game_time_s':1,'status':'running','game_paused':True}
        self.assertFalse(tracker.observe(before,101)['request_probe'])
        self.assertFalse(tracker.observe(before,150)['request_probe'])
        for i in range(3):
            s={**before,'frames':20+i,'game_time_s':2+i,'game_paused':False}
            self.assertFalse(tracker.observe(s,151+i)['request_probe'])

    def test_stalled_frames_or_unpaused_clock_and_recovery_are_distinguished(self):
        tracker=HealthTracker()
        row={'frames':10,'game_time_s':1,'status':'running','game_paused':False}
        tracker.observe(row,0)
        self.assertEqual(tracker.observe(row,13)['stage'],'capture_or_controller_stalled')
        self.assertEqual(tracker.observe({**row,'frames':11},14)['stage'],'unpaused_match_clock_stalled')
        self.assertEqual(tracker.observe({**row,'frames':12,'game_time_s':2},15)['stage'],'observing')

    def test_recent_failure_pressure_pauses_only_new_batches_and_stale_signals_expire(self):
        gib=1024**3
        self.assertTrue(resource_decision(8*gib,6*gib,[],100)['ready'])
        self.assertFalse(resource_decision(gib,6*gib,[],100)['ready'])
        self.assertFalse(resource_decision(8*gib,gib//2,[],100)['ready'])
        signal={'unix_s':90,'suspected_hang':True}
        self.assertFalse(resource_decision(8*gib,6*gib,[signal],100)['ready'])
        self.assertTrue(resource_decision(8*gib,6*gib,[signal],200)['ready'])

    def test_failed_input_backoff_never_replays_an_action_and_success_clears_it(self):
        gate=InputBackoff(True)
        for t in (0,1,2):gate.observe({'status':'input_transport_error','executed':False},t)
        self.assertTrue(gate.blocked(3));self.assertFalse(gate.blocked(17))
        gate.observe({'status':'input_backoff','executed':False},10)
        self.assertEqual(gate.until,17)
        gate.observe({'status':'input_dispatched','executed':True},18)
        self.assertEqual(gate.failures,0);self.assertFalse(gate.blocked(19))

    def test_incident_collection_is_read_only_bounded_and_does_not_restart(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/'source';source.mkdir()
            binding={'serial':'127.0.0.1:16416','vm_index':1}
            collector=IncidentCollector('adb',binding,root/'diagnostics',source)
            with patch.object(collector,'command',return_value={'returncode':0,'stdout':'123 456','elapsed_s':.1}), \
                    patch('hok_ai.emulator_health.host_health',return_value={}),patch('hok_ai.emulator_health.subprocess.run') as run:
                run.return_value.stdout=b'GPU healthy'
                self.assertTrue(collector.request({'stage':'input_transport_error'}))
                self.assertFalse(collector.request({'stage':'input_transport_error'}))
                collector.close()
            report=json.loads((root/'diagnostics/incident-0001/report.json').read_text(encoding='utf-8'))
            self.assertFalse(report['restart_performed']);self.assertFalse(report['input_sent'])
            self.assertFalse(report['collector_connection_opened'])
            self.assertEqual(report['classification'],'adb_responsive_in_incident')
            self.assertFalse(collector.last_result['suspected_hang'])

    def test_three_input_failures_do_not_stop_other_accounts_when_recovery_enabled(self):
        config=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        config.update(native_candidate=None,navigation=None,end_screen=None,decision_hz=1000,recover_input_transport=True)
        binding={'slot_id':'clash','role_id':0,'hero_id':166,'serial':'127.0.0.1:19999',
            'port':20000,'touch_profile':'standard1600'}
        stop=threading.Event();i=0
        def pull(*args,**kwargs):
            nonlocal i
            i+=1;f=frame(100+i*500)
            if i==8:stop.set()
            return f,[b'raw']*4
        with tempfile.TemporaryDirectory() as temporary,patch('hok_ai.bot_match.GameClient') as factory, \
                patch('hok_ai.bot_match.AdbTouch') as touch:
            config['stop_file']=str(Path(temporary)/'STOP_TEST')
            factory.return_value.__enter__.return_value.pull_with_core.side_effect=pull
            touch.return_value.dispatch.side_effect=TimeoutError('test input timeout');touch.return_value.close.return_value=[]
            report=run_agent(config,binding,Path(temporary)/'clash',5,True,stop)
            self.assertEqual(report['status'],'completed');self.assertEqual(report['frames'],8)
            self.assertEqual(report['input_transport_failures'],3);self.assertEqual(touch.return_value.dispatch.call_count,3)
            operations=[json.loads(s) for s in (Path(temporary)/'clash/operations.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertTrue(any(row['dispatch']['status']=='input_backoff' for row in operations))
            self.assertTrue(all(not row['dispatch']['executed'] for row in operations))


if __name__=='__main__':unittest.main()
