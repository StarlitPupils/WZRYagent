from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import MagicMock,Mock,patch

from hok_ai.bot_reconnect import ReconnectingClient,CollectorRecovery
from hok_ai.bot_match import ROOT,run_agent
from hok_ai.bot_reward_training import replay_agent
from test_bot_match import frame


class CollectorReconnectTests(unittest.TestCase):
    def helper(self,root):
        config={'adb':'adb','collector_recovery':{'enabled':True,'binary_sha256':'a'*64,'guest_port':18768}}
        binding={'serial':'127.0.0.1:16416','port':18768,'collector_directory':'/data/local/tmp/known-collector'}
        return CollectorRecovery(config,binding,Path(root))

    def test_dead_connection_is_closed_before_a_fresh_client(self):
        first=MagicMock();second=MagicMock()
        first.__enter__.return_value.pull_with_core.side_effect=ConnectionError('lost')
        second.__enter__.return_value.pull_with_core.return_value=('fresh',())
        factory=Mock(side_effect=[first,second])
        with ReconnectingClient(factory) as client:
            with self.assertRaises(ConnectionError):client.pull_with_core()
            self.assertEqual(client.pull_with_core()[0],'fresh')
        self.assertEqual(factory.call_count,2);first.__exit__.assert_called_once();second.__exit__.assert_called_once()

    def test_no_game_does_not_start_app_root_adb_or_collector(self):
        with tempfile.TemporaryDirectory() as temporary:
            helper=self.helper(temporary)
            with patch.object(helper,'command',side_effect=['','device']) as command,patch('hok_ai.bot_reconnect.subprocess.Popen') as launch:
                self.assertEqual(helper.ensure()['status'],'waiting_for_game_process')
                self.assertEqual(command.call_count,2);launch.assert_not_called()

    def test_disconnected_adb_reconnects_only_manager_verified_running_binding(self):
        with tempfile.TemporaryDirectory() as temporary:
            helper=self.helper(temporary);helper.binding['vm_index']=1
            with patch.object(helper,'command',side_effect=['','']),patch('hok_ai.bot_reconnect.MuMuClient') as manager, \
                    patch('hok_ai.bot_reconnect.subprocess.Popen') as launch:
                instance=manager.return_value.instance.return_value
                instance.process_started=True;instance.serial=helper.binding['serial']
                self.assertEqual(helper.ensure()['status'],'verified_local_adb_reconnected')
                manager.return_value.run.assert_called_once_with(manager.return_value.adb,'connect',helper.binding['serial'])
                launch.assert_not_called()

    def test_disconnected_adb_different_endpoint_is_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            helper=self.helper(temporary);helper.binding['vm_index']=1
            with patch.object(helper,'command',side_effect=['','']),patch('hok_ai.bot_reconnect.MuMuClient') as manager:
                instance=manager.return_value.instance.return_value
                instance.process_started=True;instance.serial='127.0.0.1:19999'
                self.assertEqual(helper.ensure()['status'],'adb_endpoint_differs_do_not_connect')
                manager.return_value.run.assert_not_called()

    def test_existing_listener_and_existing_collector_are_not_restarted(self):
        with tempfile.TemporaryDirectory() as temporary:
            helper=self.helper(temporary)
            replies=['123','0: 00000000:4950 00000000:0000 0A','127.0.0.1:16416 tcp:18768 tcp:18768']
            with patch.object(helper,'command',side_effect=replies),patch('hok_ai.bot_reconnect.subprocess.Popen') as launch:
                self.assertEqual(helper.ensure()['status'],'existing_listener_forward_restored');launch.assert_not_called()
            helper=self.helper(temporary)
            with patch.object(helper,'command',side_effect=['123','','12 /data/local/tmp/known-collector/game-collector-x86_64']), \
                    patch('hok_ai.bot_reconnect.subprocess.Popen') as launch:
                self.assertEqual(helper.ensure()['status'],'existing_collector_not_restarted');launch.assert_not_called()

    def test_changed_binary_is_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            helper=self.helper(temporary)
            with patch.object(helper,'command',side_effect=['123','','','0','b'*64+' file']), \
                    patch('hok_ai.bot_reconnect.subprocess.Popen') as launch:
                self.assertEqual(helper.ensure()['status'],'collector_binary_differs_do_not_start');launch.assert_not_called()

    def test_only_verified_missing_collector_is_started(self):
        with tempfile.TemporaryDirectory() as temporary:
            helper=self.helper(temporary)
            with patch.object(helper,'command',side_effect=['123','','','0','a'*64+' file','','']), \
                    patch('hok_ai.bot_reconnect.subprocess.Popen') as launch:
                launch.return_value.pid=999
                result=helper.ensure()
                self.assertEqual(result['status'],'missing_collector_started')
                self.assertEqual(launch.call_args.args[0][-3:],['/data/local/tmp/known-collector/run-game-collector.sh','--port','18768'])

    def test_reconnect_keeps_capture_alive_resets_reward_and_marks_gap(self):
        config=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        config.update(native_candidate=None,navigation=None,end_screen=None,decision_hz=1000,
                      recover_collector_disconnects=True,collector_recovery={'enabled':False})
        binding={'slot_id':'clash','role_id':0,'hero_id':166,'serial':'127.0.0.1:19999','port':20000,'touch_profile':'standard1600'}
        stop=threading.Event();items=iter([100,ConnectionError('test disconnect'),300,800])
        def pull(*args,**kwargs):
            value=next(items)
            if isinstance(value,Exception):raise value
            if value==800:stop.set()
            return frame(value),[b'raw']*4
        with tempfile.TemporaryDirectory() as temporary,patch('hok_ai.bot_match.GameClient') as factory, \
                patch('hok_ai.bot_match.AdbTouch') as touch,patch.object(stop,'wait',return_value=False):
            config['stop_file']=str(Path(temporary)/'STOP_TEST')
            factory.return_value.__enter__.return_value.pull_with_core.side_effect=pull
            touch.return_value.dispatch.return_value={'executed':False};touch.return_value.close.return_value=[]
            output=Path(temporary)/'clash'
            report=run_agent(config,binding,output,5,True,stop)
            self.assertEqual(report['status'],'completed');self.assertEqual(report['frames'],3)
            self.assertEqual(report['capture_gaps'],1);self.assertEqual(factory.call_count,2)
            operations=[json.loads(s) for s in (output/'operations.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertTrue(operations[1]['capture_reset'])
            manifest=json.loads((output/'matches/000001/manifest.json').read_text(encoding='utf-8'))
            self.assertTrue(manifest['capture_gaps'][0]['recovered']);self.assertFalse(manifest['complete_start_to_end'])
            reward_config=json.loads((output/'reward-config.json').read_text(encoding='utf-8'))
            _,replay=replay_agent(Path(temporary),binding,reward_config,Path(temporary)/'rewards-replayed.jsonl')
            self.assertEqual(replay['live_reward_rows_exact_match'],3)


if __name__=='__main__':unittest.main()
