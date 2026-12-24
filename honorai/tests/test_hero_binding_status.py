from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from hok_ai.bot_match import ROOT,hero_binding_status,live_control_status,run_agent
from test_bot_match import frame


class HeroBindingStatusTests(unittest.TestCase):
    def test_mismatch_is_visible_and_start_gate_remains_distinct(self):
        binding={'hero_id':175};status=hero_binding_status(frame(),binding)
        self.assertEqual(status,{'expected_hero_id':175,'observed_hero_id':166,'status':'mismatched'})
        self.assertEqual(live_control_status(True,False,status),'waiting_for_matching_hero')
        self.assertEqual(live_control_status(False,False,status),'armed_waiting_for_match')
        self.assertEqual(live_control_status(True,True,status),'waiting_for_manual_restart')
        f=frame();f['entities'][0]['relation_to_self']='ally'
        self.assertEqual(hero_binding_status(f,binding)['status'],'unknown')

    def test_wrong_hero_cannot_train_but_full_match_index_is_retained(self):
        config=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        config.update(native_candidate=None,navigation=None,end_screen=None,decision_hz=1000)
        binding=deepcopy(config['agents'][0]);binding.update(hero_id=175)
        binding.pop('model',None);binding.pop('utility_model',None)
        stop=threading.Event();n=0
        def pull(*args,**kwargs):
            nonlocal n
            f=frame(100+n*500);f['entities'][1]['position_raw'][0]+=n*100;n+=1
            if n==20:stop.set()
            return f,[b'raw']*4
        with tempfile.TemporaryDirectory() as tmp,patch('hok_ai.bot_match.GameClient') as client,patch('hok_ai.bot_match.AdbTouch') as touch:
            output=Path(tmp)/'agent';config['stop_file']=str(Path(tmp)/'STOP_TEST')
            client.return_value.__enter__.return_value.pull_with_core.side_effect=pull
            touch.return_value.dispatch.side_effect=lambda label,**kw:{'executed':False}
            touch.return_value.close.return_value=[]
            report=run_agent(config,binding,output,10,True,stop)
            self.assertEqual(report['status'],'completed');self.assertEqual(report['learning_updates'],0)
            self.assertEqual(report['input_dispatches'],0)
            alert=json.loads((output/'hero-binding-alert.json').read_text(encoding='utf-8'))
            self.assertTrue(alert['role_learning_blocked'])
            manifest=json.loads((output/'matches/000001/manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest['records'],20)


if __name__=='__main__':unittest.main()
