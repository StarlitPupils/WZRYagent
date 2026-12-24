import base64
from copy import deepcopy
import io
import json
import time
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from hok_ai.background_touch import AdbTouch,input_start_timing
from hok_ai.persistent_touch import PersistentPointer
from hok_ai.bot_recording import FrameEvidence
from hok_ai.training_resources import training_budget
from test_bot_match import ROOT

ROUTING=b"FocusedDisplayId: 3\n displayId=3, name='com.tencent.tmgp.sgame/SGameActivity'\nViewport INTERNAL: displayId=3, uniqueId=local:123, port=2, logicalFrame=[0, 0, 1600, 900]\n"


class PersistentProtocolTests(unittest.TestCase):
    def test_diagnostic_tail_does_not_discard_returned_input_events(self):
        import collections
        p=self.pointer();p.held=False;p.trace=collections.deque(maxlen=256)
        p._response=Mock(side_effect=lambda:f'OK {p.seq} 0 PROBE')
        journal=[]
        for _ in range(1000):journal.append(p.probe())
        self.assertEqual(len(p.trace),256);self.assertEqual(len(journal),1000)
        self.assertEqual([e['sequence'] for e in journal],list(range(1,1001)))
        self.assertEqual(p.trace[0]['sequence'],745)

    def test_identical_helper_deployment_is_reused_per_device_and_digest(self):
        with patch.object(PersistentPointer,'_deployed',set()),patch('hok_ai.persistent_touch.subprocess.run',return_value=SimpleNamespace(returncode=0)) as run:
            first=PersistentPointer.prepare_script('adb','127.0.0.1:16416')
            self.assertEqual(PersistentPointer.prepare_script('adb','127.0.0.1:16416'),first)
            self.assertEqual(run.call_count,1)
            PersistentPointer.prepare_script('adb','127.0.0.1:16512');self.assertEqual(run.call_count,2)

    def test_idle_preparation_only_deploys_helper_and_never_presses(self):
        cfg=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        touch=AdbTouch('adb','127.0.0.1:16416',cfg['touch_profiles']['standard1600'])
        with patch.object(PersistentPointer,'prepare_script') as deploy,patch.object(touch,'command') as command:
            touch.prepare_idle();touch.prepare_idle();deploy.assert_called_once();command.assert_not_called()
            self.assertIsNone(touch.pointer)

    def pointer(self):
        p=PersistentPointer.__new__(PersistentPointer);p.seq=0;p.held=True;p.point=(20,30);p.trace=[]
        p.process=Mock();p.process.stdin.closed=False;return p

    def test_route_has_sequence_and_preserves_full_game_proof(self):
        p=self.pointer();p._response=Mock(return_value='ROUTE 1 '+base64.b64encode(ROUTING).decode())
        self.assertEqual(p.route_input_dump(),ROUTING);self.assertTrue(p.held)
        p.process.stdin.write.assert_called_once_with(b'R 1 0 0\n')

    def test_corrupt_or_wrong_sequence_route_is_rejected(self):
        for response in ('ROUTE 2 eA==','ROUTE 1 !!!','OK 1 1 NONE'):
            p=self.pointer();p._response=Mock(return_value=response)
            with self.assertRaises(RuntimeError):p.route_input_dump()
            p.process.stdin.close.assert_called_once()

    def test_gesture_ack_releases_and_resets_same_direction_state(self):
        p=self.pointer();p._response=Mock(return_value='OK 1 0 SWIPE')
        r=p.gesture('DRAG',(100,200),(150,230),120)
        self.assertTrue(r['released_before_gesture']);self.assertFalse(p.held);self.assertIsNone(p.point)
        p.process.stdin.write.assert_called_once_with(b'S 1 100 200 150 230 120\n')

    def test_uncertain_gesture_is_not_retried(self):
        p=self.pointer();p._response=Mock(side_effect=TimeoutError('ack uncertain'))
        with self.assertRaises(TimeoutError):p.gesture('TAP',(10,20),(10,20),0)
        self.assertEqual(p.process.stdin.write.call_count,1)

    def test_guest_start_notification_is_separate_from_completion(self):
        p=self.pointer();p.response_received_ns=123456
        p._response=Mock(side_effect=['BEGIN 1 SWIPE','OK 1 0 SWIPE'])
        r=p.gesture('DRAG',(10,20),(30,40),400)
        self.assertEqual(r['input_start_ack_host_ns'],123456)
        self.assertFalse(r['actual_motion_event_start_verified'])
        self.assertEqual(p._response.call_count,2)
        p.process.stdin.write.assert_called_once_with(b'S 1 10 20 30 40 400\n')

    def test_wrong_start_sequence_or_event_blocks_without_retry(self):
        for value in ('BEGIN 2 SWIPE','BEGIN 1 TAP','BEGIN 1','BEGIN 1 SWIPE extra'):
            p=self.pointer();p._response=Mock(return_value=value)
            with self.assertRaises(RuntimeError):p.gesture('DRAG',(10,20),(30,40),400)
            self.assertEqual(p.process.stdin.write.call_count,1)

    def test_duplicate_start_notification_is_not_a_success(self):
        p=self.pointer();p._response=Mock(side_effect=['BEGIN 1 SWIPE','BEGIN 1 SWIPE'])
        with self.assertRaises(RuntimeError):p.gesture('DRAG',(10,20),(30,40),400)

    def test_move_notification_and_held_noop_have_different_evidence(self):
        p=self.pointer();p._response=Mock(side_effect=['BEGIN 1 MOVE','OK 1 1 MOVE','OK 2 1 NONE'])
        self.assertIn('input_start_ack_host_ns',p.command('M',(10,20)))
        self.assertNotIn('input_start_ack_host_ns',p.command('H',(10,20)))

    def test_movement_start_uses_directional_move_not_earlier_center_down(self):
        events=[{'event':'DOWN','input_start_ack_host_ns':10},{'event':'MOVE','input_start_ack_host_ns':40}]
        self.assertEqual(input_start_timing(events)['input_start_ack_host_ns'],40)
        self.assertIsNone(input_start_timing([{'event':'NONE'}])['input_start_ack_host_ns'])

    def test_invalid_duration_never_reaches_worker(self):
        p=self.pointer()
        with self.assertRaises(ValueError):p.gesture('DRAG',(10,20),(30,40),701)
        p.process.stdin.write.assert_not_called()


class WarmDispatchTests(unittest.TestCase):
    def setUp(self):
        cfg=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        self.profile=deepcopy(cfg['touch_profiles']['standard1600'])
        self.profile.update(persistent_gestures=True,persistent_route_probe=True,calibrated=True)
        self.touch=AdbTouch('adb','127.0.0.1:16512',self.profile)
        self.pointer=Mock();self.pointer.process.poll.return_value=None;self.pointer.route_input_dump.return_value=ROUTING
        self.pointer.gesture.return_value={'event':'SWIPE','pointer_down':False,'released_before_gesture':True}
        self.touch.pointer=self.pointer;self.touch.pointer_route={'display':3,'physical_display':'123','width':1600,'height':900}
        self.label={'operation':'DRAG','start':[.8,.7],'end':[.82,.68],'duration_ms':250,
                    'deadline_host_ns':time.monotonic_ns()+1000000000}

    def test_warm_gesture_uses_existing_connection_and_full_route_check(self):
        with patch.object(self.touch,'command') as command:
            r=self.touch.dispatch(self.label,execute=True)
        self.pointer.route_input_dump.assert_called_once();self.pointer.gesture.assert_called_once()
        command.assert_not_called();self.assertEqual(r['transport'],'persistent_adb_shell')
        self.assertFalse(r['game_acceptance_verified']);self.assertEqual(r['timing_ms']['configured_gesture'],250)

    def test_other_app_still_blocks_and_closes_pointer(self):
        self.pointer.route_input_dump.return_value=ROUTING.replace(b'sgame',b'other')
        with self.assertRaises(ValueError):self.touch.dispatch(self.label,execute=True)
        self.pointer.gesture.assert_not_called();self.pointer.close.assert_called_once()

    def test_expired_label_never_queries_route_or_sends_gesture(self):
        self.label['deadline_host_ns']=0
        r=self.touch.dispatch(self.label,execute=True)
        self.assertFalse(r['executed']);self.pointer.route_input_dump.assert_not_called();self.pointer.gesture.assert_not_called()

    def test_dry_run_never_injects_gesture(self):
        r=self.touch.dispatch(self.label,execute=False)
        self.assertFalse(r['executed']);self.pointer.gesture.assert_not_called()


class DeferredEvidenceTests(unittest.TestCase):
    def test_recording_moves_after_body_without_dropping_any_fields_or_wire(self):
        frames=io.StringIO();wires=[io.BytesIO() for i in range(4)];raws=[b'hks',b'hke',b'hkv',b'hkm']
        f={'sequence':1,'unknown_field':{'whole':[None,'未解析',1]}}
        with FrameEvidence(frames,wires,f,raws):
            self.assertEqual(frames.getvalue(),'');self.assertTrue(all(s.getvalue()==b'' for s in wires))
        self.assertEqual(json.loads(frames.getvalue()),f);self.assertEqual([s.getvalue() for s in wires],raws)

    def test_policy_or_input_exception_still_keeps_full_evidence(self):
        frames=io.StringIO();wires=[io.BytesIO() for i in range(4)]
        with self.assertRaisesRegex(RuntimeError,'input failed'):
            with FrameEvidence(frames,wires,{'sequence':9},[b'a']*4):raise RuntimeError('input failed')
        self.assertEqual(json.loads(frames.getvalue()),{'sequence':9});self.assertEqual([s.getvalue() for s in wires],[b'a']*4)

    def test_historical_tail_guard_follows_active_emulator_after_handoff(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);old=root/'old';active=root/'active';old.mkdir();(active/'roam').mkdir(parents=True)
            (active/'roam/emulator-health.json').write_text(json.dumps({'unix_s':100,'suspected_hang':True}))
            pointer=root/'.runtime/pointer.json';pointer.parent.mkdir();pointer.write_text(json.dumps({'control':{'source':str(active)}}))
            with patch('hok_ai.training_resources.ACTIVE_RUNTIME_POINTER',pointer), \
                    patch('hok_ai.training_resources.time.time',return_value=101), \
                    patch('psutil.virtual_memory',return_value=SimpleNamespace(available=8*1024**3)):
                r=training_budget(old,SimpleNamespace(type='cpu'))
            self.assertFalse(r['ready']);self.assertIn('recent_emulator_progress_failure',r['reasons'])


if __name__=='__main__':unittest.main()
