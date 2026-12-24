import json
from pathlib import Path
import time
import queue
import unittest
from unittest.mock import Mock,patch

from hok_ai.background_touch import AdbTouch
from hok_ai.persistent_touch import PersistentPointer

ROOT=Path(__file__).resolve().parents[1]


class PointerSequenceTests(unittest.TestCase):
    def setUp(self):
        self.pointer=PersistentPointer.__new__(PersistentPointer)
        self.pointer.held=False;self.pointer.point=None;self.events=[]
        def command(op,point=(0,0)):
            if op=='D':self.pointer.held=True
            if op in ('U','Q'):self.pointer.held=False
            event={'event':{'D':'DOWN','M':'MOVE','H':'NONE','U':'UP','Q':'UP'}[op],
                   'pointer_down':self.pointer.held}
            self.events.append(event);return event
        self.pointer.command=Mock(side_effect=command)
        self.pointer.process=Mock();self.pointer.process.poll.return_value=None

    def test_repeat_and_direction_change_hold_one_pointer(self):
        self.pointer.update((100,700),(180,700))
        self.pointer.update((100,700),(180,700))
        self.pointer.update((100,700),(100,620))
        self.assertEqual([e['event'] for e in self.events],['DOWN','MOVE','NONE','MOVE'])
        self.assertTrue(all(e['pointer_down'] for e in self.events))
        self.pointer.release()
        self.assertEqual(self.events[-1]['event'],'UP')
        self.assertFalse(self.pointer.held)

    def test_restarting_same_direction_always_moves_from_center(self):
        self.pointer.update((100,700),(180,700));self.pointer.release()
        self.pointer.update((100,700),(180,700))
        self.assertEqual([e['event'] for e in self.events],['DOWN','MOVE','UP','DOWN','MOVE'])

    def test_device_watchdog_stop_is_a_connection_failure(self):
        self.pointer.queue=queue.Queue();self.pointer.timeout=.01
        self.pointer.queue.put('STOP watchdog_or_eof pointer_down=0')
        with self.assertRaises(ConnectionError):self.pointer._response()
        self.assertFalse(self.pointer.held)

    def test_close_after_ack_timeout_does_not_write_closed_stdin(self):
        self.pointer.process.stdin.closed=True
        self.pointer.reader=Mock()
        self.pointer.close()
        self.pointer.command.assert_not_called()
        self.pointer.process.wait.assert_called_once_with(timeout=4)
        self.pointer.process.stdout.close.assert_called_once()


class ContinuousDispatchTests(unittest.TestCase):
    def setUp(self):
        cfg=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        self.touch=AdbTouch('adb','127.0.0.1:16416',cfg['touch_profiles']['standard1600'])
        self.label={'operation':'JOYSTICK','start':[.15,.796],'end':[.2,.796],
                    'deadline_host_ns':time.monotonic_ns()+5_000_000_000}
        self.route={'display':2,'physical_display':'123','width':1600,'height':900}
        self.pointer=Mock();self.pointer.process.poll.return_value=None
        self.pointer.update.return_value=[{'event':'MOVE','pointer_down':True}]
        self.pointer.release.return_value=[{'event':'UP','pointer_down':False}]
        self.pointer.close.return_value=[]

    def arm(self):
        self.touch.pointer=self.pointer;self.touch.pointer_route=self.route.copy()

    def test_repeated_moves_reuse_worker_and_never_swipe(self):
        with patch.object(self.touch,'route',return_value=self.route),patch.object(self.touch,'command') as command,\
             patch('hok_ai.background_touch.PersistentPointer',return_value=self.pointer) as factory:
            first=self.touch.dispatch(self.label,execute=True)
            self.label['end']=[.15,.7]
            second=self.touch.dispatch(self.label,execute=True)
        factory.assert_called_once();self.assertEqual(self.pointer.update.call_count,2)
        self.pointer.release.assert_not_called();self.pointer.close.assert_not_called();command.assert_not_called()
        self.assertTrue(first['continuous_hold']);self.assertTrue(second['executed'])

    def test_noop_and_expired_labels_release_immediately(self):
        self.arm()
        for label in ({'operation':'NOOP'},{**self.label,'deadline_host_ns':0}):
            result=self.touch.dispatch(label,execute=True)
            self.assertFalse(result['executed']);self.assertEqual(result['pointer_events'][0]['event'],'UP')
        self.assertEqual(self.pointer.release.call_count,2)

    def test_combat_gesture_releases_before_injecting(self):
        self.arm();order=[]
        self.pointer.release.side_effect=lambda:order.append('UP') or []
        with patch.object(self.touch,'route',return_value=self.route),\
             patch.object(self.touch,'command',side_effect=lambda *args:order.append('tap')):
            self.touch.dispatch({**self.label,'operation':'TAP'},execute=True)
        self.assertEqual(order,['UP','tap'])

    def test_route_failure_closes_pointer(self):
        self.arm()
        with patch.object(self.touch,'route',side_effect=ValueError('not game')),self.assertRaises(ValueError):
            self.touch.dispatch(self.label,execute=True)
        self.pointer.close.assert_called_once();self.assertIsNone(self.touch.pointer)

    def test_display_change_closes_old_worker(self):
        self.arm();new_pointer=Mock();new_pointer.update.return_value=[]
        with patch.object(self.touch,'route',return_value={**self.route,'display':3}),\
             patch('hok_ai.background_touch.PersistentPointer',return_value=new_pointer):
            self.touch.dispatch(self.label,execute=True)
        self.pointer.close.assert_called_once();new_pointer.update.assert_called_once()

    def test_expired_after_setup_never_presses(self):
        def startup(*args):
            self.label['deadline_host_ns']=0;return self.pointer
        with patch.object(self.touch,'route',return_value=self.route),\
             patch('hok_ai.background_touch.PersistentPointer',side_effect=startup):
            result=self.touch.dispatch(self.label,execute=True)
        self.assertFalse(result['executed']);self.pointer.update.assert_not_called()

    def test_dry_run_never_starts_worker(self):
        self.arm()
        with patch.object(self.touch,'route',return_value=self.route),patch('hok_ai.background_touch.PersistentPointer') as factory:
            self.assertFalse(self.touch.dispatch(self.label)['executed'])
        factory.assert_not_called();self.pointer.update.assert_not_called();self.pointer.release.assert_not_called()


if __name__=='__main__':unittest.main()
