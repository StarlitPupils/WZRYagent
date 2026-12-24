from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from unittest.mock import Mock
import json
import threading

from hok_ai.bot_consistency_audit import ConsistencyAuditor
from test_bot_match import frame


def result(status,seq,disagreements=None):
    return {'status':status,'sequence':seq,'errors':['broken wire'] if status=='error' else [],
            'unknown':['registry changed'] if status=='incomplete' else [],
            'independent_disagreements':disagreements or []}


class AuditRetryTests(unittest.TestCase):
    def test_scoped_resume_keeps_remaining_checkpoints_and_never_crosses_sessions(self):
        resume={'scope':[1,99],'completed':1,'match_number':2,'anchor':0,'last_checked':30000}
        with tempfile.TemporaryDirectory() as d:
            a=ConsistencyAuditor(d,'farm',{'enabled':True,'resume_by_slot':{'farm':resume}})
            with patch('hok_ai.bot_consistency_audit.verify_bundle',return_value=result('passed',100)):
                self.assertIsNone(a.check(frame(100000),[],active=True))
                self.assertEqual(a.completed,1);self.assertEqual(a.match_number,2)
                self.assertEqual(a.check(frame(180000),[b'a']*4,active=True)['status'],'passed')
                self.assertEqual(a.completed,2)
            other=ConsistencyAuditor(Path(d)/'other','farm',{'enabled':True,'resume_by_slot':{'farm':resume}})
            f=frame(100000);f['session_id']=2
            self.assertIsNone(other.check(f,[],active=True));self.assertEqual(other.completed,0)

    def test_unverified_audit_frame_cannot_drive_or_train(self):
        from hok_ai.bot_match import ROOT,run_agent
        c=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        c.update(native_candidate=None,navigation=None,end_screen=None,decision_hz=1000)
        b={'slot_id':'clash','role_id':0,'hero_id':166,'serial':'127.0.0.1:19999','port':20000,'touch_profile':'standard1600'}
        stop=threading.Event();touch=Mock();touch.close.return_value=[]
        def dispatch(label,**kwargs):
            self.assertEqual(label['operation'],'NOOP');self.assertEqual(label['reason'],'capture_consistency_audit_unverified')
            stop.set();return {'executed':False,'status':'noop'}
        touch.dispatch.side_effect=dispatch
        with tempfile.TemporaryDirectory() as d,patch('hok_ai.bot_match.GameClient') as client,patch('hok_ai.bot_match.AdbTouch',return_value=touch),patch('hok_ai.bot_match.BotPolicy.decide',side_effect=AssertionError('Unverified frame reached policy')),patch('hok_ai.bot_match.ConsistencyAuditor.check',return_value={'status':'pending_retry','errors':[],'unknown':['registry changed'],'evidence_directory':d}):
            c['stop_file']=str(Path(d)/'STOP_TEST');client.return_value.__enter__.return_value.pull_with_core.return_value=(frame(30000),[b'raw']*4)
            r=run_agent(c,b,Path(d)/'agent',5,True,stop)
            self.assertEqual(r['status'],'completed');self.assertEqual(r['input_dispatches'],0);self.assertEqual(r['learning_updates'],0)

    def test_transient_registry_failure_retries_without_losing_first_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            notices=[];a=ConsistencyAuditor(d,'farm',{'enabled':True},notices.append)
            with patch('hok_ai.bot_consistency_audit.verify_bundle',side_effect=[result('incomplete',1),result('passed',2)]):
                first=a.check(frame(30000),[b'original']*4,active=True)
                self.assertEqual(first['status'],'pending_retry');self.assertEqual(notices,[])
                second=a.check(frame(30500),[b'fresh']*4,active=True)
            self.assertEqual(second['status'],'passed');self.assertEqual(second['attempts'],2)
            p=Path(second['evidence_directory']);self.assertEqual((p/'frame.hks').read_bytes(),b'original')
            self.assertEqual((p/'confirmation-frame.hks').read_bytes(),b'fresh')
            self.assertEqual(a.completed,1);self.assertEqual(notices,[])

    def test_missing_confirmation_does_not_erase_persistent_cooldown_conflict(self):
        conflict={'identity':[8,9,175,1],'core_slot':2,'original_ms':0,'client_ms':9000}
        with tempfile.TemporaryDirectory() as d:
            notices=[];a=ConsistencyAuditor(d,'farm',{'enabled':True},notices.append)
            samples=[result('incomplete',1,[conflict]),result('incomplete',2),result('incomplete',3,[conflict])]
            with patch('hok_ai.bot_consistency_audit.verify_bundle',side_effect=samples):
                a.check(frame(30000),[b'a']*4,active=True)
                middle=a.check(frame(30500),[b'b']*4,active=True)
                self.assertEqual(middle['status'],'pending_retry')
                last=a.check(frame(31000),[b'c']*4,active=True)
            self.assertEqual(last['status'],'error');self.assertEqual(len(notices),1)
            self.assertEqual(last['persistent_disagreements'],[conflict])

    def test_persistent_unreadable_data_remains_incomplete_and_alerts_once(self):
        with tempfile.TemporaryDirectory() as d:
            notices=[];a=ConsistencyAuditor(d,'farm',{'enabled':True},notices.append)
            with patch('hok_ai.bot_consistency_audit.verify_bundle',side_effect=[result('incomplete',i) for i in range(4)]):
                reports=[a.check(frame(30000+i*500),[bytes([i])]*4,active=True) for i in range(4)]
            self.assertEqual(reports[-1]['status'],'incomplete');self.assertEqual(len(notices),1)
            self.assertEqual(a.completed,1);self.assertIsNone(a.pending)
            self.assertTrue((Path(reports[-1]['evidence_directory'])/'retry-4-frame.hks').is_file())

    def test_corrupt_retry_is_immediate_error_and_configuration_is_bounded(self):
        with tempfile.TemporaryDirectory() as d:
            notices=[];a=ConsistencyAuditor(d,'farm',{'enabled':True},notices.append)
            with patch('hok_ai.bot_consistency_audit.verify_bundle',side_effect=[result('incomplete',1),result('error',2)]):
                a.check(frame(30000),[b'a']*4,active=True)
                self.assertEqual(a.check(frame(30500),[b'b']*4,active=True)['status'],'error')
            self.assertEqual(len(notices),1)
            for setting in ({'maximum_attempts':0},{'maximum_attempts':20},{'retry_window_ms':-1}):
                with self.assertRaises(ValueError):ConsistencyAuditor(d,'farm',setting)


if __name__=='__main__':unittest.main()
