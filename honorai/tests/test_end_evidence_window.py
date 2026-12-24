from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from hok_ai.bot_episode import EndEvidenceWindow,EndScreenDetector,EpisodeTracker
from hok_ai.bot_match import ROOT,run_agent
from test_bot_match import frame


class SimulatedWindow(EndEvidenceWindow):
    """Run the actual gate on a deterministic wall clock, without sleeping."""
    def __init__(self,*args,**kwargs):
        self.now=0
        super().__init__(*args,**kwargs)

    def observe(self,missing,now):
        self.now+=.5
        return super().observe(missing,self.now)

    def probe_due(self,now):return super().probe_due(self.now)
    def detected(self,result,now):return super().detected(result,self.now)
    def expired(self,now):return super().expired(self.now)
    def report(self,now):return super().report(self.now)


class EndEvidenceWindowTests(unittest.TestCase):
    def test_animation_may_arrive_after_the_old_six_frame_cutoff(self):
        gate=EndEvidenceWindow()
        for i in range(20):
            now=i*.5;gate.observe(True,now)
            if gate.probe_due(now):
                self.assertFalse(gate.detected(None,now))
            self.assertFalse(gate.expired(now))
        self.assertTrue(gate.probe_due(10))
        self.assertFalse(gate.detected('defeat',10))
        self.assertFalse(gate.probe_due(10.5))
        self.assertTrue(gate.probe_due(11))
        self.assertTrue(gate.detected('defeat',11))

    def test_unknown_timeout_and_recovered_clock_never_invent_a_result(self):
        gate=EndEvidenceWindow()
        gate.observe(True,0)
        self.assertFalse(gate.expired(29.99));self.assertTrue(gate.expired(30))
        self.assertFalse(gate.report(30)['missing_clock_is_outcome_evidence'])
        gate.detected('defeat',30)
        gate.observe(False,31)
        self.assertFalse(gate.expired(100));self.assertFalse(gate.probe_due(100))
        gate.observe(True,101)
        self.assertFalse(gate.detected('defeat',103))
        self.assertFalse(gate.detected(None,104))
        self.assertFalse(gate.detected('defeat',105))

    def test_mixed_result_screens_do_not_count_as_two_confirmations(self):
        gate=EndEvidenceWindow()
        self.assertFalse(gate.detected('defeat',1))
        self.assertFalse(gate.detected('victory',2))
        self.assertTrue(gate.detected('victory',3))
        tracker=EpisodeTracker();tracker.observe(frame(100))
        self.assertEqual(tracker.finish('visual_match_end','victory')['winner'],1)

    def test_timing_limits_reject_unbounded_or_excessive_polling(self):
        for kwargs in ({'timeout_s':float('inf')},{'timeout_s':3},{'timeout_s':121},
                {'probe_interval_s':.01},{'probe_interval_s':float('nan')}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):EndEvidenceWindow(**kwargs)

    def config(self,root):
        cfg=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        cfg.update(native_candidate=None,navigation=None,decision_hz=1000,journal_compression=None,
            wait_for_manual_restart=True,require_fresh_match_start=False,stop_file=str(root/'STOP_TEST'),
            recover_collector_disconnects=False)
        binding={'slot_id':'clash','role_id':0,'hero_id':166,'serial':'127.0.0.1:19999',
            'port':20000,'touch_profile':'standard1600'}
        return cfg,binding

    def run_sequence(self,temporary,unknown_count,results,*,probe_error=False):
        root=Path(temporary);cfg,binding=self.config(root)
        frames=[frame(100),frame(600)]
        for i in range(unknown_count):
            f=frame(1000+i);f.update(match_clock=None,match_clock_seconds=None)
            frames.append(f)
        index=0;stop=threading.Event()
        def pull(*args,**kwargs):
            nonlocal index
            f=deepcopy(frames[index]);index+=1
            if index==len(frames):stop.set()
            return f,[b'wire']*4
        with patch('hok_ai.bot_match.GameClient') as client,patch('hok_ai.bot_match.AdbTouch') as touch, \
                patch('hok_ai.bot_match.EndScreenDetector') as detector, \
                patch('hok_ai.bot_match.EndEvidenceWindow',SimulatedWindow):
            client.return_value.__enter__.return_value.pull_with_core.side_effect=pull
            touch.return_value.dispatch.return_value={'executed':False,'status':'noop'}
            touch.return_value.close.return_value=[]
            touch.return_value.route.return_value={'physical_display':'123'}
            if probe_error:touch.return_value.command.side_effect=TimeoutError('test screen timeout')
            else:touch.return_value.command.return_value=b'screen evidence'
            detector.return_value.classify.side_effect=[{'result':r,'score':1 if r else .2} for r in results]
            output=root/'capture'
            report=run_agent(cfg,binding,output,10,True,stop)
            operations=[json.loads(s) for s in (output/'operations.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertTrue(all(row['label']['operation']=='NOOP' for row in operations[2:]))
            self.assertEqual(report['status'],'completed');self.assertEqual(report['frames'],len(frames))
            manifests=[json.loads(p.read_text(encoding='utf-8')) for p in (output/'matches').glob('*/manifest.json')]
            self.assertEqual(len(manifests),1)
            return report,manifests[0],output

    def test_delayed_repeated_result_reaches_closed_index_and_terminal_reward(self):
        with tempfile.TemporaryDirectory() as temporary:
            report,manifest,output=self.run_sequence(temporary,16,[None,None,None,'defeat','defeat'])
            self.assertEqual(manifest['close_reason'],'visual_match_end')
            self.assertTrue(manifest['winner_verified']);self.assertEqual(manifest['episode']['winner'],2)
            self.assertTrue(manifest['outcome']['terminal']);self.assertTrue(manifest['outcome']['valid'])
            self.assertEqual(manifest['outcome']['reward'],-5)
            self.assertEqual(report['reward']['terminal_outcomes'],1)
            self.assertGreater(manifest['unknown_clock_frames'],6)
            self.assertFalse(manifest['complete_start_to_end'])
            rewards=[json.loads(s) for s in (output/'rewards.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual(sum(r['type']=='outcome' for r in rewards),1)

    def test_probe_timeout_does_not_stop_capture_or_label_an_unknown_match(self):
        with tempfile.TemporaryDirectory() as temporary:
            report,manifest,output=self.run_sequence(temporary,66,[],probe_error=True)
            self.assertEqual(manifest['close_reason'],'telemetry_unavailable')
            self.assertFalse(manifest['winner_verified']);self.assertIsNone(manifest['outcome'])
            self.assertEqual(report['reward']['terminal_outcomes'],0)
            self.assertTrue((output/'end-screen-probe-error.json').exists())

    def test_repeated_victory_reaches_index_and_positive_terminal_reward(self):
        with tempfile.TemporaryDirectory() as temporary:
            report,manifest,_=self.run_sequence(temporary,16,[None,None,None,'victory','victory'])
            self.assertTrue(manifest['winner_verified']);self.assertEqual(manifest['episode']['winner'],1)
            self.assertEqual(manifest['outcome']['reward'],5)
            self.assertEqual(report['reward']['terminal_outcomes'],1)

    def test_calibrated_variants_keep_existing_gameplay_and_animation_negatives_unknown(self):
        cfg=json.loads((ROOT/'configs/bot_role_end_evidence_training_20261020.json').read_text(encoding='utf-8'))['end_screen']
        detector=EndScreenDetector(ROOT/cfg['defeat_reference'],cfg['sha256'],
            variants=[(ROOT/v['path'],v['sha256']) for v in cfg['variants']],
            victory_variants=[(ROOT/v['path'],v['sha256']) for v in cfg['victory_variants']])
        for variant in cfg['variants']:
            self.assertEqual(detector.classify((ROOT/variant['path']).read_bytes())['result'],'defeat')
        self.assertIsNone(detector.classify((ROOT/'data/bot-ui/in-match-negative-1600x900.png').read_bytes())['result'])
        for path in (ROOT/'runs/bot-role-lossless-20261019').glob('*/unclassified-end-*.png'):
            self.assertIsNone(detector.classify(path.read_bytes())['result'])
        for variant in cfg['victory_variants']:
            self.assertEqual(detector.classify((ROOT/variant['path']).read_bytes())['result'],'victory')
        for path in (ROOT/'runs/end-evidence-handoff-20261020').glob('*-second.png'):
            self.assertEqual(detector.classify(path.read_bytes())['result'],'victory')


if __name__=='__main__':unittest.main()
