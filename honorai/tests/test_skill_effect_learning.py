from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch,Mock
import torch

from test_bot_match import frame
from test_bot_observer import example_rows
from hok_ai.bot_skill_effects import SkillEffectTracker,enrich_samples,update_evidence
from hok_ai.bot_storage import open_binary
from hok_ai.learning_metrics import decode_frame
from hok_ai.bot_observer_training import losses,tensor_batch,make_windows
from hok_ai.observer_control import ZhongKuiControl


def effects_frame(tick,instance=None,source=2,skill=16620,slot=2):
    f=frame(tick);f['entities'][1]['client_skills']=[{'config_id':16620,'core_slot':2}]
    f['entities'][0]['client_buffs']=[] if instance is None else [{'instance_id':instance,'config_id':166200,
        'source_skill_id':skill,'originator_object_id':source,'skill_slot_raw':slot,'ui_start_time_raw':tick}]
    return f


class SkillEffectLearningTests(unittest.TestCase):
    def test_archive_extraction_preserves_events_and_resumes_without_duplicates(self):
        for spectator in (False,True):
            with self.subTest(spectator=spectator),tempfile.TemporaryDirectory() as tmp:
                source=Path(tmp)/'source';output=Path(tmp)/'output';output.mkdir()
                folder=source/'observer/matches/000001';folder.mkdir(parents=True)
                frames=[effects_frame(100,1),effects_frame(200,2),effects_frame(300,3)]
                for f in frames:
                    f['self_id']=2**64-17
                    if spectator:f['spectator_observation']={'analysis_clock':dict(f['match_clock'])}
                reference=SkillEffectTracker();expected=[]
                for f in frames:expected+=reference.observe(decode_frame(json.dumps(f)),'m')
                index=[]
                with open_binary(source/'observer/observations.jsonl.zst','xb') as archive:
                    for number,f in enumerate(frames):
                        begin=archive.tell();archive.write((json.dumps(f)+'\n').encode());archive.flush()
                        index.append({'run_row':number,'source_sequence':f['sequence'],
                            'offsets':{'observations':[begin,archive.tell()]}})
                    (folder/'index.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in index),encoding='utf-8')
                    manifest=folder/'manifest.json'
                    manifest.write_text(json.dumps({'observer_match_id':'m','records':2}),encoding='utf-8')
                    first=update_evidence(source,output);self.assertEqual(first,expected[:1])
                    manifest.write_text(json.dumps({'observer_match_id':'m','records':3}),encoding='utf-8')
                    self.assertEqual(update_evidence(source,output),expected)
                    self.assertEqual(update_evidence(source,output),expected)
                state=json.loads((output/'skill-effect-state.json').read_text(encoding='utf-8'))
                self.assertEqual(state['last_run_row'],2)
                self.assertEqual(state['self_identities'],{} if spectator else {'m':[[1,1,166,1]]})
                progress=json.loads((output/'evidence-extraction-progress.json').read_text(encoding='utf-8'))
                self.assertEqual(progress['processed_frames'],1);self.assertEqual(progress['status'],'completed')
                self.assertFalse(progress['raw_archives_changed'])

    def test_fast_archive_decoder_preserves_unsigned_identity_and_unknown_values(self):
        f=effects_frame(100,1);f.update(self_id=2**64-1,unknown=None,precise_float=1.0000000000000002)
        self.assertEqual(decode_frame(json.dumps(f).encode()),f)

    def test_source_slot_identity_and_new_instance_required(self):
        tracker=SkillEffectTracker();self.assertEqual(tracker.observe(effects_frame(100,1),'m'),[])
        self.assertEqual(tracker.observe(effects_frame(200,1),'m'),[])
        found=tracker.observe(effects_frame(300,2),'m')
        self.assertEqual(len(found),1);self.assertEqual(found[0]['core_slot'],2)
        self.assertFalse(found[0]['cast_verified']);self.assertFalse(found[0]['hit_verified'])
        self.assertEqual(tracker.observe(effects_frame(400,3,source=999),'m'),[])
        self.assertEqual(tracker.observe(effects_frame(500,4,skill=16630),'m'),[])
        self.assertEqual(tracker.observe(effects_frame(600,5,slot=16),'m'),[])

    def test_reset_and_missing_history_are_not_new_casts(self):
        t=SkillEffectTracker();t.observe(effects_frame(100,1),'m')
        self.assertEqual(t.observe(effects_frame(100,2),'new-match'),[])
        self.assertEqual(t.observe(effects_frame(3000,3),'new-match'),[])

    def test_effect_history_has_no_same_tick_or_future_leakage(self):
        row=example_rows(1)[0];row['match_id']='m';key=row['actor_identity']
        events=[{'match_id':'m','actor_identity':key,'camp':2,'core_slot':2,
                 'first_observed_tick_ms':row['from_tick_ms']}]
        result=enrich_samples([row],events)[0]
        self.assertEqual(result['effect_history'],[0.]*8)
        events[0]['first_observed_tick_ms']=row['to_tick_ms']
        result=enrich_samples([row],events)[0]
        self.assertEqual(result['effect_history'],[0.]*8);self.assertEqual(result['effect_slot_counts'],[0.,1.,0.])

    def test_negative_only_cd_head_has_zero_training_gradient(self):
        rows=example_rows(20);windows=make_windows(rows);b=tensor_batch(rows,windows,[0],torch.device('cpu'))
        outputs=(torch.randn(1,17,requires_grad=True),torch.randn(1,7,requires_grad=True),
                 torch.randn(1,7,requires_grad=True),torch.randn(1,3,requires_grad=True))
        losses(outputs,b,torch.ones(7),torch.zeros(7,dtype=torch.bool)).backward()
        self.assertEqual(float(outputs[1].grad.abs().sum()),0)

    def control(self,temporary,touch):
        config={'execute_control':True,'observer_binding':{'hero_id':175,'role_id':4,'serial':'127.0.0.1:16416','touch_profile':'p'},
                'touch_profiles':{'p':{}},'adb':'mock-adb','stop_file':str(Path(temporary)/'STOP')}
        with patch('hok_ai.observer_control.AdbTouch',return_value=touch):return ZhongKuiControl(config)

    def test_only_zhongkui_in_allowed_match_can_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            touch=Mock();touch.close.return_value=[];touch.dispatch.return_value={'executed':True,'status':'joystick_held'}
            c=self.control(tmp,touch);f=frame()
            self.assertEqual(c.step(f,True)['status'],'waiting_for_zhongkui');touch.dispatch.assert_not_called()
            f['entities'][0]['presentation_config_id']=175;c.policy=Mock();c.policy.decide.return_value={'action':'MOVE'}
            c.step(f,False);touch.dispatch.assert_not_called()
            self.assertTrue(c.step(f,True)['executed']);self.assertEqual(c.dispatches,1)
            Path(tmp,'STOP').write_text('stop');self.assertEqual(c.step(f,True)['status'],'stop_requested')
            self.assertEqual(touch.dispatch.call_count,1)

    def test_uncertain_input_failure_blocks_future_dispatch_without_stopping_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            touch=Mock();touch.close.return_value=[];touch.dispatch.side_effect=TimeoutError('ack timeout')
            c=self.control(tmp,touch);f=frame();f['entities'][0]['presentation_config_id']=175;c.policy=Mock()
            self.assertEqual(c.step(f,True)['status'],'input_transport_failure');self.assertTrue(c.blocked)
            c.step(f,True);self.assertEqual(touch.dispatch.call_count,1)


if __name__=='__main__':unittest.main()
