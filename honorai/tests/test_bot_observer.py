from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from test_bot_match import frame
from hok_ai.bot_observation import identity
from hok_ai.bot_observer import DemonstrationTracker, player_context, SLOTS
from hok_ai.bot_observer_training import (WINDOW,ObserverPolicy,make_windows,assign_splits,
    tensor_batch,losses,load_samples,train_once,add_motion_history)
from hok_ai.bot_storage import open_text
from hok_ai.bot_learning import OpponentLearner


def sample_frame(tick=100,cd=0):
    f=frame(tick);a=f['entities'][1]
    a['client_skills']=[{'core_slot':s,'config_id':16600+s*10,'cooldown_ms':cd if s==2 else 0,
        'is_cd_ready':cd==0 if s==2 else True,'level':1,'is_enabled':True,'is_unloaded':False,
        'target_object_id':1} for s in SLOTS]
    return f


def example_rows(n=170,match='fixture-only-match'):
    tracker=DemonstrationTracker();rows=[]
    for i in range(n+1):
        f=sample_frame(100+i*100,500 if i%20==1 else 0)
        f['entities'][1]['position_raw'][0]+=i*100
        samples,_=tracker.observe(f,{identity(f['entities'][1]):0})
        for r in samples:r.update(match_id=match,macro_proxy='approach_hero')
        rows.extend(samples)
    return rows


class ObserverTests(unittest.TestCase):
    def test_short_ticks_keep_original_context_despite_intermediate_role_and_position_changes(self):
        tracker=DemonstrationTracker();first=sample_frame(100);key=identity(first['entities'][1])
        tracker.observe(first,{key:0});original=deepcopy(tracker.previous[key])
        for tick in (100,133,166):
            transient=sample_frame(tick,500);transient['entities'][1]['position_raw'][0]+=9000
            self.assertEqual(tracker.observe(transient,{key:4}),([],[]))
            self.assertEqual(tracker.previous[key],original)
        final=sample_frame(232,500);final['entities'][1]['position_raw'][0]+=1000
        samples,_=tracker.observe(final,{key:0})
        self.assertEqual(samples[0]['from_tick_ms'],100)
        self.assertEqual(samples[0]['features'],original['features'])
        self.assertEqual(samples[0]['role_id'],0)
        self.assertEqual(samples[0]['direction_proxy'],8)

    def test_motion_history_excludes_current_label_and_resets_at_gap(self):
        rows=example_rows(4);rows[0]['direction_proxy']=3;rows[1]['direction_proxy']=12
        result=add_motion_history(rows)
        self.assertEqual(result[0]['motion_history'],[0.]*8)
        self.assertAlmostEqual(result[1]['motion_history'][0],float(np.cos(3*2*np.pi/16)))
        changed=deepcopy(rows);changed[1]['direction_proxy']=5
        self.assertEqual(add_motion_history(changed)[1]['motion_history'],result[1]['motion_history'])
        rows[2]['from_tick_ms']+=1
        self.assertEqual(add_motion_history(rows)[2]['motion_history'],[0.]*8)

    def test_66ms_native_ticks_accumulate_into_continuous_windows(self):
        tracker=DemonstrationTracker();rows=[]
        for i in range(60):
            f=sample_frame(100+i*66);samples,_=tracker.observe(f,{identity(f['entities'][1]):0})
            for r in samples:r.update(match_id='cadence-test',macro_proxy=None)
            rows.extend(samples)
        self.assertTrue(make_windows(rows))
        self.assertTrue(all(rows[i]['from_tick_ms']==rows[i-1]['to_tick_ms'] for i in range(1,len(rows))))

    def test_user_confirmed_teacher_role_is_labelled_and_not_forged_as_lane_evidence(self):
        learner=OpponentLearner(focus_role='clash');a=sample_frame();key=identity(a['entities'][1])
        learner.observe(a,declared_identity=key)
        b=sample_frame(300);b['entities'][1]['position_raw'][0]+=1000
        labels=learner.observe(b,declared_identity=key)
        self.assertTrue(labels);self.assertEqual(labels[0]['focus_selection_basis'],'user_confirmed_teacher_room_role')
        self.assertIsNone(learner.focus.assignment)
        with self.assertRaisesRegex(ValueError,'not present'):learner.observe(b,declared_identity=(999,1,166,2))

    def test_cd_proxy_preserves_raw_and_does_not_claim_a_hit(self):
        t=DemonstrationTracker();a=sample_frame();b=sample_frame(300,500)
        before=deepcopy(b);t.observe(a,{identity(a['entities'][1]):0})
        samples,events=t.observe(b,{identity(b['entities'][1]):0})
        self.assertEqual(b,before);self.assertEqual(len(samples),1)
        row=next(e for e in events if e['type']=='skill_cooldown_transition_proxy')
        self.assertFalse(row['game_acceptance_verified']);self.assertFalse(row['hit_verified'])
        self.assertEqual(row['core_slot'],2)
        self.assertFalse(samples[0]['skill_transition_known'][SLOTS.index(0)])
        self.assertFalse(samples[0]['skill_transition_known'][SLOTS.index(7)])

    def test_conflicting_cd_never_creates_positive_or_negative_label(self):
        a=sample_frame();b=sample_frame(300,500)
        a['entities'][1]['cooldown_source_quality']={'2':{'usable_for_decision_and_learning':False}}
        t=DemonstrationTracker();t.observe(a,{identity(a['entities'][1]):0})
        samples,events=t.observe(b,{identity(b['entities'][1]):0})
        self.assertFalse(samples[0]['skill_transition_known'][SLOTS.index(2)])
        self.assertFalse(events)

    def test_unknown_role_records_events_but_no_role_training_sample(self):
        t=DemonstrationTracker();t.observe(sample_frame(),{})
        samples,events=t.observe(sample_frame(300,500),{})
        self.assertEqual(samples,[]);self.assertTrue(events)

    def test_scope_tick_and_gap_boundaries_do_not_bridge(self):
        for change in ('session','tick_reset','gap'):
            with self.subTest(change=change):
                t=DemonstrationTracker();a=sample_frame(500);t.observe(a,{identity(a['entities'][1]):0})
                b=sample_frame(700,500)
                if change=='session':b['session_id']=2
                elif change=='tick_reset':b['match_clock']['logic_tick_ms']=100
                else:b['match_clock']['logic_tick_ms']=2500
                samples,events=t.observe(b,{identity(b['entities'][1]):0})
                self.assertEqual(samples,[]);self.assertEqual(events,[])

    def test_same_interval_skills_have_unknown_order(self):
        t=DemonstrationTracker();a=sample_frame();t.observe(a,{identity(a['entities'][1]):0})
        b=sample_frame(300,500)
        b['entities'][1]['client_skills'][SLOTS.index(1)].update(cooldown_ms=500,is_cd_ready=False)
        _,events=t.observe(b,{identity(b['entities'][1]):0})
        sequences=[e for e in events if e['type']=='skill_sequence_proxy']
        self.assertTrue(sequences);self.assertTrue(all(e['order_known'] is False for e in sequences))

    def test_player_tokens_have_explicit_missing_masks(self):
        f=sample_frame();tokens,mask=player_context(f,f['entities'][1])
        self.assertEqual(np.asarray(tokens).shape,(10,16));self.assertEqual(sum(mask),2)
        self.assertEqual(tokens[0][13],0) # unknown level
        self.assertEqual(tokens[9],[0]*16)

    def test_match_split_and_recurrent_history_are_separate_for_same_raw_scope(self):
        a=example_rows(20,'match-1');b=example_rows(20,'match-2')
        windows=make_windows(a+b)
        self.assertTrue(windows)
        for w in windows:self.assertEqual(len({(a+b)[i]['match_id'] for i in w}),1)
        registry=assign_splits(a+b,{})
        registry=assign_splits(example_rows(20,'match-3')+example_rows(20,'match-4'),registry)
        self.assertEqual(registry['match-3'],'validation');self.assertEqual(registry['match-4'],'test')
        self.assertEqual(registry['match-1'],'train')

    def test_masked_skill_heads_have_zero_supervision_gradient(self):
        rows=example_rows(20);w=make_windows(rows);batch=tensor_batch(rows,w,[0],torch.device('cpu'))
        outputs=(torch.randn(1,17,requires_grad=True),torch.randn(1,7,requires_grad=True),torch.randn(1,7,requires_grad=True))
        loss=losses(outputs,batch,torch.ones(7));loss.backward()
        self.assertEqual(float(outputs[1].grad[0,SLOTS.index(7)]),0.)
        self.assertEqual(float(outputs[1].grad[0,SLOTS.index(0)]),0.)

    def test_archive_validation_rejects_wrong_hero(self):
        row=example_rows(1)[0];row['hero_id']=175
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'demo.jsonl.zst'
            with open_text(path,'xt') as out:out.write(json.dumps(row)+'\n')
            with self.assertRaisesRegex(ValueError,'Role/hero'):load_samples(path)

    def test_cpu_training_smoke_warm_start_and_no_fake_holdout(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'source';out=root/'training'
            (source/'observer/matches').mkdir(parents=True);out.mkdir()
            path=source/'observer/demonstrations.jsonl.zst';rows=example_rows()
            with open_text(path,'xt') as stream:
                for r in rows:stream.write(json.dumps(r)+'\n')
            first=train_once(source,out,torch.device('cpu'),epochs=1)
            self.assertFalse(first['warm_started']);self.assertFalse(first['controls_device'])
            self.assertEqual(first['test']['status'],'no_independent_match_samples')
            self.assertEqual(train_once(source,out,torch.device('cpu'),epochs=1)['status'],'waiting_for_new_demonstrations')
            # Add an independent training match; preserve fixed partitions.
            more=example_rows(20,'fixture-only-match-2')
            path.unlink();path.with_name(path.name+'.index.jsonl').unlink()
            with open_text(path,'xt') as stream:
                for r in rows+more:stream.write(json.dumps(r)+'\n')
            second=train_once(source,out,torch.device('cpu'),epochs=1)
            self.assertTrue(second['warm_started']);self.assertEqual(second['batch'],2)


if __name__=='__main__':unittest.main()
