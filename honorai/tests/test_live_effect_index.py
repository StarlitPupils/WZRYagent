from copy import deepcopy
import unittest
from unittest.mock import patch
from hok_ai.bot_skill_effects import SkillEffectTracker,SkillEffectIndex,enrich_samples
from hok_ai.live_motion_inputs import LiveMotionInputs,window_payload
from hok_ai.bot_observation import identity
from hok_ai.motion_protocol import PackedInput
import numpy as np
from test_bot_match import frame
import test_live_motion_trial as fixtures


def effect_frame(tick,instance=None):
    f=frame(tick);f['entities'][1]['client_skills']=[dict(core_slot=2,config_id=16620)]
    f['entities'][0]['client_buffs']=[] if instance is None else [dict(instance_id=instance,config_id=166200,
        source_skill_id=16620,originator_object_id=2,skill_slot_raw=2,ui_start_time_raw=tick)]
    return f


class LiveEffectIndexTests(unittest.TestCase):
    def test_expiry_refresh_restore_and_clock_boundaries_keep_exact_state(self):
        tracker=SkillEffectTracker();expected={}
        for i in range(75):
            tick=100+i*1000;instance=1 if i in (0,5,15,52,74) else (i if i%4==0 else None)
            f=effect_frame(tick,instance);expected={k:v for k,v in expected.items() if 0<=tick-v<=30000}
            if instance is not None:expected[(1,1,166,1,instance,166200,16620,2)]=tick
            tracker.observe(f,'m');self.assertEqual(tracker.seen,expected)
            if i in (16,32,55):tracker=SkillEffectTracker(tracker.state())
        paused=effect_frame(75100);paused['match_clock']['paused']=True;tracker.observe(paused,'m')
        self.assertEqual(tracker.seen,{});self.assertIsNone(tracker._next_expiry)
        self.assertEqual(tracker.observe(effect_frame(76000,8),'m'),[])
        self.assertEqual(tracker.observe(effect_frame(100,9),'m2'),[])

    def test_expiration_retains_exact_30000ms_boundary(self):
        tracker=SkillEffectTracker();tracker.observe(effect_frame(100,7),'m')
        for tick in range(1100,30101,1000):tracker.observe(effect_frame(tick),'m')
        self.assertEqual(len(tracker.seen),1)
        tracker.observe(effect_frame(30101),'m');self.assertEqual(tracker.seen,{})

    def test_duplicate_source_or_skill_still_blocks_attribution(self):
        for ambiguous in ('source','skill'):
            tracker=SkillEffectTracker();tracker.observe(effect_frame(100),'m');f=effect_frame(232,9)
            if ambiguous=='source':
                other=deepcopy(f['entities'][1]);other['managed_core_sequence']+=1;f['entities'].append(other)
            else:f['entities'][1]['client_skills']*=2
            self.assertEqual(tracker.observe(f,'m'),[],ambiguous)
            self.assertEqual(tracker.seen,{},ambiguous)

    def test_buff_slot_equivalence_preserves_source_slot_type_and_event_identity(self):
        regular=SkillEffectTracker();alternative=SkillEffectTracker()
        regular.observe(effect_frame(100),'m');alternative.observe(effect_frame(100),'m')
        f=effect_frame(232,1);other=deepcopy(f);other['entities'][0]['client_buffs'][0]['skill_slot_raw']=2.0
        self.assertEqual(regular.observe(f,'m'),alternative.observe(other,'m'))

    def test_index_retains_stable_tie_order_and_excludes_future_from_history(self):
        def event(tick,actor,slot):
            return dict(match_id='m',actor_identity=[actor,1,166,2],camp=2,core_slot=slot,first_observed_tick_ms=tick)
        events=[event(500,2,1),event(100,2,2),event(100,3,3),event(500,3,2),event(900,2,3)]
        rows=[dict(match_id='m',actor_identity=[2,1,166,2],from_tick_ms=tick,to_tick_ms=tick+132) for tick in (100,500,768)]
        from hok_ai.bot_skill_effects import enrich_samples
        self.assertEqual(enrich_samples(rows,events),enrich_samples(rows,(),index=SkillEffectIndex(events)))
        self.assertEqual(enrich_samples(rows,events)[1]['effect_history'][:3],[0.,1.,0.])

    def test_live_index_is_reused_only_within_the_current_frame(self):
        advice,f=fixtures.history();h=advice.inputs;target=f['entities'][1]
        with patch('hok_ai.live_motion_inputs.SkillEffectIndex',wraps=SkillEffectIndex) as build:
            first=h.query(target);second=h.query(target);self.assertEqual(first,second);self.assertEqual(build.call_count,1)
            newer=deepcopy(f);newer['sequence']+=132;newer['match_clock']['logic_tick_ms']+=132
            h.update(newer,dict(status='identified_proxy',actor_identity=list(identity(target))))
            self.assertIsNone(h.effect_index);self.assertIsNotNone(h.query(newer['entities'][1]));self.assertEqual(build.call_count,2)

    def test_binary64_cache_is_immutable_and_packed_query_preserves_every_model_byte(self):
        advice,f=fixtures.history();h=advice.inputs;target=f['entities'][1]
        row=list(h.rows)[-1]
        for field in ('features','players'):
            self.assertEqual(row[field].dtype,np.float64);self.assertFalse(row[field].flags.writeable)
        plain=h.query(target);packed=h.query(target,packed=True)
        self.assertIsInstance(packed,PackedInput);self.assertEqual(packed.data,PackedInput.pack(plain).data)

if __name__=='__main__':unittest.main()
