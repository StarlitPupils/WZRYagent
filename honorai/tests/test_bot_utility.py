from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from hok_ai.bot_utility import UtilityLearner,UtilityControl,slot,ready
from hok_ai.bot_reward import ACTIONS
from hok_ai.bot_reward_training import NativeActorValue,NativeShadow
from hok_ai.bot_observation import FEATURE_SCHEMA
from test_bot_match import frame

ROOT=Path(__file__).resolve().parents[1]


def sample(tick=100):
    f=frame(tick)
    for e in f['entities']:
        e['client_control'].update(is_in_battle=False,behavior_mode_raw=0)
        e['client_skills']=[{'core_slot':s,'config_id':c,'cooldown_ms':0,'is_cd_ready':True,
            'is_enabled':True,'can_operate':True,'is_unloaded':False,'level':1}
            for s,c in ((5,90003),(6,80103),(7,90005))]
    return f


class UtilityEventTests(unittest.TestCase):
    def test_both_camps_cooldown_events_train_real_parameters(self):
        model=UtilityLearner();before=sample();model.observe(before)
        after=sample(600);after['entities'][0]['client_skills'][0].update(cooldown_ms=59000,is_cd_ready=False)
        after['entities'][1]['client_skills'][1].update(cooldown_ms=119000,is_cd_ready=False)
        rows=model.observe(after)
        self.assertEqual({(r['camp'],r['action']) for r in rows},{(1,'RECOVER'),(2,'SUMMONER')})
        self.assertFalse(np.array_equal(model.weights,np.zeros((3,40))))
        self.assertFalse(any(r['actual_input_observed'] for r in rows))
        self.assertEqual(model.positives.tolist(),[1,0,1])
        self.assertEqual(model.opponent_positives.tolist(),[0,0,1])

    def test_duplicate_tick_and_config_swap_do_not_create_casts(self):
        model=UtilityLearner();model.observe(sample());after=sample()
        after['entities'][1]['client_skills'][1].update(cooldown_ms=100000,is_cd_ready=False)
        self.assertEqual(model.observe(after),[])
        after=sample(600);after['entities'][1]['client_skills'][1].update(config_id=80115,cooldown_ms=100000,is_cd_ready=False)
        self.assertEqual(model.observe(after),[])

    def test_recall_requires_stationary_channel_and_alive_teleport(self):
        model=UtilityLearner();model.observe(sample())
        for t in range(600,7100,500):
            f=sample(t);f['entities'][1]['client_control']['behavior_mode_raw']=15
            self.assertEqual(model.observe(f),[])
        f=sample(7100);f['entities'][1]['client_control']['behavior_mode_raw']=15
        f['entities'][1]['position_raw'][0]+=20000
        rows=model.observe(f)
        self.assertEqual(len(rows),1);self.assertEqual(rows[0]['action'],'RECALL')
        self.assertFalse(rows[0]['completion_verified']);self.assertEqual(model.positives[1],1)

    def test_recall_cancellation_death_and_clock_reset_never_label_success(self):
        for kind in ('movement','death','reset','pause'):
            model=UtilityLearner();model.observe(sample());f=sample(600)
            f['entities'][1]['client_control']['behavior_mode_raw']=15;model.observe(f)
            f=sample(1100)
            if kind=='movement':f['entities'][1]['position_raw'][0]+=3000
            if kind=='death':f['entities'][1]['hp']=0;f['entities'][1]['client_control']['is_dead']=True
            if kind=='reset':f['match_clock']['logic_tick_ms']=10
            if kind=='pause':f['match_clock']['paused']=True
            self.assertFalse(any(r['action']=='RECALL' for r in model.observe(f)))
            self.assertEqual(model.positives[1],0)

    def test_missing_actor_bridges_only_short_valid_gap(self):
        model=UtilityLearner();model.observe(sample());f=sample(600);f['entities'].pop()
        model.observe(f);f=sample(1100)
        f['entities'][1]['client_skills'][1].update(cooldown_ms=100000,is_cd_ready=False)
        self.assertEqual(len(model.observe(f)),1)
        f=sample(9000);f['entities'][1]['client_skills'][1].update(cooldown_ms=100000,is_cd_ready=False)
        self.assertEqual(model.observe(f),[])

    def test_checkpoint_roundtrip(self):
        model=UtilityLearner();model.observe(sample());model.observe(sample(600))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.npz';model.save(p);other=UtilityLearner.load(p)
            for k in ('weights','bias','samples','positives'):np.testing.assert_array_equal(getattr(model,k),getattr(other,k))


class UtilityControlTests(unittest.TestCase):
    def setUp(self):
        self.profile={'buttons':{'recover':[.587,.9],'recall':[.516,.9],'summoner':[.655,.9]},'utilities':{'enabled':True}}
        self.control=UtilityControl(self.profile);self.label={'action':'NOOP','operation':'NOOP'}

    def decide(self,f):return self.control.decide(self.label,f,f['entities'][0],f['match_clock']['logic_tick_ms'])

    def test_low_hp_recovery_before_combat_and_no_retry_spam(self):
        f=sample(10000);f['entities'][0]['hp']=500
        self.assertEqual(self.decide(f)['action'],'RECOVER')
        f=sample(10500);f['entities'][0]['hp']=500
        self.assertIsNone(self.decide(f))

    def test_safe_recall_channel_not_interrupted_by_combat_actions(self):
        f=sample(10000);own=f['entities'][0];own['hp']=200
        own['client_skills'][0]['cooldown_ms']=1000;f['entities'][1]['position_raw'][0]=30000
        self.assertEqual(self.decide(f)['action'],'RECALL')
        for t in (10500,12000,17000):
            f['match_clock']['logic_tick_ms']=t
            self.assertEqual(self.decide(f)['operation'],'NOOP')
        f['match_clock']['logic_tick_ms']=17500;own['position_raw'][0]=-50000
        self.assertEqual(self.decide(f)['reason'],'wait_for_fountain_recovery')
        own['hp']=1000;f['match_clock']['logic_tick_ms']=18000
        self.assertIsNone(self.decide(f))

    def test_recall_aborts_when_enemy_approaches_or_damage_arrives(self):
        f=sample(10000);f['entities'][0]['hp']=200
        f['entities'][0]['client_skills'][0]['cooldown_ms']=1000
        f['entities'][1]['position_raw'][0]=30000
        self.decide(f);f['match_clock']['logic_tick_ms']=10500
        f['entities'][1]['position_raw'][0]=7000
        self.assertIsNone(self.decide(f));self.assertIsNone(self.control.pending)

    def test_stun_and_smite_only_with_nearby_matching_target(self):
        f=sample(10000);f['entities'][1]['position_raw'][0]=1000
        self.assertEqual(self.decide(f)['action'],'SUMMONER')
        self.control=UtilityControl(self.profile);f['entities'][0]['client_skills'][1]['config_id']=80116
        self.assertIsNone(self.decide(f))
        f['entities'][1].update(camp=0,actor_type_raw=1,kind='resources')
        self.assertEqual(self.decide(f)['action'],'SUMMONER')

    def test_unknown_summoner_disabled_slot_and_native_blockers_do_not_click(self):
        f=sample(10000);f['entities'][1]['position_raw'][0]=1000
        f['entities'][0]['client_skills'][1]['config_id']=80115
        self.assertIsNone(self.decide(f))
        f['entities'][0]['client_skills'][1]['config_id']=80103
        f['entities'][0]['client_skills'][1]['can_operate']=False
        self.assertIsNone(self.decide(f))
        f['entities'][0]['client_skills'][1]['can_operate']=True
        f['entities'][0]['native_mechanics']={'mechanics':{'skill_restrictions':{'slots':[{'core_slot':6,'cast_evidence':{'known_blocking':True}}]}}}
        self.assertFalse(ready(f['entities'][0],'SUMMONER'))
        f['entities'][0].pop('native_mechanics')
        f['entities'][0]['client_skills'][1]['engine_can_use_skill']=False
        self.assertFalse(ready(f['entities'][0],'SUMMONER'))

    def test_unexecuted_recall_does_not_leave_a_false_channel_wait(self):
        f=sample(10000);f['entities'][0]['hp']=200;f['entities'][0]['client_skills'][0]['cooldown_ms']=1000
        f['entities'][1]['position_raw'][0]=30000
        label=self.decide(f);self.assertIsNotNone(self.control.pending)
        self.control.after_dispatch(label,{'executed':False})
        self.assertIsNone(self.control.pending);self.assertNotIn('RECALL',self.control.retry)

    def test_learning_can_advance_recovery_only_with_enemy_positive_support(self):
        from unittest.mock import Mock
        learner=Mock();prediction={'event_probability':.9,'samples':1000,'opponent_positive_events':4}
        learner.predict.return_value={'RECOVER':prediction}
        self.control=UtilityControl(self.profile,learner)
        f=sample(10000);f['entities'][0]['hp']=750
        self.assertIsNone(self.decide(f))
        prediction['opponent_positive_events']=5
        result=self.decide(f);self.assertEqual(result['action'],'RECOVER')
        self.assertEqual(result['reason'],'learned_opponent_recovery_timing')

    def test_legacy_six_action_shadow_model_remains_loadable(self):
        model=NativeActorValue(6)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'legacy.pt'
            torch.save({'schema':'native-reward-actor-value-v1','feature_schema':FEATURE_SCHEMA,
                        'model':model.state_dict(),'reward_config_hashes':['test']},path)
            shadow=NativeShadow(path)
            self.assertEqual(len(shadow.actions),6);self.assertIn(shadow.predict([0.]*32,1)['action'],ACTIONS[:6])


if __name__=='__main__':unittest.main()
