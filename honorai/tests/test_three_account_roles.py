from copy import deepcopy
import struct
import unittest
from unittest.mock import patch

from hok_ai.bot_roles import RoleTracker,support_equipment
from hok_ai.bot_learning import OpponentLearner
from hok_ai.bot_observation import identity
from hok_ai.bot_reward import NativeReward
from hok_ai.game_stream import decode_actor_details
from test_bot_match import frame,entity
from test_role_training import role_config


def equipped(a,ids=()):
    a['client_equipment']={'ids':list(ids),'layout_checked':True};return a


class ThreeAccountRolesTests(unittest.TestCase):
    def test_equipment_tail_decoding_legacy_and_malformed(self):
        raw=bytearray(1536)
        self.assertIsNone(decode_actor_details(raw,True)['client_equipment'])
        struct.pack_into('<I',raw,512,16);struct.pack_into('<3H',raw,1504,1701,1200,0)
        struct.pack_into('<H',raw,1516,3)
        self.assertEqual(decode_actor_details(raw,True)['client_equipment']['ids'],[1701,1200,0])
        self.assertIsNone(decode_actor_details(raw,False)['client_equipment'])
        struct.pack_into('<H',raw,1516,7)
        with self.assertRaises(ValueError):decode_actor_details(raw,True)
        struct.pack_into('<H',raw,1516,1)
        with self.assertRaises(ValueError):decode_actor_details(raw,True)

    @patch('hok_ai.bot_roles.support_item_ids',return_value=frozenset({1701}))
    def test_support_gear_required_no_behavior_substitute_and_conflicts(self,_):
        tracker=RoleTracker('roam',{'require_support_equipment':True})
        for t in (100,600,1100):self.assertEqual(tracker.observe(frame(t)),set())
        self.assertIsNone(support_equipment(frame()['entities'][1]))
        for t in (1600,2100,2600):
            f=frame(t);equipped(f['entities'][1],[1701]);tracker.observe(f)
        self.assertEqual(tracker.assignment,identity(f['entities'][1]))
        f=frame(3100);equipped(f['entities'][1],[1701]);f['entities'].append(equipped(entity(3,2),[1701]))
        self.assertEqual(tracker.observe(f),set())

    def lane_frame(self,tick,extra=False,anchor=True):
        f=frame(tick)
        f['entities'][1].update(position_raw=[45000,0,-10000])
        f['entities'][1]['client_skills']=[{'core_slot':6,'config_id':80115}]
        equipped(f['entities'][1])
        if anchor:
            spirit=entity(9,0,30000,-30000,hero=164101);spirit.update(kind='resources',actor_type_raw=1)
            f['entities'].append(spirit)
        if extra:
            peer=deepcopy(f['entities'][1]);peer['game_object_id']=3;f['entities'].append(peer)
        return f

    def test_lane_requires_anchor_time_unique_candidate_and_resets(self):
        tracker=RoleTracker('farm')
        for i in range(45):self.assertEqual(tracker.observe(self.lane_frame(100+i*500,anchor=False)),set())
        for i in range(45,80):tracker.observe(self.lane_frame(100+i*500))
        self.assertIsNotNone(tracker.assignment)
        self.assertEqual(tracker.report()['basis'],'sustained_observed_lane_position_proxy')
        f=self.lane_frame(41000);f['entities'][1]['position_raw']=[20000,0,21000]
        self.assertEqual(tracker.observe(f),{identity(f['entities'][1])})
        self.assertEqual(tracker.observe(self.lane_frame(100)),set())
        ambiguous=RoleTracker('farm')
        for i in range(40):self.assertEqual(ambiguous.observe(self.lane_frame(100+i*500,extra=True)),set())

    def test_unknown_equipment_or_smite_does_not_leak_into_lane_learning(self):
        tracker=RoleTracker('farm')
        for i in range(40):
            f=self.lane_frame(100+i*500);f['entities'][1]['client_equipment']=None
            self.assertEqual(tracker.observe(f),set())
        for i in range(40,80):
            f=self.lane_frame(100+i*500);f['entities'][1]['client_skills'][0]['config_id']=80104
            self.assertEqual(tracker.observe(f),set())

    def test_farm_learner_is_separate_and_reward_binding_supported(self):
        learner=OpponentLearner(2,focus_role='farm');labels=[]
        for i in range(50):
            f=self.lane_frame(100+i*500);f['entities'][1]['position_raw'][2]+=i*90
            labels.extend(learner.observe(f))
        self.assertGreater(learner.updates,0)
        self.assertTrue(all(r['focus_role']=='farm' and r['actor_identity'][0]==2 for r in labels))
        self.assertEqual(NativeReward(role_config(3)).config['role_id'],3)


if __name__=='__main__':unittest.main()
