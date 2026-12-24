import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from hok_ai.bot_roles import RoleTracker
from hok_ai.bot_learning import OpponentLearner
from hok_ai.bot_observation import identity
from test_bot_match import frame,entity
from test_three_account_roles import equipped


def mid_frame(tick):
    f=frame(tick);a=f['entities'][1]
    a.update(position_raw=[18000,0,20000]);equipped(a,[])
    a['client_skills']=[{'core_slot':6,'config_id':80115}]
    jungle=equipped(entity(3,2,19000,19500,hero=107),[])
    jungle['client_skills']=[{'core_slot':6,'config_id':80116}]
    f['entities'].append(jungle)
    return f


class FourAccountMidTests(unittest.TestCase):
    def test_scoped_role_resume_preserves_late_match_identity_only_in_verified_scope(self):
        f=mid_frame(500000);key=list(identity(f['entities'][1]))
        resume={'scope':[1,99],'identity':key,'role':'mid','basis':'sustained_observed_lane_position_proxy'}
        tracker=RoleTracker('mid');tracker.set_resume(resume)
        self.assertEqual(tracker.observe(f),{tuple(key)})
        other=RoleTracker('mid');other.set_resume(resume);f['session_id']=2
        self.assertEqual(other.observe(f),set())
        missing=RoleTracker('mid');missing.set_resume(resume);f['session_id']=1;f['entities'][1]['client_equipment']=None
        self.assertEqual(missing.observe(f),set())

    def test_mid_requires_sustained_path_and_excludes_smite(self):
        tracker=RoleTracker('mid')
        for i in range(30):self.assertEqual(tracker.observe(mid_frame(100+i*500)),set())
        for i in range(30,35):tracker.observe(mid_frame(100+i*500))
        self.assertEqual(tracker.assignment,identity(mid_frame(100)['entities'][1]))
        self.assertEqual(tracker.report()['basis'],'sustained_observed_lane_position_proxy')
        f=mid_frame(18000);f['entities'][1]['client_equipment']=None
        self.assertEqual(tracker.observe(f),set())

    def test_mid_weights_are_focused_and_not_seeded_from_other_role(self):
        mid=OpponentLearner(2,focus_role='mid');rows=[]
        for i in range(50):
            f=mid_frame(100+i*500)
            for a in f['entities'][1:]:a['position_raw'][0]+=i*90
            rows.extend(mid.observe(f))
        self.assertGreater(mid.updates,0)
        self.assertTrue(all(r['actor_identity'][0]==2 and r['focus_role']=='mid' for r in rows))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'mid.npz';mid.save(path);loaded=OpponentLearner.load(path)
            self.assertEqual(loaded.focus.role,'mid');np.testing.assert_array_equal(mid.weights,loaded.weights)
        self.assertEqual(loaded.focus.report()['status'],'unknown_record_only')


if __name__=='__main__':unittest.main()
