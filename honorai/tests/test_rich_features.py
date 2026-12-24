from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from hok_ai.bot_rich_features import SCHEMA,DIM,NAMES,rich_features,validate_vector
from hok_ai.bot_observation import features
from hok_ai.bot_candidate_eval import fit
from hok_ai.bot_reward_training import NativeShadow
from test_bot_match import frame
from test_tower_guard import tower
import test_bot_reward as reward_fixtures


class RichFeatureTests(unittest.TestCase):
    def test_legacy_scalars_and_known_masks_are_preserved(self):
        f=frame();own=f['entities'][0];old=features(f,own);new=rich_features(f,own)
        self.assertEqual(new.shape,(DIM,));self.assertEqual(len(NAMES),64)
        np.testing.assert_array_equal(new[:16],old[:16]);np.testing.assert_array_equal(new[64:80],old[16:])
        self.assertTrue(np.isfinite(new).all())

    def test_unknown_and_known_false_are_distinct(self):
        f=frame();own=f['entities'][0];a=rich_features(f,own)
        own['client_skills']=[{'core_slot':5,'cooldown_ms':0,'is_enabled':False,'is_unloaded':True}]
        own['client_control']['is_in_battle']=False;b=rich_features(f,own)
        for name in ('slot_5_cooldown','slot_5_enabled','in_battle'):
            i=NAMES.index(name);self.assertEqual(a[i],0);self.assertEqual(a[64+i],0)
            self.assertEqual(b[i],0);self.assertEqual(b[64+i],1)
        i=NAMES.index('slot_5_unloaded');self.assertEqual(b[i],1)

    def test_invalid_known_masks_are_rejected(self):
        value=rich_features(frame(),frame()['entities'][0])
        validate_vector(value)
        value[64]=.5
        with self.assertRaisesRegex(ValueError,'known-value masks'):validate_vector(value)
        value=np.zeros(128,np.float32);value[0]=1
        with self.assertRaisesRegex(ValueError,'known-value masks'):validate_vector(value)

    def test_duplicate_and_negative_cooldown_slots_remain_unknown(self):
        f=frame();own=f['entities'][0]
        own['client_skills']=[{'core_slot':6,'cooldown_ms':-1}]
        i=NAMES.index('slot_6_cooldown');self.assertEqual(rich_features(f,own)[64+i],0)
        own['client_skills']=[{'core_slot':1,'cooldown_ms':0},{'core_slot':1,'cooldown_ms':0}]
        i=NAMES.index('slot_1_cooldown');self.assertEqual(rich_features(f,own)[64+i],0)

    def test_raw_enemy_buildings_and_camp_coordinates(self):
        f=frame();own=f['entities'][0];f['entities'].append(tower(15000,0))
        own['position_raw']=[1000,0,2000];x=rich_features(f,own)
        i=NAMES.index('enemy_structure_distance');self.assertEqual(x[64+i],1);self.assertGreater(x[i],0)
        own['camp']=2;f['entities'][-1]['camp']=1;y=rich_features(f,own)
        self.assertAlmostEqual(float(y[NAMES.index('own_x')]),-float(x[NAMES.index('own_x')]))

    def test_expanded_checkpoint_roundtrip_and_input_schema_rejection(self):
        rows=reward_fixtures.NativeCandidateTests().samples()
        vector=rich_features(frame(),frame()['entities'][0]).tolist()
        for row in rows:row.update(policy_feature_schema=SCHEMA,rich_features=vector,rich_next_features=vector)
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)/'candidate'
            report=fit([rows],output,device='cpu',epochs=2,batch_size=32,feature_mode='rich')
            self.assertEqual(report['feature_dimensions'],128);self.assertEqual(report['model_parameters'],37442)
            self.assertFalse(report['deployment_approved'])
            shadow=NativeShadow(output/'candidate.pt')
            self.assertEqual(shadow.feature_schema,SCHEMA);self.assertFalse(shadow.predict(vector,1)['controls_device'])
            self.assertTrue(shadow.predict_frame(frame(),frame()['entities'][0],1)['shadow_only'])
            with self.assertRaises(ValueError):shadow.predict(vector[:32],1)
            rows[0].pop('policy_feature_schema')
            with self.assertRaisesRegex(ValueError,'original snapshots'):
                fit([rows],Path(temporary)/'invalid',device='cpu',epochs=1,feature_mode='rich')


if __name__=='__main__':unittest.main()
