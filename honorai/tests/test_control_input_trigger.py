from copy import deepcopy
from pathlib import Path
import runpy
import unittest

ROOT=Path(__file__).resolve().parents[1]
candidate=runpy.run_path(str(ROOT/'scripts/verify-live-skill-input.py'))['control_input_candidate']


class ControlInputTriggerTests(unittest.TestCase):
    def setUp(self):
        self.entity=dict(game_object_id=8,managed_core_sequence=25,camp=1,presentation_config_id=193,
            relation_to_self='self',core_control_buffs=dict(has_hard_control_buff=True))
        self.slot=dict(core_slot=2,is_cd_ready=True,is_unloaded=False,level=1)
        self.native=dict(game_object_id=8,core_sequence=25,camp=1,config_id=193,core_slot=2,
            predicate='CanUseSkill',success=True,value=False)

    def test_native_false_with_control_and_ready_slot_qualifies(self):
        self.assertTrue(candidate(self.entity,self.slot,self.native))
        self.entity['core_control_buffs']={};self.entity['native_controller']=dict(is_repressed=True)
        self.assertTrue(candidate(self.entity,self.slot,self.native))

    def test_cooldown_zero_level_unloaded_and_non_control_are_excluded(self):
        for key,value in (('is_cd_ready',False),('is_unloaded',True),('level',0)):
            slot=dict(self.slot,**{key:value})
            self.assertFalse(candidate(self.entity,slot,self.native))
        self.entity['core_control_buffs']={};self.entity['client_control']=dict(no_move=True)
        self.assertFalse(candidate(self.entity,self.slot,self.native))

    def test_ready_native_result_missing_identity_and_recycled_actor_are_excluded(self):
        for change in (dict(value=True),dict(success=False),dict(core_sequence=26),dict(core_slot=3),dict(predicate='override_gate')):
            self.assertFalse(candidate(self.entity,self.slot,dict(self.native,**change)))
        entity=deepcopy(self.entity);del entity['game_object_id']
        self.assertFalse(candidate(entity,self.slot,self.native))
        entity=deepcopy(self.entity);entity['relation_to_self']='enemy'
        self.assertFalse(candidate(entity,self.slot,self.native))


if __name__=='__main__':unittest.main()
