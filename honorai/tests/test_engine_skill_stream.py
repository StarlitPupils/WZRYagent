from copy import deepcopy
import unittest

from hok_ai.game_stream import attach_engine_skill_observations


class EngineSkillJoinTests(unittest.TestCase):
    def setUp(self):
        self.entity=dict(game_object_id=7,managed_core_sequence=9,camp=1,presentation_config_id=193,
            client_skills=[None,dict(core_slot=1,castable=None)],cooldowns=[dict(core_slot=1,castable=None)],
            native_mechanics=dict(mechanics=dict(skill_restrictions=dict(slots=[dict(core_slot=1,
                castable=None,cast_evidence=dict(castable=None))]))))
        self.row=dict(game_object_id=7,core_sequence=9,camp=1,config_id=193,core_slot=1,
                      predicate='CanUseSkill',success=True,value=True,observed_host_end_ns=123)

    def test_eligibility_joins_all_skill_views_without_claiming_command_acceptance(self):
        attach_engine_skill_observations(self.entity,[self.row])
        slot=self.entity['client_skills'][1]
        self.assertIs(slot['engine_can_use_skill'],True)
        self.assertIsNone(slot['castable'])
        self.assertEqual(slot['engine_skill_observation']['observed_host_end_ns'],123)
        self.assertIs(self.entity['cooldowns'][0]['engine_can_use_skill'],True)
        native=self.entity['native_mechanics']['mechanics']['skill_restrictions']['slots'][0]
        self.assertTrue(native['cast_evidence']['engine_predicate_evaluated'])
        self.assertIsNone(native['cast_evidence']['castable'])

    def test_mismatched_and_missing_identities_cannot_produce_a_result(self):
        for key in ('game_object_id','core_sequence','camp','config_id'):
            row=deepcopy(self.row);row[key]+=1
            attach_engine_skill_observations(self.entity,[row])
            self.assertIsNone(self.entity['client_skills'][1]['engine_can_use_skill'])
        del self.entity['managed_core_sequence']
        attach_engine_skill_observations(self.entity,[self.row])
        self.assertIsNone(self.entity['client_skills'][1]['engine_can_use_skill'])

    def test_failed_nonboolean_and_duplicate_observations_remain_unknown(self):
        for change in (dict(success=False),dict(value=None),dict(value=1),dict(predicate='override_gate')):
            row=dict(self.row,**change);attach_engine_skill_observations(self.entity,[row])
            self.assertIsNone(self.entity['client_skills'][1]['engine_can_use_skill'])
        attach_engine_skill_observations(self.entity,[self.row,dict(self.row,value=False)])
        self.assertIsNone(self.entity['client_skills'][1]['engine_can_use_skill'])

    def test_empty_refresh_clears_previous_positive_result(self):
        attach_engine_skill_observations(self.entity,(r for r in [self.row]))
        self.assertEqual(len(self.entity['native_skill_observations']),1)
        attach_engine_skill_observations(self.entity,[])
        self.assertIsNone(self.entity['client_skills'][1]['engine_can_use_skill'])
        native=self.entity['native_mechanics']['mechanics']['skill_restrictions']['slots'][0]
        self.assertFalse(native['cast_evidence']['engine_predicate_evaluated'])


if __name__=='__main__':unittest.main()
