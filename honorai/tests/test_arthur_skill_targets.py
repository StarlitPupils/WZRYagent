import copy
import json
import unittest

from hok_ai.bot_learning import OpponentLearner
from hok_ai.bot_match import ROOT
from hok_ai.bot_policy import BotPolicy,skill_target_allowed
from test_bot_match import frame


class ArthurSkillTargetTests(unittest.TestCase):
    def test_ultimate_requires_enemy_hero_for_either_camp(self):
        for camp in (1,2):
            own={'presentation_config_id':166,'camp':camp}
            for kind in ('heroes','minions','structures','other_actor_candidates'):
                for target_camp in (0,1,2):
                    self.assertEqual(skill_target_allowed(own,{'kind':kind,'camp':target_camp},3),
                        kind=='heroes' and target_camp==3-camp)
        self.assertTrue(skill_target_allowed({'presentation_config_id':166,'camp':1},{'kind':'minions','camp':2},2))
        self.assertTrue(skill_target_allowed({'presentation_config_id':107,'camp':1},{'kind':'minions','camp':0},3))

    def policy(self):
        cfg=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        return BotPolicy({'slot_id':'clash','role_id':0,'hero_id':166,'exploratory_skill_attempts':True,
            'engage_distance_raw':6500,'basic_attack_distance_raw':3500},copy.deepcopy(cfg['touch_profiles']['standard1600']),OpponentLearner())

    def prepared_frame(self,tick,kind):
        f=frame(tick);f['entities'][1].update(kind=kind,actor_type_raw=0 if kind=='heroes' else 1,position_raw=[2000,0,0])
        f['entities'][0]['client_skills']=[{'core_slot':3,'is_cd_ready':True,'is_enabled':True,'is_unloaded':False,'level':1}]
        return f

    def test_ready_ultimate_against_minion_falls_back_to_attack(self):
        policy=self.policy();policy.decide(self.prepared_frame(100,'minions'))
        label=policy.decide(self.prepared_frame(500,'minions'))
        self.assertEqual(label['action'],'ATTACK')
        f=self.prepared_frame(900,'minions')
        direct=policy.skill_gesture(label,f,f['entities'][0],f['entities'][1],3,900)
        self.assertEqual(direct['operation'],'NOOP');self.assertEqual(direct['reason'],'skill_target_type_not_supported')

    def test_enemy_hero_keeps_existing_cast_and_aim_checks(self):
        policy=self.policy();policy.decide(self.prepared_frame(100,'heroes'))
        label=policy.decide(self.prepared_frame(500,'heroes'))
        self.assertEqual(label['action'],'SKILL_3');self.assertEqual(label['operation'],'TAP')
        self.assertIsNone(label['castable']);self.assertFalse(label['game_acceptance_verified'])


if __name__=='__main__':unittest.main()
