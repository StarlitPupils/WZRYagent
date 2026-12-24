from copy import deepcopy
import json
from pathlib import Path
import unittest

from hok_ai.bot_tower_guard import TowerGuard
from hok_ai.bot_policy import BotPolicy
from hok_ai.bot_learning import OpponentLearner
from test_bot_match import frame


def tower(x=15000,z=0,hp=6000,camp=2):
    return {'kind':'other_actor_candidates','actor_type_raw':2,'camp':camp,'config_id':44,
            'position_raw':[x,0,z],'placement_hint':'world_coordinate_candidate','hp':hp,
            'game_object_id':None,'managed_core_sequence':None,'presentation_config_id':None}


class TowerGuardTests(unittest.TestCase):
    def test_raw_building_without_managed_identity_is_a_hazard(self):
        f=frame();f['entities'].append(tower())
        guard=TowerGuard();guard.observe(f,f['entities'][0])
        self.assertEqual(len(guard.structures),1)
        self.assertTrue(guard.contains([10000,0,0]))
        self.assertFalse(guard.evidence([0,0,0])['actual_attack_range_calibrated'])

    def test_segment_crossing_is_unsafe_even_with_safe_endpoints(self):
        f=frame();f['entities'].append(tower(0,0));guard=TowerGuard();guard.observe(f,f['entities'][0])
        self.assertFalse(guard.segment_safe([-20000,0,0],[20000,0,0]))
        self.assertTrue(guard.segment_safe([-20000,0,20000],[20000,0,20000]))

    def test_escape_increases_clearance_and_steering_avoids_tower(self):
        f=frame();f['entities'].append(tower());guard=TowerGuard();guard.observe(f,f['entities'][0])
        p=[10000,0,0];dx,dz=guard.direction(p)
        self.assertGreater(guard.clearance([p[0]+5000*dx,0,p[2]+5000*dz]),guard.clearance(p))
        p=[0,0,0];dx,dz=guard.direction(p,(1,0))
        self.assertTrue(guard.segment_safe(p,[5000*dx,0,5000*dz]))

    def test_missing_building_is_remembered_until_destroyed_or_new_match(self):
        f=frame(100);f['entities'].append(tower());guard=TowerGuard();guard.observe(f,f['entities'][0])
        f=frame(300);guard.observe(f,f['entities'][0]);self.assertEqual(len(guard.structures),1)
        f=frame(500);f['entities'].append(tower(hp=0));guard.observe(f,f['entities'][0]);self.assertFalse(guard.structures)
        f=frame(700);f['entities'].append(tower());guard.observe(f,f['entities'][0])
        f=frame(100);guard.observe(f,f['entities'][0]);self.assertFalse(guard.structures)

    def test_friendly_structures_are_ignored(self):
        f=frame();f['entities'].append(tower(camp=1));guard=TowerGuard();guard.observe(f,f['entities'][0])
        self.assertFalse(guard.structures)

    def test_escape_overrides_channel_skill_and_attack(self):
        config=json.loads((Path(__file__).resolve().parents[1]/'configs/bot_match.json').read_text(encoding='utf-8'))
        binding=deepcopy(config['agents'][0]);binding.update(hero_id=166,role_id=0)
        policy=BotPolicy(binding,config['touch_profiles']['standard1600'],OpponentLearner())
        policy.decide(frame(100));policy.channel_until=10000
        f=frame(300);f['entities'][0]['position_raw']=[10000,0,0];f['entities'].append(tower())
        action=policy.decide(f)
        self.assertEqual(action['operation'],'JOYSTICK')
        self.assertEqual(action['reason'],'leave_enemy_structure_exclusion_zone')
        self.assertLess(action['world_direction'][0],0)

    def test_skill_chord_cannot_cut_across_tower_zone(self):
        config=json.loads((Path(__file__).resolve().parents[1]/'configs/bot_match.json').read_text(encoding='utf-8'))
        binding=deepcopy(config['agents'][0]);binding.update(hero_id=166,role_id=0)
        policy=BotPolicy(binding,config['touch_profiles']['standard1600'],OpponentLearner())
        f=frame(100);f['entities'][0]['position_raw']=[-2800,0,12300]
        f['entities'][1]['position_raw']=[2800,0,12300];f['entities'].append(tower(0,0))
        policy.decide(f)
        f['match_clock']['logic_tick_ms']=300
        f['entities'][0]['client_skills']=[{'core_slot':1,'level':1,'is_cd_ready':True,'is_enabled':True,'is_unloaded':False}]
        action=policy.decide(f)
        self.assertNotIn(action['action'],('ATTACK','SKILL_1','SKILL_2','SKILL_3'))


if __name__=='__main__':unittest.main()
