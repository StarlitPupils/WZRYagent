from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch

from hok_ai.bot_policy import BotPolicy
from hok_ai.bot_learning import OpponentLearner
from hok_ai.bot_jungle_tactics import combat_opportunity,JungleTactics,SCHEMA
from hok_ai.bot_tower_guard import TowerGuard
from hok_ai.bot_match import ROOT
from hok_ai.bot_reward import NativeReward
from hok_ai.bot_replay_view import preceding_json_line
from hok_ai.bot_storage import open_text
from hok_ai.bot_recurrent_candidate import fit_recurrent,NativeRecurrentShadow,ENGAGEMENT_MODEL_SCHEMA
from test_bot_match import frame,entity
from test_native_recurrent_candidate import row
import test_bot_reward as reward_fixtures


def jungle_frame(tick=100,enemy_x=5000):
    f=frame(tick);f['entities'][0].update(presentation_config_id=107,config_id=107,client_values={'level':4})
    f['entities'][1]['position_raw'][0]=enemy_x
    monster=entity(3,0,1000,hero=900);monster.update(kind='resources',actor_type_raw=1)
    f['entities'].append(monster);f['groups']=[{'kind':'heroes','status':'read','issues':0,'rows':2}]
    return f


class JungleEngagementTests(unittest.TestCase):
    def setUp(self):
        cfg=json.loads((ROOT/'configs/bot_role_combat_training_20261020.json').read_text(encoding='utf-8'))
        self.binding=next(b for b in cfg['agents'] if b['slot_id']=='jungle')
        self.profile=deepcopy(cfg['touch_profiles']['standard1600']);self.profile['utilities']={'enabled':False}
        self.policy=BotPolicy(self.binding,self.profile,OpponentLearner())

    def decide(self,f):
        self.policy.decide(jungle_frame())
        f['match_clock']['logic_tick_ms']=600;f['host_receive_perf_ns']=time.monotonic_ns()
        return self.policy.decide(f)

    def test_nearby_hero_interrupts_a_previously_locked_neutral(self):
        self.policy.decide(jungle_frame(100,40000))
        old=self.policy.decide(jungle_frame(600,40000));self.assertEqual(old['target_camp'],0)
        current=self.policy.decide(jungle_frame(1100,2000))
        self.assertEqual(current['target_camp'],2);self.assertEqual(current['macro'],'fight_hero')
        self.assertIn(current['action'],('ATTACK','SKILL_1','SKILL_2','SKILL_3'))

    def test_melee_approaches_instead_of_pressing_attack_at_skill_distance(self):
        f=jungle_frame();f['entities'][0]['client_skills']=[]
        result=self.decide(f)
        self.assertEqual(result['action'],'MOVE');self.assertEqual(result['target_camp'],2)

    def test_hero_too_far_or_under_tower_does_not_override_neutral_farm(self):
        for under_tower in (False,True):
            self.setUp();f=jungle_frame(enemy_x=8000 if under_tower else 40000)
            if under_tower:
                tower=entity(9,2,15000,hero=1000);tower.update(kind='resources',actor_type_raw=2);f['entities'].append(tower)
            self.assertEqual(self.decide(f)['target_camp'],0)

    def test_low_health_or_outnumbered_close_fight_retreats(self):
        for low_health in (True,False):
            self.setUp();f=jungle_frame(enemy_x=3000)
            if low_health:f['entities'][0]['hp']=300
            else:
                f['entities'].append(entity(8,2,4000));f['groups'][0]['rows']=3
            result=self.decide(f)
            self.assertEqual(result['macro'],'retreat');self.assertEqual(result['action'],'MOVE')
            self.assertLess(result['world_direction'][0],0)

    def test_chase_time_budget_stops_distant_pursuit(self):
        f=jungle_frame(enemy_x=12000);own=f['entities'][0];towers=TowerGuard();towers.observe(f,own)
        tactics=JungleTactics()
        self.assertIsNotNone(tactics.choose(f,own,towers,100)[0])
        self.assertIsNone(tactics.choose(f,own,towers,6600)[0])
        self.assertIsNone(tactics.choose(f,own,towers,7100)[0])
        self.assertIsNotNone(tactics.choose(f,own,towers,15000)[0])

    def test_uncertain_hero_group_is_not_a_negative_training_label(self):
        f=jungle_frame();f['groups'][0]['status']='read_failed'
        result=combat_opportunity(f,f['entities'][0],TowerGuard())
        self.assertFalse(result['teacher']['known']);self.assertIsNone(result['teacher']['label'])

    def test_targeted_fight_shaping_does_not_charge_for_leaving_an_unselected_camp(self):
        c=json.loads((ROOT/'configs/native_jungle_engagement_reward.json').read_text(encoding='utf-8'))
        c.update(role_id=1,income_weight=1.)
        previous,after=reward_fixtures.sample_pair()
        for f in (previous['frame'],after):
            f['entities'][1]['position_raw'][0]=5000
            monster=entity(3,0,-1000,hero=900);monster.update(kind='resources',actor_type_raw=1);f['entities'].append(monster)
        previous['label'].update(target_identity=[2,1,166,2],macro='fight_hero',action='ATTACK')
        after['entities'][0]['position_raw'][0]=1000;after['entities'][1]['hp']-=100
        result=NativeReward(c).transition(previous,after)
        self.assertIn('jungle_engagement_potential',result['components'])
        self.assertNotIn('jungle_objective_potential',result['components'])
        self.assertGreater(result['components']['near_attempted_enemy_hero_hp_progress_proxy'],0)
        self.assertFalse(result['evidence']['enemy_hero_damage_causally_attributed'])


class ReplayAndNetworkImprovementsTests(unittest.TestCase):
    def test_seekable_unicode_predecessor_uses_tail_bytes_and_checks_boundaries(self):
        first=(json.dumps({'old':'history'})+'\n').encode()*100000
        previous=(json.dumps({'unicode':'王者🙂'*20000},ensure_ascii=False)+'\n').encode()
        raw=first+previous;b=io.BytesIO(raw);reads=[]
        class Tracked(io.BytesIO):
            def read(self,n=-1):
                result=super().read(n);reads.append(len(result));return result
        with patch('hok_ai.bot_replay_view.open_binary',side_effect=lambda p:Tracked(raw)):
            self.assertEqual(preceding_json_line('fake.jsonl.zst',len(raw)),json.loads(previous))
            self.assertLess(sum(reads),len(first)//2)
            self.assertIsNone(preceding_json_line('fake.jsonl.zst',0))
            with self.assertRaises(ValueError):preceding_json_line('fake.jsonl.zst',len(raw)-1)
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'lines.jsonl.zst'
            with open_text(path,'xt') as stream:stream.write(raw.decode('utf-8'))
            self.assertEqual(preceding_json_line(path,len(raw)),json.loads(previous))

    def test_engagement_head_trains_only_known_same_frame_teacher_labels(self):
        rows=[row(i) for i in range(150)]
        for i,r in enumerate(rows):
            r['engagement_teacher']={'schema':SCHEMA,'known':True,'label':int(i%3==0),
                'label_source':'same_frame_safety_and_opportunity_rules','actual_fight_outcome_observed':False}
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)/'candidate'
            report=fit_recurrent([rows],output,device='cpu',epochs=3,hidden_size=32,engagement_head=True)
            self.assertEqual(report['schema'],ENGAGEMENT_MODEL_SCHEMA)
            self.assertTrue(report['engagement_head']['trained'])
            self.assertEqual(sum(report['engagement_head']['train_class_counts']),report['samples']['train'])
            shadow=NativeRecurrentShadow(output/'candidate.pt')
            self.assertIsNotNone(shadow.update('one',rows[0]['rich_features'],1,[1,2],0)['engagement_opportunity_probability'])
            self.assertFalse(report['deployment_approved'])


if __name__=='__main__':unittest.main()
