from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

from hok_ai.bot_roles import RoleTracker
from hok_ai.bot_learning import OpponentLearner
from hok_ai.bot_observation import identity
from hok_ai.bot_policy import BotPolicy
from hok_ai.bot_reward import NativeReward
from hok_ai.bot_reward_training import replay_agent,discounted_targets,NativeActorValue
from hok_ai.bot_outcome_credit import attach_outcome
from hok_ai.bot_training_gate import FreshMatchGate
from hok_ai.bot_utility import UtilityLearner
from hok_ai.bot_match import run_agent,ROOT
from hok_ai.bot_match_training import process_batch
from hok_ai.bot_candidate_eval import combined_caches
import test_bot_reward as reward_fixtures
import test_bot_utility as utility_fixtures
from test_bot_match import frame,entity


def role_frame(tick=100,extra_smite=False):
    f=frame(tick);f['entities'][1].update(presentation_config_id=107,config_id=107)
    f['entities'][1]['client_skills']=[{'core_slot':6,'config_id':80116}]
    other=entity(3,2,30000,hero=175);other['client_skills']=[{'core_slot':6,'config_id':80104 if extra_smite else 80103}]
    f['entities'].append(other)
    return f


def role_config(role=1):
    c=json.loads((ROOT/'configs/native_role_reward.json').read_text(encoding='utf-8'))
    c.update(role_id=role,income_weight=1.0 if role==1 else .35)
    return c


class RoleTrainingTests(unittest.TestCase):
    def test_unique_smite_and_ambiguous_role_stay_separate(self):
        tracker=RoleTracker('jungle')
        for t in (100,600):self.assertEqual(tracker.observe(role_frame(t)),set())
        self.assertEqual(tracker.observe(role_frame(1100)),{(2,1,107,2)})
        self.assertFalse(tracker.report()['role_verified'])
        self.assertEqual(tracker.observe(role_frame(1600,True)),set())
        self.assertEqual(tracker.report()['status'],'unknown_record_only')

    def test_focus_does_not_mix_other_roles_and_roundtrips(self):
        model=OpponentLearner(2,focus_role='jungle')
        rows=[]
        for i in range(10):
            f=role_frame(100+500*i);f['entities'][1]['position_raw'][0]+=i*100
            rows.extend(model.observe(f))
        self.assertGreater(model.updates,0)
        self.assertEqual({tuple(r['actor_identity']) for r in rows},{(2,1,107,2)})
        self.assertTrue(all(r['focus_role']=='jungle' for r in rows))
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'model.npz';model.save(path);loaded=OpponentLearner.load(path)
            self.assertEqual(loaded.focus.role,'jungle');self.assertEqual(loaded.updates,model.updates)
            self.assertEqual(loaded.focus.report()['status'],'unknown_record_only')
            np.testing.assert_array_equal(loaded.weights,model.weights)

    def test_support_requires_sustained_distinct_behavior_and_resets_each_match(self):
        tracker=RoleTracker('roam')
        def sample(i):
            f=frame(100+i*500);f['entities'][0]['position_raw'][0]=3000+i*20
            support=entity(2,2,1000+i*20,hero=175)
            carry=entity(3,2,2500+i*20,hero=133)
            jungle=entity(4,2,50000,hero=107)
            for a,skill,gold in ((support,80103,1000+i*3),(carry,80115,1000+i*10),(jungle,80116,1000+i*10)):
                a['client_skills']=[{'core_slot':6,'config_id':skill}]
                a['client_values']={'incoming_gold':gold}
            f['entities']=[f['entities'][0],support,carry,jungle]
            return f
        for i in range(60):self.assertEqual(tracker.observe(sample(i)),set())
        for i in range(60,65):tracker.observe(sample(i))
        self.assertEqual(tracker.assignment,(2,1,175,2))
        self.assertIn('low_income',tracker.basis)
        self.assertEqual(tracker.observe(sample(0)),set())
        self.assertEqual(tracker.report()['status'],'unknown_record_only')

    def test_unrelated_utility_events_are_archived_without_training(self):
        model=UtilityLearner();before=utility_fixtures.sample()
        model.learning_identities={identity(before['entities'][0])};model.observe(before)
        after=utility_fixtures.sample(600)
        after['entities'][1]['client_skills'][1].update(cooldown_ms=100000,is_cd_ready=False)
        events=model.observe(after)
        self.assertEqual(len(events),1);self.assertFalse(events[0]['used_for_learning'])
        self.assertEqual(model.opponent_positives.sum(),0)

    def test_support_follows_ally_without_attacking_it(self):
        config=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        binding={'slot_id':'roam','role_id':4,'hero_id':166,'opponent_focus_role':'roam'}
        policy=BotPolicy(binding,config['touch_profiles']['standard1600'],OpponentLearner(focus_role='roam'))
        f=frame();f['entities'][1]['position_raw'][0]=50000
        ally=entity(3,1,3000);ally['relation_to_self']='ally';f['entities'].append(ally)
        policy.decide(f);f['match_clock']['logic_tick_ms']=600;f['host_receive_perf_ns']=time.monotonic_ns()
        row=policy.decide(f)
        self.assertEqual(row['operation'],'NOOP');self.assertEqual(row['macro'],'assist_ally')
        self.assertIn('without_attacking_ally',row['reason'])

    def test_start_gate_ignores_old_matches_and_waits_for_advancing_clock(self):
        gate=FreshMatchGate(True)
        self.assertFalse(gate.consider(frame(90000)));self.assertFalse(gate.consider(frame(100)))
        self.assertFalse(gate.consider(frame(100)));self.assertTrue(gate.consider(frame(600)))
        self.assertTrue(gate.consider(frame(90000)))

    def test_role_reward_does_not_pay_for_stationary_proximity_or_oscillation(self):
        c=role_config();reward=NativeReward(c)
        p,b=reward_fixtures.sample_pair();monster=entity(4,0,10000,hero=900)
        monster.update(kind='resources',actor_type_raw=1)
        p['frame']['entities'].append(monster);b['entities'].append(deepcopy(monster))
        fixed=reward.transition(p,b)
        self.assertLessEqual(fixed['components']['jungle_objective_potential'],0)
        b['entities'][0]['position_raw'][0]=1000
        approach=reward.transition(p,b)['components']['jungle_objective_potential']
        back={'frame':b,'label':p['label'],'dispatch':p['dispatch']};end=deepcopy(p['frame'])
        end['match_clock']['logic_tick_ms']=1100
        retreat=reward.transition(back,end)['components']['jungle_objective_potential']
        self.assertLessEqual(approach+c['shaping_gamma']*retreat,0)

    def test_tower_exposure_is_negative_and_exit_is_not_penalized(self):
        p,b=reward_fixtures.sample_pair();tower=entity(7,2,5000)
        tower.update(kind='resources',actor_type_raw=2)
        p['frame']['entities'].append(tower);b['entities'].append(deepcopy(tower))
        reward=NativeReward(role_config())
        self.assertAlmostEqual(reward.transition(p,b)['components']['enemy_tower_exposure_proxy'],-.075)
        b['entities'][0]['position_raw'][0]=-30000
        self.assertNotIn('enemy_tower_exposure_proxy',reward.transition(p,b)['components'])

    def test_roam_income_weight_and_actual_assist_stays_unknown(self):
        p,b=reward_fixtures.sample_pair();b['entities'][0]['client_values']['incoming_gold']+=100
        row=NativeReward(role_config(4)).transition(p,b)
        self.assertAlmostEqual(row['components']['income'],.035)
        self.assertIn('assist_credit',row['unknown_components'])

    def test_verified_outcome_targets_existing_transition_and_unknown_or_gap_rejected(self):
        p,b=reward_fixtures.sample_pair();row=NativeReward(role_config()).transition(p,b)
        row.update(role_id=1,source_run='test',agent='jungle')
        episode={'scope':[1,99],'first_tick_ms':100,'last_tick_ms':600,'self_camp':1,
            'winner':2,'outcome_source':'repeated_defeat_screen_template'}
        terminal=NativeReward(role_config()).terminal(episode)
        self.assertTrue(attach_outcome([row],terminal));self.assertFalse(attach_outcome([row],terminal))
        model=NativeActorValue()
        for parameter in model.parameters():parameter.data.zero_()
        targets,_=discounted_targets([row],model)
        self.assertAlmostEqual(float(targets[0]),row['reward']+.99*(-5),places=5)
        plain=deepcopy(row);plain.pop('outcome_target')
        bad=deepcopy(terminal);bad['episode']['last_tick_ms']=10000
        self.assertFalse(attach_outcome([plain],bad))
        bad=deepcopy(terminal);bad['episode']['scope']=[2,99]
        self.assertFalse(attach_outcome([plain],bad))

    def test_role_live_reward_exact_replay_and_gate_before_game(self):
        config=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        config.update(native_candidate=None,navigation=None,end_screen=None,decision_hz=1000,
            native_reward_config='configs/native_role_reward.json',require_fresh_match_start=True)
        binding=deepcopy(config['agents'][1]);binding.update(hero_id=166,opponent_focus_role='jungle')
        binding.pop('model',None);binding.pop('utility_model',None)
        stop=threading.Event();index=0
        def pull(*args,**kwargs):
            nonlocal index
            f=role_frame(100+index*500 if index>=2 else 90000+index*500)
            f['entities'][0]['client_values']={'incoming_gold':1000+index*10,'level':3}
            index+=1
            if index==20:stop.set()
            return f,[b'wire']*4
        with tempfile.TemporaryDirectory() as temporary,patch('hok_ai.bot_match.GameClient') as client,patch('hok_ai.bot_match.AdbTouch') as touch:
            root=Path(temporary);config['stop_file']=str(root/'STOP_TEST')
            client.return_value.__enter__.return_value.pull_with_core.side_effect=pull
            touch.return_value.dispatch.side_effect=lambda label,**kw:{'executed':label['operation']!='NOOP'}
            touch.return_value.close.return_value=[]
            result=run_agent(config,binding,root/'jungle',10,True,stop)
            self.assertEqual(result['status'],'completed');self.assertGreater(result['reward']['transitions'],0)
            rows,report=replay_agent(root,binding,role_config(),root/'replay.jsonl')
            self.assertEqual(report['live_reward_rows_exact_match'],20)
            self.assertTrue(all(r['schema']=='native-reward-v2-role' for r in rows))
            operations=[json.loads(s) for s in (root/'jungle/operations.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertFalse(any(r['dispatch']['executed'] for r in operations[:3]))

    def test_prefix_outcome_update_trains_without_duplicating_or_rewriting_cached_transitions(self):
        config=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        config.update(native_candidate=None,navigation=None,end_screen=None,decision_hz=1000,
            native_reward_config='configs/native_role_reward.json')
        binding=deepcopy(config['agents'][1]);binding.update(hero_id=166,opponent_focus_role='jungle')
        binding.pop('model',None);binding.pop('utility_model',None);config['agents']=[binding]
        stop=threading.Event();index=0
        def pull(*args,**kwargs):
            nonlocal index
            f=role_frame(100+index*500)
            f['entities'][0]['client_values']={'incoming_gold':1000+index*10,'level':3}
            for actor in f['entities']:actor['position_raw'][0]+=index*700
            index+=1
            if index==130:stop.set()
            return f,[b'wire']*4
        with tempfile.TemporaryDirectory() as temporary,patch('hok_ai.bot_match.GameClient') as client,patch('hok_ai.bot_match.AdbTouch') as touch:
            root=Path(temporary);source=root/'source';source.mkdir();config['stop_file']=str(root/'STOP_TEST')
            (source/'config.json').write_text(json.dumps(config),encoding='utf-8')
            client.return_value.__enter__.return_value.pull_with_core.side_effect=pull
            touch.return_value.dispatch.side_effect=lambda label,**kw:{'executed':label['operation']!='NOOP'}
            touch.return_value.close.return_value=[]
            self.assertEqual(run_agent(config,binding,source/'jungle',10,True,stop)['status'],'completed')
            manifest=source/'jungle/matches/000001/manifest.json'
            value=json.loads(manifest.read_text(encoding='utf-8'));value['status']='open'
            manifest.write_text(json.dumps(value),encoding='utf-8')
            state={'processed':{},'caches':[]};output=root/'worker'
            self.assertTrue(process_batch(source,output,state,[],device='cpu',epochs=1,checkpoint_frames=32))
            streams,_=combined_caches(state['caches']);before=sum(map(len,streams))
            raw=(Path(state['caches'][0])/'rewards-0-jungle.jsonl').read_bytes()
            value['status']='closed'
            episode={'scope':[1,99],'first_tick_ms':100,'last_tick_ms':64600,'self_camp':1,'winner':2,
                'outcome_source':'repeated_defeat_screen_template'}
            value['outcome']={'type':'outcome',**NativeReward(role_config()).terminal(episode)}
            manifest.write_text(json.dumps(value),encoding='utf-8')
            self.assertTrue(process_batch(source,output,state,[],device='cpu',epochs=1))
            streams,_=combined_caches(state['caches'])
            self.assertEqual(sum(map(len,streams)),before)
            self.assertEqual(sum('outcome_target' in r for rows in streams for r in rows),1)
            self.assertEqual((Path(state['caches'][0])/'rewards-0-jungle.jsonl').read_bytes(),raw)
            report=json.loads((output/'batch-000002/candidate/evaluation.json').read_text(encoding='utf-8'))
            self.assertTrue(report['terminal_outcome_credit_assigned'])


if __name__=='__main__':unittest.main()
