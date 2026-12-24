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

from hok_ai.bot_reward import NativeReward,ACTIONS
from hok_ai.bot_reward_training import NativeActorValue,NativeShadow,discounted_targets,train_candidate,replay_agent
from hok_ai.bot_match import run_agent
from test_bot_match import frame

ROOT=Path(__file__).resolve().parents[1]


def sample_pair(tick=600):
    a=frame(100);b=frame(tick)
    for f in (a,b):
        own=f['entities'][0];own['client_values']={'incoming_gold':1000,'gold':100,'level':3}
        own['client_control'].update(frozen=False,no_move=False)
    return {'frame':a,'label':{'action':'MOVE','world_direction':[1.,0.]},'dispatch':{'executed':True}},b


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((ROOT/'configs/native_reward.json').read_text(encoding='utf-8'))
        self.reward=NativeReward(self.config)

    def test_reward_components_and_unknown_credit(self):
        previous,after=sample_pair();own=after['entities'][0]
        own['position_raw'][0]=1000;own['client_values'].update(incoming_gold=1100,level=4);own['hp']=500
        r=self.reward.transition(previous,after)
        self.assertTrue(r['valid']);self.assertAlmostEqual(r['reward'],.1+.05-.1)
        self.assertEqual(r['direction_index'],0);self.assertIn('damage_credit',r['unknown_components'])
        self.assertFalse(r['causal_attribution_verified']);self.assertEqual(len(r['features']),32)

    def test_spending_gold_is_not_negative_income(self):
        previous,after=sample_pair();after['entities'][0]['client_values'].update(gold=0,incoming_gold=1010)
        r=self.reward.transition(previous,after);self.assertAlmostEqual(r['components']['income'],.01)

    def test_counter_reset_and_outlier_income_are_unknown(self):
        for total in (900,999999):
            previous,after=sample_pair();after['entities'][0]['client_values']['incoming_gold']=total
            r=self.reward.transition(previous,after);self.assertNotIn('income',r['components'])
            self.assertIn('income',r['unknown_components'])

    def test_death_once_and_no_healing_farm_reward(self):
        previous,after=sample_pair();after['entities'][0]['hp']=0
        after['entities'][0]['client_control']['is_dead']=True
        r=self.reward.transition(previous,after);self.assertEqual(r['components']['death'],-1.)
        previous['frame']['entities'][0]['client_control']['is_dead']=True
        previous['frame']['entities'][0]['hp']=0
        self.assertNotIn('death',self.reward.transition(previous,after)['components'])
        previous,after=sample_pair();previous['frame']['entities'][0]['hp']=100
        self.assertEqual(self.reward.transition(previous,after)['components']['self_hp_loss'],0.)

    def test_level_up_max_hp_change_is_not_damage(self):
        previous,after=sample_pair();after['entities'][0]['max_hp']=2000
        after['entities'][0]['hp']=1100
        self.assertNotIn('self_hp_loss',self.reward.transition(previous,after)['components'])

    def test_missing_components_are_unknown(self):
        previous,after=sample_pair();after['entities'][0]['client_values']=None
        after['entities'][0]['client_control'].pop('is_dead')
        r=self.reward.transition(previous,after)
        self.assertIn('income',r['unknown_components']);self.assertIn('death',r['unknown_components'])

    def test_invalid_intervals_never_cross_into_rewards(self):
        for change in ('session','actor','clock','backwards','duplicate','gap','pause','self','actor_label'):
            p,b=sample_pair()
            if change=='session':b['session_id']=2
            if change=='actor':b['entities'][0]['managed_core_sequence']=2
            if change=='clock':b['match_clock']['source_identity']=8
            if change=='backwards':b['match_clock']['logic_tick_ms']=20
            if change=='duplicate':b['match_clock']['logic_tick_ms']=100
            if change=='gap':b['match_clock']['logic_tick_ms']=9999
            if change=='pause':b['match_clock']['paused']=True
            if change=='self':b['entities']=[]
            if change=='actor_label':p['label']['actor_identity']=[999,1,166,1]
            with self.subTest(change=change):self.assertFalse(self.reward.transition(p,b)['valid'])

    def test_nonexecution_noop_and_waiting_never_train(self):
        p,b=sample_pair();p['dispatch']['executed']=False
        self.assertFalse(self.reward.transition(p,b)['valid'])
        p['dispatch']['executed']=True;p['label']['action']='NOOP'
        self.assertFalse(self.reward.transition(p,b)['valid'])
        p['label']['action']='MOVE'
        self.assertFalse(self.reward.transition(p,b,active=False)['valid'])

    def test_stationary_blocked_movement_is_not_penalized(self):
        p,b=sample_pair();r=self.reward.transition(p,b)
        self.assertAlmostEqual(r['components']['stuck'],-.01)
        b['entities'][0]['client_control']['no_move']=True
        self.assertNotIn('stuck',self.reward.transition(p,b)['components'])

    def test_structure_team_reward_requires_same_present_identity(self):
        p,b=sample_pair();structure=deepcopy(p['frame']['entities'][1])
        structure.update(game_object_id=3,kind='resources',actor_type_raw=2)
        p['frame']['entities'].append(structure)
        after=deepcopy(structure);after['hp']=500;b['entities'].append(after)
        r=self.reward.transition(p,b)
        self.assertAlmostEqual(r['components']['enemy_structure_hp_loss'],.1)
        b['entities'].pop()
        self.assertNotIn('enemy_structure_hp_loss',self.reward.transition(p,b)['components'])

    def test_terminal_evidence_and_deduplication(self):
        episode={'scope':[1,2],'first_tick_ms':0,'last_tick_ms':1000,'winner':2,'self_camp':1,
                 'outcome_source':'repeated_defeat_screen_template'}
        self.assertEqual(self.reward.terminal(episode)['reward'],-5.)
        self.assertFalse(self.reward.terminal(episode)['valid'])
        self.assertFalse(self.reward.terminal({**episode,'winner':None})['valid'])
        self.assertEqual(self.reward.report()['terminal_outcomes'],1)

    def test_config_hash_stable_and_bad_config_rejected(self):
        self.assertEqual(self.reward.config_hash,NativeReward(dict(reversed(list(self.config.items())))).config_hash)
        for key,value in (('death',1),('gold_per_unit',float('nan')),('maximum_gap_ms',0)):
            with self.assertRaises(ValueError):NativeReward({**self.config,key:value})


class NativeCandidateTests(unittest.TestCase):
    def samples(self):
        c=json.loads((ROOT/'configs/native_reward.json').read_text(encoding='utf-8'));reward=NativeReward(c);rows=[]
        for i in range(80):
            p,b=sample_pair();p['frame']['match_clock']['logic_tick_ms']=100+i*500
            b['match_clock']['logic_tick_ms']=600+i*500
            p['frame']['sequence']=i;b['sequence']=i+1
            p['label']['action']='ATTACK' if i%2 else 'MOVE'
            b['entities'][0]['client_values']['incoming_gold']+=10
            r=reward.transition(p,b);r.update(role_id=1,agent='jungle',source_run='fixture');rows.append(r)
        return rows

    def test_return_boundaries_do_not_cross_unknown_gaps(self):
        rows=self.samples()[:2];rows[0]['reward']=1.;rows[1]['reward']=100.
        rows[1]['from_sequence']=999
        values,tails=discounted_targets(rows,NativeActorValue())
        self.assertEqual(float(values[0]),1.);self.assertEqual(tails,2)

    def test_time_scaled_discount_and_local_death_boundary(self):
        rows=self.samples()[:2];rows[0]['reward']=1.;rows[1]['reward']=2.
        values,_=discounted_targets(rows,NativeActorValue())
        self.assertAlmostEqual(float(values[0]),1+.99*2,places=5)
        rows[0]['self_dead_after']=True
        values,_=discounted_targets(rows,NativeActorValue())
        self.assertEqual(float(values[0]),1.)

    def test_actual_reward_training_updates_and_checkpoint_loads(self):
        with tempfile.TemporaryDirectory() as directory:
            report=train_candidate([self.samples()],Path(directory),epochs=2)
            self.assertTrue(report['parameters_changed']);self.assertGreater(report['gradient_updates'],0)
            self.assertGreater(report['changed_parameter_norms']['value.weight'],0)
            self.assertGreater(report['changed_parameter_norms']['action.weight'],0)
            self.assertFalse(report['deployment_approved']);self.assertFalse(report['ppo_on_policy_data'])
            candidate=NativeShadow(Path(directory)/'candidate.pt')
            prediction=candidate.predict(self.samples()[0]['features'],1)
            self.assertTrue(prediction['shadow_only']);self.assertFalse(prediction['controls_device'])
            self.assertIn(prediction['action'],ACTIONS)


class LiveRewardIntegrationTests(unittest.TestCase):
    def test_runtime_reward_and_offline_replay_match_with_actual_attempts(self):
        config=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        config.pop('native_candidate',None);config.pop('end_screen',None);config.pop('navigation',None)
        binding=deepcopy(config['agents'][0]);binding.update(hero_id=166,role_id=0);binding.pop('model',None)
        frames=[]
        for i in range(8):
            p,b=sample_pair();f=p['frame'];f['sequence']=i;f['match_clock']['logic_tick_ms']=100+500*i
            f['match_clock_seconds']=(100+500*i)/1000
            f['entities'][0]['client_values']['incoming_gold']+=i*10
            f['entities'][0]['position_raw'][0]=i*100
            frames.append(f)
        stop=threading.Event();index=0
        def pull(*args,**kwargs):
            nonlocal index
            f=deepcopy(frames[index]);f['host_receive_perf_ns']=time.monotonic_ns();index+=1
            if index==len(frames):stop.set()
            return f,[b'x']*4
        with tempfile.TemporaryDirectory() as directory,patch('hok_ai.bot_match.GameClient') as client,patch('hok_ai.bot_match.AdbTouch') as touch:
            root=Path(directory);config['stop_file']=str(root/'STOP_TEST');config['decision_hz']=10
            (root/'config.json').write_text(json.dumps(config),encoding='utf-8')
            client.return_value.__enter__.return_value.pull_with_core.side_effect=pull
            touch.return_value.dispatch.side_effect=lambda label,**kw:{'executed':label['operation']!='NOOP'}
            touch.return_value.close.return_value=[{'event':'UP','pointer_down':False}]
            report=run_agent(config,binding,root/binding['slot_id'],2,True,stop)
            self.assertEqual(report['status'],'completed');self.assertGreater(report['reward']['transitions'],0)
            rows,rebuilt=replay_agent(root,binding,json.loads((root/binding['slot_id']/'reward-config.json').read_text()),root/'replay.jsonl')
            self.assertEqual(rebuilt['live_reward_rows_exact_match'],8)
            self.assertAlmostEqual(rebuilt['total_reward'],report['reward']['total_reward'])
            self.assertGreater(sum(r['components'].get('income',0) for r in rows),0)
            self.assertEqual(len(rows[0]['rich_features']),128)
            self.assertEqual(len(rows[0]['features']),32)

    def test_shadow_prediction_cannot_become_an_input_label(self):
        # Shadow API exposes observations and a controls_device=false result only.
        model=NativeActorValue()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.pt'
            from hok_ai.bot_observation import FEATURE_SCHEMA
            from hok_ai.bot_reward_training import MODEL_SCHEMA
            torch.save({'schema':MODEL_SCHEMA,'feature_schema':FEATURE_SCHEMA,'model':model.state_dict(),
                        'reward_config_hashes':['test']},path)
            result=NativeShadow(path).predict([0.]*32,4)
            self.assertFalse(result['controls_device']);self.assertTrue(result['shadow_only'])
            self.assertNotIn('operation',result);self.assertNotIn('start',result)


if __name__=='__main__':unittest.main()
