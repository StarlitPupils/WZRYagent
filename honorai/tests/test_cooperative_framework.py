import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import numpy as np
import torch
from unittest.mock import patch

from hok_ai.bot_observation import actors,identity
from hok_ai.observation_views import NativeFrame
from hok_ai.bot_team import TeamCoordinator,team_reward,HEROES
from hok_ai.bot_tower_guard import TowerGuard
from hok_ai.bot_team_data import TeamReplayWriter,TeamDataset,encode_team,macro_teacher
from hok_ai.bot_team_training import fit_team,windows,splits
from hok_ai.bot_cooperative import CooperativeActorCritic,model_hash,joint_statistics,generalized_advantage,mappo_update
from test_bot_match import frame,entity

ROSTER=[{'role_id':i,'hero_id':h} for i,h in enumerate(HEROES)]

def sample(n=0):
    f=frame(100+n*500);f['sequence']=1+n;rows=[]
    for role,hero in enumerate(HEROES):
        a=entity(role+1,1,role*15000+100+n*100,role*7000,hero);a['relation_to_self']='self' if role==0 else 'ally'
        a['client_values']={'incoming_gold':1000+n*10,'level':3};rows.append(a)
        b=entity(role+11,2,50000+role*1000,50000,hero);b['relation_to_self']='enemy';rows.append(b)
    f['entities']=rows;return f

def operation(f):
    return {'learning_active':True,'dispatch':{'executed':True},'label':{
        'source_sequence':f['sequence'],'action':'MOVE','operation':'JOYSTICK','actor_identity':list(identity(f['entities'][0])),
        'world_direction':[1.,0.],'macro':'advance_lane'}}

def write(directory,count=100,allowed=None):
    with TeamReplayWriter(directory,ROSTER,{'slot_id':'clash','role_id':0},source_run='fixture-team',episode_index=1,chunk_rows=16,allowed_sequences=allowed) as writer:
        for n in range(count):
            f=sample(n);writer.observe(f,operation(f))


class CooperativeDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_native_frame_cache_is_unrecorded_and_deepcopy_rebuilds(self):
        original=sample();f=NativeFrame(original)
        first=actors(f);first.clear()
        self.assertEqual(len(actors(f)),10)
        self.assertEqual(json.loads(json.dumps(f)),original)
        duplicate=copy.deepcopy(f)
        self.assertIsNone(duplicate._actor_view)
        duplicate['entities'][0]['game_object_id']=99
        self.assertNotEqual(identity(actors(duplicate)[0]),identity(actors(f)[0]))

    def test_cached_features_are_exact_and_caller_mutation_is_isolated(self):
        from hok_ai.bot_rich_features import rich_features
        plain=sample();native=NativeFrame(plain);own=plain['entities'][0]
        expected=rich_features(plain,own);first=rich_features(native,own)
        np.testing.assert_array_equal(expected,first)
        first[:]=999
        np.testing.assert_array_equal(rich_features(native,own),expected)
        self.assertEqual(json.loads(json.dumps(native)),plain)

    def test_team_income_is_one_team_event_not_sum_of_account_rewards(self):
        reward=team_reward(sample(0),sample(1))
        self.assertTrue(reward['valid']);self.assertAlmostEqual(reward['components']['team_income'],.01)
        self.assertFalse(reward['causal_credit_verified'])
        b=sample(1);b['session_id']=9
        self.assertFalse(team_reward(sample(),b)['valid'])

    def test_support_escorts_farm_and_coordinator_leaves_jungle_final_gate(self):
        f=sample();tower=TowerGuard();tower.observe(f,f['entities'][0])
        plan=TeamCoordinator(ROSTER).plan(f,tower)
        self.assertEqual(plan[4]['macro'],'assist');self.assertEqual(plan[4]['target_identity'][0],4)
        self.assertEqual(plan[1]['macro'],'farm');self.assertIsNone(plan[1]['target_identity'])
        self.assertFalse(plan[4]['cross_client_match_verified'])

    def test_five_account_configuration_has_distinct_devices_and_arthur_binding(self):
        from hok_ai.bot_match import validate_config,ROOT
        config=json.loads((ROOT/'configs/bot_five_role_cooperative_20261020.json').read_text(encoding='utf-8'))
        bindings=validate_config(config);self.assertEqual(len(bindings),5)
        arthur=next(b for b in bindings if b['role_id']==0)
        self.assertEqual((arthur['hero_id'],arthur['vm_index'],arthur['serial'],arthur['port']),(166,3,'127.0.0.1:16480',18772))

    def test_unapplied_farm_advice_does_not_mislabel_a_real_jungle_gank(self):
        self.assertEqual(macro_teacher({'macro':'gank_hero','team_intent':{'macro':'farm'}}),'fight')
        self.assertEqual(macro_teacher({'macro':'advance_lane','decision_source':'team_role_assignment','target_identity':[1,2,3,2],
            'team_intent':{'macro':'fight','target_identity':[1,2,3,2]}}),'fight')

    def test_stuck_detection_time_window_still_operates_at_three_hertz(self):
        from hok_ai.bot_policy import BotPolicy
        from hok_ai.bot_learning import OpponentLearner
        from hok_ai.bot_match import ROOT
        cfg=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        policy=BotPolicy({'slot_id':'clash','role_id':0,'hero_id':166},cfg['touch_profiles']['standard1600'],OpponentLearner())
        attempts=[]
        for n in range(20):
            f=frame(100+n*330);f['entities'][1]['position_raw']=[20000,0,0]
            attempts.append(policy.decide(f))
        indices=[n for n,label in enumerate(attempts) if label.get('stuck_window_detected')]
        self.assertTrue(indices);self.assertGreaterEqual(indices[0]*330,2500)

    def test_missing_arthur_is_masked_and_not_replaced_with_another_hero(self):
        f=sample();f['entities']=[e for e in f['entities'] if not(e['camp']==1 and e['presentation_config_id']==166)]
        result=encode_team(f,ROSTER)
        self.assertFalse(result['present'][0]);self.assertIsNone(result['signature'][0]);self.assertEqual(float(result['local'][0].sum()),0.)

    def test_four_role_teammates_keep_independent_known_action_masks(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'a';write(root)
            data=TeamDataset([root]);batch=data.fetch([0,20,45,80])
            self.assertTrue(batch['action_known'][:,0].all());self.assertFalse(batch['action_known'][:,1:].any())
            self.assertLessEqual(len(data.cache),2)
            self.assertTrue(np.isfinite(batch['local']).all())
            shutil.copytree(root,Path(d)/'duplicate')
            with self.assertRaisesRegex(ValueError,'Duplicate'):TeamDataset([root,Path(d)/'duplicate'])

    def test_changed_chunk_fails_hash_verification(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'a';write(root,30)
            p=next(root.glob('*.npz'));p.write_bytes(p.read_bytes()+b'changed')
            with self.assertRaisesRegex(ValueError,'hash'):TeamDataset([root])

    def test_verified_action_quarantine_keeps_features_reward_and_recorded_labels(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);write(root/'data',30);original=TeamDataset([root/'data'])
            overlay=root/'exclusions.json'
            item={'transition':original.metadata[4],'role_id':0,'action':'MOVE','reason':'test_only_verified_invalid_target'}
            overlay.write_text(json.dumps({'schema':'native-team-action-exclusions-v1','actions':[item]}))
            filtered=TeamDataset([root/'data'],action_exclusions=overlay)
            a=original.fetch([3,4,5,-1]);b=filtered.fetch([3,4,5,-1])
            for key in a:
                if key not in ('action_known','direction_known','macro_known'):np.testing.assert_array_equal(a[key],b[key])
            for key in ('action_known','direction_known','macro_known'):
                expected=a[key].copy();expected[1,0]=False;np.testing.assert_array_equal(b[key],expected)
            item['action']='ATTACK';overlay.write_text(json.dumps({'schema':'native-team-action-exclusions-v1','actions':[item]}))
            with self.assertRaisesRegex(ValueError,'differs'):TeamDataset([root/'data'],action_exclusions=overlay).fetch([4])
            item['transition']={**item['transition'],'from_sequence':9999}
            overlay.write_text(json.dumps({'schema':'native-team-action-exclusions-v1','actions':[item]}))
            with self.assertRaisesRegex(ValueError,'unavailable'):TeamDataset([root/'data'],action_exclusions=overlay)

    def test_incremental_prefix_skips_features_and_preserves_selected_transitions(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);write(root/'full',40)
            allowed={20,21,35}
            with patch('hok_ai.bot_team_data.encode_team',wraps=encode_team) as encode:
                write(root/'tail',40,allowed)
            # Adjacent selected transitions share one encoding. Older frames
            # and the unused trailing frames need no team feature encoding.
            self.assertEqual(encode.call_count,5)
            full=TeamDataset([root/'full']);tail=TeamDataset([root/'tail'])
            chosen=[i for i,row in enumerate(full.metadata) if row['to_sequence'] in allowed]
            self.assertEqual(tail.metadata,[full.metadata[i] for i in chosen])
            expected=full.fetch(chosen);actual=tail.fetch(range(len(chosen)))
            for key in expected:np.testing.assert_array_equal(actual[key],expected[key])

    def test_empty_incremental_selection_preserves_outcome_without_feature_encoding(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with patch('hok_ai.bot_team_data.encode_team',wraps=encode_team) as encode:
                with TeamReplayWriter(root/'late',ROSTER,{'slot_id':'clash','role_id':0},source_run='fixture-team',episode_index=1,allowed_sequences=set()) as writer:
                    f=sample(0);writer.seed(f,operation(f)['label'],operation(f)['dispatch'])
                    for n in range(1,5):
                        f=sample(n);writer.observe(f,operation(f))
                    writer.set_outcome({'valid':True,'terminal':True,'reward':5.,'episode':{'scope':[1,99],
                        'self_camp':1,'winner':1,'outcome_source':'verified_fixture_only','last_tick_ms':f['match_clock']['logic_tick_ms']+500}})
                self.assertEqual(encode.call_count,0)
            manifest=json.loads((root/'late/manifest.json').read_text())
            self.assertEqual(manifest['rows'],0)
            self.assertEqual(manifest['outcome_credit']['transition']['to_sequence'],5)

    def test_excluded_prefix_still_rejects_invalid_hero_population(self):
        with tempfile.TemporaryDirectory() as d:
            with TeamReplayWriter(Path(d)/'a',ROSTER,{'slot_id':'clash','role_id':0},source_run='fixture-team',episode_index=1,allowed_sequences=set()) as writer:
                f=sample();f['entities'].append(entity(99,1,0,0,999))
                with self.assertRaisesRegex(ValueError,'hero population'):writer.observe(f,operation(f))

    def test_late_verified_outcome_updates_existing_transition_once(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);write(root/'a',50)
            with TeamReplayWriter(root/'late',ROSTER,{'slot_id':'clash','role_id':0},source_run='fixture-team',episode_index=1,allowed_sequences=set()) as writer:
                for n in range(50):
                    f=sample(n);writer.observe(f,operation(f))
                writer.set_outcome({'valid':True,'terminal':True,'reward':5.,'episode':{'scope':[1,99],
                    'self_camp':1,'winner':1,'outcome_source':'verified_fixture_only','last_tick_ms':f['match_clock']['logic_tick_ms']+500}})
            data=TeamDataset([root/'a',root/'late']);last=data.fetch([48])
            self.assertEqual(len(data.credits),1);self.assertTrue(last['terminal'][0]);self.assertAlmostEqual(float(last['reward'][0]),5.01,places=5)

    def test_windows_do_not_cross_split_or_identity_or_view_boundaries(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'a';write(root)
            data=TeamDataset([root]);parts,_=splits(data)
            layout,score=windows(parts['train'],data.metadata)
            scored=layout[score].tolist();self.assertEqual(sorted(scored),sorted(parts['train']))
            self.assertEqual(len(scored),len(set(scored)))
            self.assertTrue(all(i in parts['train'] for i in layout.ravel() if i>=0))

    def test_cpu_offline_training_changes_weights_and_retains_missing_role_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);write(root/'data',100)
            overlay=root/'exclusions.json';metadata=TeamDataset([root/'data']).metadata[4]
            overlay.write_text(json.dumps({'schema':'native-team-action-exclusions-v1','actions':[{
                'transition':metadata,'role_id':0,'action':'MOVE','reason':'fixture_only_verified_invalid_target'}]}))
            report=fit_team([root/'data'],root/'model',device='cpu',epochs=1,batch_size=8,action_exclusions=overlay)
            self.assertTrue(report['parameters_changed']);self.assertFalse(report['all_five_controlled_roles_observed'])
            self.assertEqual(report['missing_controlled_role_ids'],[1,2,3,4])
            self.assertFalse(report['on_policy_MAPPO_performed']);self.assertFalse(report['controls_device'])
            self.assertEqual(report['before']['train']['known_actions_by_role'][0],report['samples']['train']-1)
            self.assertEqual(report['action_exclusions']['excluded_known_actions'],1)
            self.assertEqual((root/'model/action-exclusions.json').read_bytes(),overlay.read_bytes())
            continued=fit_team([root/'data'],root/'continued',device='cpu',epochs=1,batch_size=8,
                action_exclusions=overlay,initial_checkpoint=root/'model/candidate.pt')
            self.assertIsNotNone(continued['warm_start']);self.assertFalse(continued['optimizer_restored'])
            self.assertGreater(continued['gradient_updates'],0)
            self.assertEqual(continued['samples'],report['samples'])
            self.assertFalse(continued['controls_device']);self.assertFalse(continued['on_policy_MAPPO_performed'])

    def test_automatic_cooperative_training_preserves_configured_action_quarantine(self):
        from hok_ai.bot_match_training import cooperative_if_due
        with tempfile.TemporaryDirectory() as d,patch('hok_ai.bot_match_training.training_budget',return_value={'ready':True}),patch('hok_ai.bot_team_training.fit_team') as train:
            train.return_value={'samples':{},'missing_controlled_role_ids':[],'after':{'test':{}}}
            result=cooperative_if_due([],Path(d),3,{'enabled':True,'history_datasets':['fixture-data'],
                'action_exclusions':'fixture-exclusions.json'},Path(d),'cpu')
            self.assertEqual(result['status'],'trained')
            train.assert_called_once_with(['fixture-data'],Path(d)/'cooperative-candidate',device='cpu',epochs=20,batch_size=32,
                action_exclusions='fixture-exclusions.json')


class CooperativeNetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def data(self):
        return {'local':torch.randn(2,4,5,128),'present':torch.ones(2,4,5,dtype=torch.bool),
            'entities':torch.randn(2,4,10,128),'entity_present':torch.ones(2,4,10,dtype=torch.bool),
            'entity_side':torch.tensor([1]*5+[2]*5).expand(2,4,10)}

    def test_actors_do_not_read_other_role_features_and_future_frames(self):
        model=CooperativeActorCritic().eval();data=self.data()
        with torch.no_grad():
            a=model(**data);data['local'][:,:,0]+=100;b=model(**data)
            torch.testing.assert_close(a['action'][:,:,1:],b['action'][:,:,1:])
            data=self.data();a=model(**data);data['local'][:,3]+=100;b=model(**data)
            torch.testing.assert_close(a['action'][:,:3],b['action'][:,:3])

    def test_actor_only_step_preserves_independent_recurrent_outputs(self):
        from unittest.mock import patch
        model=CooperativeActorCritic().eval();data=self.data()
        data['present'][:,1,2]=False
        with torch.no_grad():
            expected=model(**data)
            with patch.object(model,'critic',side_effect=AssertionError('Actor used critic')):
                steps=[];state=None
                for tick in range(4):
                    step=model.actor_sequence(data['local'][:,tick:tick+1],data['present'][:,tick:tick+1],state)
                    state=step['state'];steps.append(step)
                for key in ('action','macro','direction'):
                    torch.testing.assert_close(torch.cat([row[key] for row in steps],dim=1),expected[key])
                torch.testing.assert_close(state,expected['state'])
                self.assertEqual(steps[1]['state'][:,2].count_nonzero().item(),0)

    def test_critic_uses_team_tokens_and_all_missing_masks_stay_finite(self):
        model=CooperativeActorCritic().eval();data=self.data()
        with torch.no_grad():
            a=model(**data);data['entities']+=10;b=model(**data)
            self.assertFalse(torch.allclose(a['value'],b['value']))
            data['entity_present'][:]=False;data['present'][:]=False;c=model(**data)
            self.assertTrue(torch.isfinite(c['value']).all());self.assertEqual(float(c['state'].abs().sum()),0.)

    def test_unknown_end_bootstraps_but_verified_terminal_does_not(self):
        reward=torch.ones(1,2);value=torch.zeros(1,2);following=torch.full((1,2),10.)
        adv,returns=generalized_advantage(reward,value,following,torch.tensor([[False,True]]),torch.zeros(1,2,dtype=torch.bool),torch.full((1,2),500.))
        torch.testing.assert_close(returns,torch.tensor([[10.9,1.]]))

    def test_rule_data_rejected_and_recomputed_synthetic_joint_policy_can_update(self):
        model=CooperativeActorCritic();behavior=copy.deepcopy(model);data=self.data()
        data.update(next_entities=data['entities'].clone(),next_entity_present=data['entity_present'].clone(),next_entity_side=data['entity_side'].clone(),
            reward=torch.randn(2,4)*.1,terminal=torch.zeros(2,4,dtype=torch.bool))
        with self.assertRaisesRegex(ValueError,'on-policy'):mappo_update(model,behavior,{'origin':'rule_replay'})
        with torch.no_grad():
            old=behavior(**{k:data[k] for k in self.data()});actions=old['action'].argmax(-1)
            directions=old['direction'].argmax(-1);macros=old['macro'].argmax(-1)
            availability=torch.ones_like(old['action'],dtype=torch.bool);used=actions==1;macro_used=torch.zeros_like(used)
            logp,_=joint_statistics(old,actions,directions,macros,availability,used,macro_used)
        rollout={'origin':'synthetic_test','joint_match_verified':True,'behavior_sha256':model_hash(behavior),'data':data,
            'policy_used':torch.ones_like(used),'safety_overridden':torch.zeros_like(used),'actions':actions,'directions':directions,'macros':macros,
            'availability':availability,'direction_used':used,'macro_used':macro_used,'old_logp':logp,'old_value':old['value'],
            'continuation':torch.tensor([[True,True,True,False]]).expand(2,4),'dt_ms':torch.full((2,4),500.)}
        bad=copy.deepcopy(rollout);bad['old_logp'][0,0,0]+=.1
        with self.assertRaisesRegex(ValueError,'log-probability'):mappo_update(model,behavior,bad,allow_synthetic=True)
        report=mappo_update(model,behavior,rollout,epochs=1,allow_synthetic=True)
        self.assertNotEqual(report['behavior_sha256'],report['after_sha256']);self.assertTrue(report['synthetic_test_only'])


if __name__=='__main__':unittest.main()
