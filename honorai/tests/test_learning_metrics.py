from copy import deepcopy
import unittest,json,tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from test_bot_match import frame,entity
from test_bot_observer import example_rows
from hok_ai.learning_metrics import MatchMetrics,effect_coordination,scan_matches
from hok_ai.bot_storage import open_binary
from hok_ai.bot_observer_training import evaluate,make_windows,role_weights,losses,tensor_batch,add_motion_history
from hok_ai.neural_readiness import assess
from hok_ai.neural_shadow import queries,committed_tail,world_direction


class MetricsTests(unittest.TestCase):
    def test_curated_shadow_uses_original_sample_offsets_and_rejects_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            original=Path(tmp)/'original';source=Path(tmp)/'curated'
            directory=source/'observer';match=directory/'matches/000001';match.mkdir(parents=True)
            (original/'observer').mkdir(parents=True)
            row=example_rows(1)[0];tick=row['source_sequence'];f=frame(tick)
            raw=(json.dumps(row)+'\n').encode();padding=b'\n'*4096
            with open_binary(directory/'observations.jsonl.zst','xb') as stream:
                stream.write((json.dumps(f)+'\n').encode());end=stream.tell()
            with open_binary(directory/'demonstrations.jsonl.zst','xb') as stream:stream.write(raw)
            original_samples=original/'observer/demonstrations.jsonl.zst'
            with open_binary(original_samples,'xb') as stream:stream.write(padding+raw)
            index={'run_row':0,'source_sequence':tick,'offsets':{'observations':[0,end],
                'demonstrations':[len(padding),len(padding)+len(raw)]}}
            (match/'index.jsonl').write_text(json.dumps(index)+'\n',encoding='utf-8')
            (match/'manifest.json').write_text(json.dumps({'records':1,'status':'closed','observer_match_id':'m'}))
            (source/'config.json').write_text(json.dumps({'curated_from':str(original)}))
            tail=committed_tail(source,allow_closed=True)
            self.assertEqual(tail[2],[row])
            # A committed range beyond the original journal is corruption, not no action.
            index['offsets']['demonstrations'][1]+=1
            (match/'index.jsonl').write_text(json.dumps(index)+'\n',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'Incomplete indexed shadow sample range'):
                committed_tail(source,allow_closed=True)

    def test_shadow_incremental_index_retries_partial_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp);directory=source/'observer';match=directory/'matches/000001';match.mkdir(parents=True)
            indices=[]
            with open_binary(directory/'observations.jsonl.zst','xb') as observations,open_binary(directory/'demonstrations.jsonl.zst','xb'):
                for n,tick in enumerate((100,200)):
                    start=observations.tell();observations.write((json.dumps(frame(tick))+'\n').encode());observations.flush()
                    indices.append({'run_row':n,'source_sequence':tick,'offsets':{'observations':[start,observations.tell()],'demonstrations':[0,0]}})
            (match/'manifest.json').write_text(json.dumps({'records':1,'status':'open','observer_match_id':'m'}))
            first=json.dumps(indices[0])+'\n';second=json.dumps(indices[1]);path=match/'index.jsonl'
            path.write_bytes((first+second[:20]).encode());state={}
            self.assertEqual(committed_tail(source,state=state)[1]['sequence'],100)
            self.assertEqual(state['index_offset'],len(first.encode()))
            with path.open('ab') as stream:stream.write((second[20:]+'\n').encode())
            self.assertEqual(committed_tail(source,state=state)[1]['sequence'],200)
            self.assertEqual(state['index_offset'],path.stat().st_size)

    def test_enemy_canonical_direction_is_rotated_back_to_world_coordinates(self):
        self.assertEqual(world_direction(16,2),[0.,0.])
        self.assertAlmostEqual(world_direction(8,2)[0],1.)
        self.assertAlmostEqual(world_direction(0,2)[0],-1.)
        self.assertAlmostEqual(world_direction(4,1)[1],1.)

    def test_archival_metrics_without_operation_journal_and_incremental_shadow_frontier(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp);directory=source/'observer';match=directory/'matches/000001';match.mkdir(parents=True)
            index=[]
            with open_binary(directory/'observations.jsonl.zst','xb') as observations,open_binary(directory/'demonstrations.jsonl.zst','xb') as demo:
                for n,tick in enumerate((100,200)):
                    begin=observations.tell();observations.write((json.dumps(frame(tick))+'\n').encode());observations.flush()
                    index.append({'run_row':n,'source_sequence':tick,'offsets':{'observations':[begin,observations.tell()],'demonstrations':[0,0]}})
            (match/'index.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in index),encoding='utf-8')
            (match/'manifest.json').write_text(json.dumps({'records':1,'status':'open','observer_match_id':'m'}),encoding='utf-8')
            metric=scan_matches(source)[0];self.assertEqual(metric['frames'],1)
            cached=scan_matches(source,state_directory=source/'metric-state')[0]
            manifest={'records':2,'status':'open','observer_match_id':'m'}
            (match/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            resumed=scan_matches(source,state_directory=source/'metric-state')[0]
            direct=scan_matches(source)[0]
            self.assertEqual(resumed,direct);self.assertEqual(resumed['frames'],2)
            state={};first=committed_tail(source,state=state);second=committed_tail(source,state=state)
            self.assertEqual(first[1]['sequence'],200);self.assertEqual(second[1]['sequence'],200)
            self.assertEqual(state['last_row'],1);self.assertEqual(len(state['rows']),0)

    def test_transition_denominators_death_gold_and_gap(self):
        m=MatchMetrics();f=frame(100);f['entities'][0]['client_values']={'incoming_gold':100};m.observe(f)
        f=frame(1100);f['entities'][0]['client_values']={'incoming_gold':120};m.observe(f)
        f=frame(2100);a=f['entities'][0];a['client_control']['is_dead']=True;a['hp']=0
        a['client_values']={'incoming_gold':10};m.observe(f)
        m.observe(frame(9000));r=m.report();own=r['players'][0]
        self.assertEqual(own['observed_deaths'],1);self.assertEqual(own['gold_observed_ms'],1000)
        self.assertEqual(own['gold_per_observed_minute'],1200);self.assertEqual(r['observed_contiguous_game_ms'],2000)
        self.assertIsNone(own['skill_hit_rate']);self.assertFalse(r['actual_skill_success_verified'])

    def test_pause_dedup_nonfinite_and_input_ack_are_not_success(self):
        m=MatchMetrics();f=frame(100);a=f['entities'][0];a['client_values']={'incoming_gold':float('nan')}
        f['entities'].append(deepcopy(a));m.observe(f,{'label':{'action':'MOVE'},'executed':True})
        f=frame(200);f['entities'][0]['client_values']={'incoming_gold':100};m.observe(f)
        f=frame(300);f['match_clock']['paused']=True;m.observe(f);m.observe(frame(400))
        r=m.report();self.assertEqual(len(r['players']),2);self.assertEqual(r['observed_contiguous_game_ms'],100)
        self.assertIsNone(r['players'][0]['gold_per_observed_minute']);self.assertEqual(r['operation_requests_and_acknowledgments']['acknowledged_MOVE'],1)
        self.assertFalse(r['actual_skill_success_verified'])

    def test_serialized_metrics_resume_matches_uninterrupted_tower_and_gold_metrics(self):
        before=MatchMetrics();f=frame(100);f['entities'][0]['client_values']={'incoming_gold':20};before.observe(f)
        resumed=MatchMetrics.restore(json.loads(json.dumps(before.state())))
        f=frame(300);f['entities'][0]['client_values']={'incoming_gold':50}
        tower=deepcopy(f['entities'][1]);tower.update(actor_type_raw=2,kind='organs',position_raw=[5000,0,0]);f['entities'].append(tower)
        before.observe(f);resumed.observe(f)
        self.assertEqual(before.report(),resumed.report());self.assertEqual(resumed.report()['players'][0]['tower_exclusion_fraction'],1.)

    def test_coordination_requires_shared_target_team_and_different_source(self):
        a={'match_id':'m','camp':2,'first_observed_tick_ms':100,'actor_identity':[1,1,166,2],'hero_id':166,'core_slot':2,'targets':[{'identity':[9,1,175,1]}]}
        b={**a,'first_observed_tick_ms':200,'actor_identity':[2,1,108,2],'hero_id':108}
        c={**b,'first_observed_tick_ms':300,'targets':[{'identity':[99,1,175,1]}]}
        r=effect_coordination([a,b,c]);self.assertEqual(sum(r['same_target_effect_pairs_within_2s'].values()),1)
        self.assertFalse(r['causal_coordination_verified'])

    def test_paired_metrics_use_exactly_history_eligible_subset(self):
        rows=example_rows(17);windows=make_windows(rows)
        for row in rows:row['direction_proxy']=0;row['motion_history']=[0.]*8
        rows[windows[0][-1]]['direction_proxy']=1
        rows[windows[1][-1]]['motion_history']=[1.,0.,0.,1.,0.,0.,0.,0.]
        class Fixed(nn.Module):
            def forward(self,x,*args):
                n=len(x);d=torch.zeros(n,17);d[:,0]=3
                return d,torch.zeros(n,7),torch.zeros(n,7),torch.zeros(n,3)
        r=evaluate(Fixed(),rows,windows,[0,1],torch.device('cpu'))
        self.assertEqual(r['direction_accuracy'],.5)
        self.assertEqual(r['paired_previous_direction_comparison']['samples'],1)
        self.assertEqual(r['paired_previous_direction_comparison']['model_accuracy'],1)
        self.assertEqual(r['paired_previous_direction_comparison']['model_minus_baseline'],0)
        self.assertIsNotNone(r['direction_ece_10_bins']);self.assertEqual(r['direction_change_response']['samples'],0)

    def test_balancing_uses_train_only_counts_and_weighted_gradients(self):
        rows=example_rows(25);windows=make_windows(rows)
        for w in windows:rows[w[-1]]['role_id']=5
        rows[windows[0][-1]]['role_id']=0
        weight=role_weights(rows,windows,list(range(len(windows))))
        self.assertGreater(weight[0],weight[5]);self.assertLessEqual(weight[0],4)
        b=tensor_batch(rows,windows,[0,1],torch.device('cpu'))
        outputs=(torch.zeros(2,17,requires_grad=True),torch.zeros(2,7,requires_grad=True),torch.zeros(2,7,requires_grad=True),torch.zeros(2,3,requires_grad=True))
        loss=losses(outputs,b,torch.ones(7),torch.zeros(7,dtype=torch.bool),torch.tensor([3.,1.]))
        loss.backward();self.assertAlmostEqual(float(outputs[0].grad[0].abs().sum()/outputs[0].grad[1].abs().sum()),3.,places=4)

    def test_query_excludes_current_future_labels_self_and_untrained_embedding(self):
        rows=example_rows(15);f=frame(rows[-1]['to_tick_ms']);actor=f['entities'][1]
        q=queries(rows,f,{(0,166)})
        self.assertEqual(len(q),1);self.assertIsNone(q[0][-1]['direction_proxy'])
        self.assertEqual(q[0][-1]['from_tick_ms'],rows[-1]['to_tick_ms'])
        enriched=add_motion_history(q[0]);self.assertEqual(enriched[-1]['motion_history'][3],1.)
        self.assertEqual(queries(rows,f,set()),[])
        actor['relation_to_self']='self';self.assertEqual(queries(rows,f,{(0,166)}),[])

    def test_no_neural_promotion_without_independent_evidence(self):
        r=assess({});self.assertFalse(any(r['checks'].values()));self.assertFalse(r['controls_device'])
        self.assertIn('own_hero_training_embedding_supported',r['blocked_by'])

    def test_limited_advice_does_not_require_a_future_controlled_outcome_but_requires_latency_history(self):
        part={'samples':2000,'direction_ece_10_bins':.01,
            'paired_previous_direction_comparison':{'samples':1500,'model_minus_baseline':.03},
            'paired_comparison_by_role':{str(r):{'samples':600,'model_minus_baseline':.02} for r in range(5)}}
        report={'validation':part,'test':part,'whole_match_partitioning':True,'capture_integrity':{'active':False},'checkpoint_sha256':'verified'}
        shadow={'status':'forecast_only','latency_samples':100,'frame_age_ms':100,'forecast_frame_age_p95_ms':200,'inference_p95_ms':5,'checkpoint_sha256':'verified'}
        gate=assess(report,shadow=shadow)
        self.assertTrue(gate['stage_readiness']['limited_enemy_motion_advice']);self.assertFalse(gate['stage_readiness']['broad_policy_release'])
        shadow['latency_samples']=99;self.assertFalse(assess(report,shadow=shadow)['stage_readiness']['limited_enemy_motion_advice'])
        shadow.update(latency_samples=100,checkpoint_sha256='other')
        self.assertFalse(assess(report,shadow=shadow)['stage_readiness']['limited_enemy_motion_advice'])


if __name__=='__main__':unittest.main()
