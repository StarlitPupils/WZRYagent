import copy
import unittest
from hok_ai.operation_alignment import StateEnvelopeBuilder
from hok_ai.request_reward_alignment import RequestRewardLedger, project_reward_state
from hok_ai.shared_command_alignment import SharedCommandStateIndex
from test_operation_alignment import CONTEXT,frame,actor
from test_shared_command_alignment import command


def full_states():
    builder=StateEnvelopeBuilder(CONTEXT,mode='spectator');result=[]
    for i,number in enumerate((10,12)):
        f=frame(number*66);f['match_clock'].update(frame_number=number,paused=False);f['entities']=[]
        for camp in (1,2):
            for j in range(5):
                a=actor(1+j if camp==1 else 11+j,166+j,camp)
                a.update(position_raw=[j*100,0,camp*1000],placement_hint='world_coordinate_candidate',
                         hp=1000-i*20,max_hp=1000,client_control={'is_dead':False},
                         client_values={'incoming_gold':1000+i*10})
                f['entities'].append(a)
        result.append(builder.wrap(f,i*10,i*10+5))
    return result


class RequestRewardTests(unittest.TestCase):
    def test_exact_projection_keeps_reward_and_alignment_and_source_unchanged(self):
        source=full_states();before=copy.deepcopy(source)
        projected=[project_reward_state(s) for s in source]
        self.assertEqual(SharedCommandStateIndex(source).align(command()),SharedCommandStateIndex(projected).align(command()))
        audit=RequestRewardLedger(source);row=audit.observe(command())
        self.assertTrue(row['state_link_verified']);self.assertEqual(source,before)
        reward=audit.rewards[row['reward_observation_ref']]['observation']
        self.assertTrue(reward['valid']);self.assertFalse(reward['partial_observation'])
        self.assertAlmostEqual(reward['components']['team_income'],.01)
        self.assertFalse(row['offline_rl_training_enabled']);self.assertFalse(row['causal_reward_verified'])

    def test_repeated_requests_share_reward_window_instead_of_summing_income(self):
        audit=RequestRewardLedger(full_states());a=audit.observe(command());b=audit.observe(command())
        self.assertEqual(a['reward_observation_ref'],b['reward_observation_ref'])
        self.assertEqual(audit.summary()['valid_observed_reward_windows'],1)
        self.assertEqual(audit.summary()['counts']['requests'],2)

    def test_future_queue_and_changed_target_are_not_execution_evidence(self):
        audit=RequestRewardLedger(full_states());c=command(1000);c['execution_verified']=True
        row=audit.observe(c);self.assertFalse(row['state_link_verified']);self.assertIsNone(row['reward_observation_ref'])
        self.assertFalse(row['request_execution_verified']);self.assertFalse(row['absence_is_noop'])

    def test_missing_pause_flag_does_not_become_unpaused(self):
        source=full_states();source[0]['frame']['match_clock'].pop('paused')
        ledger=RequestRewardLedger(source);row=ledger.observe(command())
        self.assertEqual(ledger.rewards[row['reward_observation_ref']]['observation'],
                         dict(valid=False,reason='pause_state_unknown'))

    def test_missing_compact_reward_fields_stay_unknown_and_opposite_camps_separate(self):
        source=full_states()
        for s in source:
            for a in s['frame']['entities']:
                for field in ('hp','max_hp','client_values','client_control'):a.pop(field)
        audit=RequestRewardLedger(source);row=audit.observe(command())
        self.assertTrue(row['state_link_verified'])
        self.assertFalse(audit.rewards[row['reward_observation_ref']]['observation']['valid'])
        audit=RequestRewardLedger(full_states());a=audit.observe(command())
        c=command();c['actor_identity']=[11,3,166,2];b=audit.observe(c)
        self.assertNotEqual(a['reward_observation_ref'],b['reward_observation_ref'])
        self.assertEqual(len(audit.rewards),2)
