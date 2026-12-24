from copy import deepcopy
import tempfile,json,unittest
from pathlib import Path
from unittest.mock import Mock,patch
from test_bot_match import frame,ROOT
from hok_ai.bot_policy import BotPolicy
from hok_ai.bot_learning import OpponentLearner
from hok_ai.bot_observation import identity
from hok_ai.neural_motion_advice import EnemyMotionAdvice


class MotionAdviceTests(unittest.TestCase):
    def policy(self):
        config=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        binding=deepcopy(config['agents'][0]);binding.update(hero_id=166,role_id=0)
        profile=deepcopy(config['touch_profiles']['standard1600']);profile['projection_calibrated']=True
        return BotPolicy(binding,profile,OpponentLearner())

    def test_policy_does_not_consult_neural_advice_for_skill_or_retreat(self):
        for mode in ('skill','retreat'):
            policy=self.policy();advisor=Mock();policy.enemy_motion_advice=advisor
            policy.decide(frame(100));f=frame(300)
            if mode=='skill':
                f['entities'][1]['position_raw'][0]=1000
                f['entities'][0]['client_skills']=[{'core_slot':1,'level':1,'is_cd_ready':True,'is_enabled':True,'is_unloaded':False}]
            else:f['entities'][0]['hp']=1
            result=policy.decide(f);advisor.adjust.assert_not_called()
            self.assertEqual(result['action'],'SKILL_1' if mode=='skill' else 'MOVE')

    def test_policy_uses_advice_for_normal_move_and_still_runs_final_tower_guard(self):
        policy=self.policy();advisor=Mock();policy.enemy_motion_advice=advisor
        advisor.adjust.side_effect=lambda f,o,t,x,z,g:(x,z+200,{'applied':True})
        policy.decide(frame(100));f=frame(300);f['entities'][1]['position_raw'][0]=8500
        with patch.object(policy.towers,'direction',wraps=policy.towers.direction) as guard:result=policy.decide(f)
        advisor.adjust.assert_called_once();guard.assert_called_once()
        self.assertEqual(result['operation'],'JOYSTICK');self.assertTrue(result['continuous_hold'])
        self.assertTrue(result['neural_motion_advice']['applied'])

    def ready(self):
        f=frame(1000);own,target=f['entities'][:2];own['position_raw']=[0,0,0];target['position_raw']=[5000,0,0]
        p=EnemyMotionAdvice({'enabled':True,'source':'capture','shadow_status':'missing','promotion_gates':'missing'})
        p.speeds={identity(target):2000};p.gate={'checked_unix_s':100,'checkpoint_sha256':'sha','source':'capture',
            'stage_readiness':{'limited_enemy_motion_advice':True}}
        p.data={'checked_unix_s':100,'checkpoint_sha256':'sha','source':'capture','status':'forecast_only','forecasts':[
            {'actor_identity':list(identity(target)),'from_tick_ms':1000,'target_tick_ms':1132,'world_direction_xz':[0.,1.],'direction_confidence':.9}]}
        towers=Mock();towers.contains.return_value=False;towers.segment_safe.return_value=True
        return p,f,own,target,towers

    def test_only_bounded_movement_direction_is_adjusted(self):
        p,f,own,target,towers=self.ready()
        with patch('hok_ai.neural_motion_advice.time.time',return_value=100):
            dx,dz,report=p.adjust(f,own,target,5000,0,towers)
        self.assertEqual((dx,dz),(5000,264));self.assertTrue(report['applied'])
        self.assertFalse(report['own_hero_network_inference_used']);self.assertFalse(report['skills_or_target_selection_changed'])
        self.assertEqual(target['position_raw'],[5000,0,0])

    def test_fallback_for_staleness_future_identity_checkpoint_and_confidence(self):
        mutations=[lambda p:p.data.update(checked_unix_s=99),lambda p:p.gate.update(checkpoint_sha256='other'),
            lambda p:p.data['forecasts'][0].update(from_tick_ms=1100),lambda p:p.data['forecasts'][0].update(from_tick_ms=700),
            lambda p:p.data['forecasts'][0].update(actor_identity=[99,1,166,2]),
            lambda p:p.data['forecasts'][0].update(direction_confidence=.79),
            lambda p:p.gate.update(checked_unix_s=-100),lambda p:p.data.update(source='old'),
            lambda p:p.gate.update(source='old'),lambda p:p.gate['stage_readiness'].update(limited_enemy_motion_advice=False)]
        mutations.extend([lambda p:p.data['forecasts'][0].update(from_tick_ms=850,target_tick_ms=982),
            lambda p:p.data['forecasts'][0].pop('target_tick_ms')])
        for mutation in mutations:
            p,f,own,target,towers=self.ready();mutation(p)
            with patch('hok_ai.neural_motion_advice.time.time',return_value=100):
                dx,dz,r=p.adjust(f,own,target,5000,0,towers)
            self.assertEqual((dx,dz),(5000,0));self.assertFalse(r['applied'])

    def test_tower_safety_large_correction_friendly_and_unknown_velocity_block(self):
        for case in ('tower','segment','large','friendly','velocity','stationary'):
            p,f,own,target,towers=self.ready()
            if case=='tower':towers.contains.return_value=True
            if case=='segment':towers.segment_safe.return_value=False
            if case=='large':p.speeds[identity(target)]=25000;target['position_raw']=[1500,0,0]
            if case=='friendly':target['camp']=own['camp']
            if case=='velocity':p.speeds.clear()
            if case=='stationary':p.data['forecasts'][0]['world_direction_xz']=[0.,0.]
            with patch('hok_ai.neural_motion_advice.time.time',return_value=100):
                dx,dz,r=p.adjust(f,own,target,1500 if case=='large' else 5000,0,towers)
            self.assertFalse(r['applied'],case)

    def test_velocity_history_does_not_cross_reset_or_unreadable_intervals(self):
        p,f,own,target,towers=self.ready();p.update(f)
        later=deepcopy(f);later['match_clock']['logic_tick_ms']=1100;later['entities'][1]['position_raw'][0]+=200
        p.update(later);self.assertEqual(p.speeds[identity(target)],2000)
        later['match_clock']['logic_tick_ms']=100;p.update(later);self.assertEqual(p.speeds,{})


if __name__=='__main__':unittest.main()
