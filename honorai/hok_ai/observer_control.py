"""Optional in-match Zhong Kui input, using the observer's exclusive capture lease."""
from pathlib import Path
import subprocess
from .background_touch import AdbTouch
from .bot_learning import OpponentLearner
from .bot_observation import actors,identity
from .bot_policy import BotPolicy
from .bot_utility import UtilityLearner

ROOT=Path(__file__).resolve().parents[1]


class ZhongKuiControl:
    def __init__(self,config):
        binding=dict(config['observer_binding'])
        if not config.get('execute_control') or binding['hero_id']!=175 or binding['role_id']!=4:
            raise ValueError('Explicit Zhong Kui in-match control configuration required')
        self.binding=binding;profile=config['touch_profiles'][binding['touch_profile']]
        model=ROOT/binding['model'] if binding.get('model') else None
        self.learner=OpponentLearner.load(model) if model and model.exists() else OpponentLearner(focus_role='roam')
        if self.learner.focus:self.learner.focus.settings=dict(config.get('opponent_role_identification') or {})
        self.utility=UtilityLearner();self.policy=BotPolicy(binding,profile,self.learner,utility_learner=self.utility)
        self.touch=AdbTouch(config['adb'],binding['serial'],profile)
        settings=config.get('neural_enemy_motion_advice') or {}
        if settings.get('enabled'):
            from .neural_motion_advice import EnemyMotionAdvice
            self.policy.enemy_motion_advice=EnemyMotionAdvice(settings)
        self.dispatches=0;self.errors=0;self.blocked=False
        self.neural_advice_requests=0;self.neural_advice_applied=0
        self.stop_path=ROOT/config.get('stop_file','runs/STOP_BOTS')

    def close(self):
        try:return self.touch.close()
        except (OSError,RuntimeError,ValueError,subprocess.SubprocessError) as exc:
            self.errors+=1;self.blocked=True;return [{'pointer_cleanup_error':str(exc)}]

    def step(self,frame,allowed):
        own=[a for a in actors(frame) if a.get('relation_to_self')=='self' and a['kind']=='heroes']
        matched=len(own)==1 and own[0]['presentation_config_id']==175
        clock=frame.get('match_clock')
        if not allowed or not matched or not clock or clock.get('paused') or self.blocked or self.stop_path.exists():
            self.close()
            return {'status':'stop_requested' if self.stop_path.exists() else 'input_disabled_after_transport_failure' if self.blocked else 'waiting_for_zhongkui' if not matched else 'capture_or_match_guard',
                    'executed':False,'observed_self_heroes':[a['presentation_config_id'] for a in own],
                    'expected_hero':175,'label':None}
        self.learner.confirmed_bot_camp=3-frame['self_camp'];self.learner.observe(frame)
        self.utility.learning_identities={identity(own[0])}
        self.utility.observe(frame)
        if self.policy.enemy_motion_advice:self.policy.enemy_motion_advice.update(frame)
        action=self.policy.decide(frame)
        advice=action.get('neural_motion_advice') or {}
        self.neural_advice_requests+=bool(advice);self.neural_advice_applied+=advice.get('applied') is True
        try:result=self.touch.dispatch(action,execute=True)
        except (OSError,RuntimeError,ValueError,subprocess.SubprocessError) as exc:
            self.errors+=1;self.blocked=True
            try:self.close()
            except Exception:pass
            return {'status':'input_transport_failure','executed':False,'input_outcome_unknown':True,
                    'error':str(exc),'label':action,'manual_recovery_required':True}
        self.policy.utility.after_dispatch(action,result)
        self.dispatches+=int(result.get('executed',False))
        return {**result,'label':action,'expected_hero':175,'policy':'rules_and_online_opponent_imitation',
                'neural_candidate_controls_device':bool((action.get('neural_motion_advice') or {}).get('applied')),
                'neural_control_scope':'bounded_enemy_motion_advice_only','game_acceptance_verified':False}
