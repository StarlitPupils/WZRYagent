"""Online opponent movement imitation from observed transitions, not hidden bot commands."""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import numpy as np

from .bot_observation import FEATURE_DIM, FEATURE_SCHEMA, active, actors, distance, features, identity
from .bot_roles import RoleTracker
from .bot_rich_features import rich_features,SCHEMA as RICH_SCHEMA,DIM as RICH_DIM

MACROS = ('approach_hero','approach_lane_unit','approach_structure','approach_neutral','retreat','hold','assist_ally')


class OpponentLearner:
    def __init__(self, confirmed_bot_camp=None,focus_role=None,*,allow_human_observation=False):
        if confirmed_bot_camp not in (None,1,2):
            raise ValueError('Invalid confirmed opponent bot camp')
        self.confirmed_bot_camp = confirmed_bot_camp
        self.allow_human_observation=bool(allow_human_observation)
        self.focus=RoleTracker(focus_role) if focus_role else None
        self.feature_schema=RICH_SCHEMA if self.focus else FEATURE_SCHEMA
        self.feature_dim=RICH_DIM if self.focus else FEATURE_DIM
        self.weights = np.zeros((17, self.feature_dim), np.float32)
        self.bias = np.zeros(17, np.float32)
        self.counts = Counter()
        self.macro_weights = np.zeros((len(MACROS), self.feature_dim), np.float32)
        self.macro_bias = np.zeros(len(MACROS), np.float32)
        self.macro_counts = Counter()
        self.previous = {}
        self.scope = None
        self.updates = 0
        self.habits={'direction':Counter(),'macro':Counter(),'macro_transitions':Counter(),'regions_ms':Counter(),'utility_events':Counter()}
        self.last_macro=None

    def vector(self,frame,actor):return rich_features(frame,actor) if self.focus else features(frame,actor)

    def predict_frame(self,frame,actor):return self.predict(self.vector(frame,actor))

    def habit_report(self):
        return {'focus_role':self.focus.role if self.focus else None,'feature_dimensions':self.feature_dim,
            'observed_direction_samples':dict(self.habits['direction']),
            'goal_proxy_samples':dict(self.habits['macro']),
            'goal_proxy_transitions':dict(self.habits['macro_transitions']),
            'regions_observed_ms':dict(self.habits['regions_ms'].most_common(64)),
            'utility_event_proxies':dict(self.habits['utility_events']),
            'actual_input_observed':False,'intent_verified':False,'role':self.focus.report() if self.focus else None}

    def predict(self, vector):
        logits = self.weights @ vector + self.bias
        probabilities = np.exp(logits-logits.max())
        probabilities /= probabilities.sum()
        label = int(probabilities.argmax())
        scores = self.macro_weights @ vector+self.macro_bias
        macro_prob = np.exp(scores-scores.max()); macro_prob /= macro_prob.sum()
        macro = int(macro_prob.argmax())
        return {'direction_class': label, 'confidence': float(probabilities[label]),
                'samples': self.updates, 'class_samples': self.counts[label],
                'macro':MACROS[macro], 'macro_confidence':float(macro_prob[macro]),
                'macro_class_samples':self.macro_counts[macro],
                'confidence_calibrated': False, 'label_source': 'opponent_position_transition_proxy',
                'focus_role':self.focus.role if self.focus else None,
                'role_assignment':self.focus.report() if self.focus else None}

    def observe(self, frame, *, declared_identity=None):
        clock = frame.get('match_clock')
        scope = (frame['session_id'], clock['source_identity']) if clock else None
        if scope != self.scope:
            self.previous.clear()
            self.scope = scope
            self.last_macro=None
        if not clock or clock['paused'] or frame.get('self_camp') not in (1,2):
            self.previous.clear()
            return []
        now = clock['logic_tick_ms']
        focused=self.focus.observe(frame) if self.focus else None
        if declared_identity is not None:
            if self.focus is None:raise ValueError('Declared role requires a focused learner')
            declared_identity=tuple(declared_identity)
            present={identity(a) for a in actors(frame) if a['kind']=='heroes' and a['camp']==3-frame['self_camp']}
            if declared_identity not in present:raise ValueError('Declared teacher identity not present in enemy team')
            focused={declared_identity}
        following, labels = {}, []
        for actor in actors(frame):
            control = actor.get('client_control') or {}
            if (actor['kind'] != 'heroes' or actor['camp'] not in (1, 2) or actor['camp'] == frame.get('self_camp') or
                    (not self.allow_human_observation and control.get('is_auto_ai') is not True and actor['camp']!=self.confirmed_bot_camp) or
                    not active(actor) or control.get('no_move') or control.get('frozen')):
                continue
            key = identity(actor)
            if focused is not None and key not in focused:continue
            before = self.previous.get(key)
            if before is not None and now==before[0]:
                following[key]=before;continue
            vector = self.vector(frame, actor)
            # Save the prior decision context, not future objects, for inferred goal labels.
            targets = [{'position_raw':list(e['position_raw']), 'camp':e['camp'], 'kind':e['kind'],
                        'actor_type_raw':e.get('actor_type_raw'), 'game_object_id':e.get('game_object_id')}
                       for e in actors(frame) if identity(e)!=key and e.get('hp') is not None and e['hp']>0 and
                       (e['camp']!=actor['camp'] or (self.focus and self.focus.role=='roam' and e['kind']=='heroes'))]
            following[key] = (now, list(actor['position_raw']), vector, targets)
            if not before:
                self.last_macro=None
                continue
            dt = now-before[0]
            if dt == 0:
                following[key] = before
                continue
            if not 80 <= dt <= 1500:
                continue
            sign = 1 if actor['camp'] == 1 else -1
            dx, dz = (actor['position_raw'][i]-before[1][i] for i in (0, 2))
            length = math.hypot(dx, dz)
            if length > 12000:  # Teleport/forced displacement remains unlabelled.
                continue
            label = 16 if length < 80 else round(math.atan2(sign*dz, sign*dx)/(2*math.pi)*16) % 16
            prediction = self.predict(before[2])
            logits = self.weights @ before[2]+self.bias
            probabilities = np.exp(logits-logits.max()); probabilities /= probabilities.sum()
            probabilities[label] -= 1
            self.weights -= .015*(probabilities[:, None]*before[2][None, :]+.0001*self.weights)
            self.bias -= .015*probabilities
            self.counts[label] += 1
            self.updates += 1
            macro, goal = None, None
            if label == 16:
                macro = 5
            else:
                prior_position = {'position_raw':before[1]}
                new_position = {'position_raw':actor['position_raw']}
                nearest_enemy = min((e for e in before[3] if e['camp'] not in (0,actor['camp'])),
                                    key=lambda e:distance(prior_position,e), default=None)
                if (nearest_enemy and before[2][0]<.3 and
                        distance(new_position,nearest_enemy)-distance(prior_position,nearest_enemy)>.6*length):
                    macro = 4
                else:
                    toward=[e for e in before[3] if distance(prior_position,e)-distance(new_position,e)>.6*length]
                    goal=min(toward,key=lambda e:distance(prior_position,e),default=None)
                    if goal:
                        macro=6 if goal['camp']==actor['camp'] else 3 if goal['camp']==0 else 0 if goal['kind']=='heroes' else 2 if goal['actor_type_raw']==2 else 1
            if macro is not None:
                logits=self.macro_weights @ before[2]+self.macro_bias
                grad=np.exp(logits-logits.max());grad/=grad.sum();grad[macro]-=1
                self.macro_weights -= .015*(grad[:,None]*before[2][None,:]+.0001*self.macro_weights)
                self.macro_bias -= .015*grad
                self.macro_counts[macro]+=1
            if self.focus:
                self.habits['direction'][str(label)]+=1
                region=f'{int(sign*actor["position_raw"][0]//12000)},{int(sign*actor["position_raw"][2]//12000)}'
                self.habits['regions_ms'][region]+=dt
                if macro is not None:
                    current=MACROS[macro];self.habits['macro'][current]+=1
                    if self.last_macro and current!=self.last_macro:self.habits['macro_transitions'][self.last_macro+' -> '+current]+=1
                    self.last_macro=current
            labels.append({'actor_identity': list(key), 'from_tick_ms': before[0], 'to_tick_ms': now,
                           'features': before[2].tolist(), 'direction_class': label, 'displacement_raw': [dx, dz],
                           'prior_prediction': prediction, 'label_source': 'opponent_position_transition_proxy',
                           'macro_proxy':MACROS[macro] if macro is not None else None,
                           'focus_role':self.focus.role if self.focus else None,
                           'role_evidence':self.focus.report() if self.focus else None,
                           'focus_selection_basis':'user_confirmed_teacher_room_role' if declared_identity is not None else 'observed_role_evidence',
                           'bot_identity_basis':('spectator_observed_player_not_bot_confirmation' if self.allow_human_observation else
                               'room_bot_camp_confirmation' if actor['camp']==self.confirmed_bot_camp else 'client_is_auto_ai'),
                           'approached_object_id':goal['game_object_id'] if goal else None,
                           'actual_input_observed': False, 'intent_verified': False})
        self.previous = following
        return labels

    def save(self, path: Path):
        with path.open('xb') as stream:
            np.savez(stream, weights=self.weights, bias=self.bias, counts=np.array([self.counts[i] for i in range(17)]),
                     macro_weights=self.macro_weights,macro_bias=self.macro_bias,
                     macro_counts=np.array([self.macro_counts[i] for i in range(len(MACROS))]),
                     updates=self.updates, schema=self.feature_schema,focus_role=self.focus.role if self.focus else '')

    @classmethod
    def load(cls, path: Path):
        model = cls()
        with np.load(path, allow_pickle=False) as data:
            if 'focus_role' in data and str(data['focus_role']):model=cls(focus_role=str(data['focus_role']))
            if str(data['schema']) != model.feature_schema or data['weights'].shape != model.weights.shape or data['bias'].shape != model.bias.shape:
                raise ValueError('Opponent model feature schema mismatch')
            if not all(np.isfinite(data[name]).all() for name in ('weights', 'bias')):
                raise ValueError('Nonfinite opponent model')
            model.weights[:] = data['weights']; model.bias[:] = data['bias']
            model.counts.update({i:int(n) for i,n in enumerate(data['counts'])})
            model.updates = int(data['updates'])
            if 'macro_weights' in data:
                old_classes=data['macro_weights'].shape[0]
                if (data['macro_weights'].shape not in ((6,model.feature_dim),model.macro_weights.shape) or data['macro_bias'].shape!=(old_classes,) or
                        not np.isfinite(data['macro_weights']).all() or not np.isfinite(data['macro_bias']).all()):
                    raise ValueError('Invalid macro imitation parameters')
                model.macro_weights[:old_classes]=data['macro_weights'];model.macro_bias[:old_classes]=data['macro_bias']
                model.macro_counts.update({i:int(n) for i,n in enumerate(data['macro_counts'])})
        return model
