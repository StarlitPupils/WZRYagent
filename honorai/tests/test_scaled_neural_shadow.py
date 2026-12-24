from pathlib import Path
from copy import deepcopy
import tempfile
import unittest
import torch
from hok_ai.bot_observer_training import ObserverPolicy,SCHEMA
from hok_ai.observer_networks import InteractionObserverPolicy,SCALED_SCHEMA
from hok_ai.neural_shadow import Shadow,prepare_forecast_rows
from hok_ai.bot_skill_effects import enrich_samples
from hok_ai.bot_observer_training import add_motion_history
from test_bot_observer import example_rows
from hok_ai.effect_journal import merge_effect_events


class ScaledShadowTests(unittest.TestCase):
    def test_live_evidence_arrival_order_does_not_change_same_tick_history(self):
        rows=example_rows(16);actor=rows[0]['actor_identity'];match=rows[0]['match_id']
        first=dict(match_id=match,actor_identity=actor,camp=actor[3],event_id='a',core_slot=1,first_observed_tick_ms=200)
        second={**first,'event_id':'z','core_slot':3}
        canonical=merge_effect_events([first,second])
        reversed_live=merge_effect_events([second],[first,second])
        self.assertEqual(canonical,reversed_live)
        self.assertEqual(prepare_forecast_rows([rows],canonical),prepare_forecast_rows([rows],reversed_live))
        self.assertEqual(prepare_forecast_rows([rows],canonical)[0][-1]['effect_history'][2],1.)

    def test_shared_evidence_index_preserves_exact_per_window_features(self):
        first=example_rows(16);second=deepcopy(first)
        for row in second:
            row['actor_identity'][0]+=1;row['direction_proxy']=3
        # Include two windows for the same actor: motion history must reset.
        windows=[first,second,deepcopy(first)]
        events=[]
        for i,row in enumerate((first[0],second[2],first[6],second[8])):
            events.append(dict(match_id=row['match_id'],actor_identity=row['actor_identity'],
                camp=row['actor_identity'][3],core_slot=i%3+1,
                first_observed_tick_ms=row['to_tick_ms']))
        expected=[]
        for window in windows:expected.extend(add_motion_history(enrich_samples(window,events)))
        actual,indices=prepare_forecast_rows(windows,events)
        self.assertEqual(actual,expected)
        self.assertEqual(indices,[list(range(i*16,(i+1)*16)) for i in range(3)])

    def test_legacy_and_interaction_forecasts_load_exact_weights_without_optimizer(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            for i,(model,schema,arch) in enumerate([(ObserverPolicy(),SCHEMA,'legacy'),
                    (InteractionObserverPolicy(),SCALED_SCHEMA,'interaction-medium')]):
                model.eval();path=Path(tmp)/f'model-{i}.pt'
                torch.save(dict(schema=schema,architecture=arch,teacher_hero_ids=model.teacher_hero_ids.tolist(),
                    model=model.state_dict(),trained_role_hero_pairs=[[1,107]],controls_device=False),path)
                shadow=Shadow();shadow.load(path)
                x=torch.zeros(2,16,144);roles=torch.tensor([[1,107],[1,107]])
                players=torch.zeros(2,16,10,16);mask=torch.ones(2,16,10,dtype=torch.bool)
                with torch.no_grad():
                    a=model(x,roles,players,mask);b=shadow.model(x,roles,players,mask)
                for first,second in zip(a,b):torch.testing.assert_close(first,second,rtol=0,atol=0)
                self.assertEqual(shadow.trained_pairs,{(1,107)})
                loaded=shadow.model;shadow.load(path);self.assertIs(shadow.model,loaded)

    def test_unknown_schema_is_rejected_without_changing_loaded_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'bad.pt';torch.save(dict(schema='unknown'),path)
            shadow=Shadow()
            with self.assertRaises(ValueError):shadow.load(path)
            self.assertIsNone(shadow.model)
