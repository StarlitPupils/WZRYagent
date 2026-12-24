import hashlib,json,tempfile,unittest
from pathlib import Path
from hok_ai.five_neural_preparation import prepare,FIXED_PAIRS
from hok_ai.pipeline_session import frozen_observer_spec,neural_trial_spec

class FiveNeuralPreparationTests(unittest.TestCase):
    def test_explicit_action_trial_pins_the_same_checkpoint_without_promoting_failed_gates(self):
        from test_live_motion_trial import settings
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);model,report,cfg,instances=self.fixture(root);trial=settings()
            trial.update(checkpoint=str(model),checkpoint_sha256=report['checkpoint_sha256']);cfg['neural_motion_trial']=trial
            result=neural_trial_spec(root,cfg);self.assertEqual(result['checkpoint_sha256'],trial['checkpoint_sha256'])
            self.assertFalse(result['readiness']['stage_readiness']['limited_enemy_motion_advice'])
            cfg['five_observer_shadow']={'enabled':True}
            with self.assertRaisesRegex(ValueError,'duplicate'):neural_trial_spec(root,cfg)
    def fixture(self,root):
        model=root/'runs/model/latest-candidate.pt';model.parent.mkdir(parents=True);model.write_bytes(b'checkpoint')
        report=dict(status='trained_shadow_only',controls_device=False,checkpoint_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
            trained_role_hero_pairs=sorted(FIXED_PAIRS),parameters=15907362)
        (model.parent/'latest-training.json').write_text(json.dumps(report),encoding='utf-8')
        cfg=dict(agents=[dict(enabled=True,role_id=r,hero_id=h,slot_id=str(r),vm_index=r,serial=f'local:{1000+r}') for r,h in sorted(FIXED_PAIRS)])
        instances=[dict(index=i,process_started=True,android_started=True,adb_host='local',adb_port=1000+i) for i in range(5)]
        return model,report,cfg,instances

    def test_preparation_does_not_turn_observation_coverage_into_action_authority(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);model,report,cfg,instances=self.fixture(root);before=json.dumps(cfg)
            r=prepare(root,cfg,model,instances)
            self.assertTrue(r['all_instances_ready']);self.assertTrue(r['all_five_observation_embeddings_trained'])
            self.assertFalse(r['full_neural_control_enabled']);self.assertFalse(r['own_actor_action_head_available'])
            self.assertFalse(r['runtime_configuration_changed']);self.assertEqual(json.dumps(cfg),before)
            self.assertFalse(r['readiness']['stage_readiness']['limited_enemy_motion_advice'])

    def test_forecast_launch_spec_pins_completed_weights_and_cannot_enable_actions(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);model,report,cfg,instances=self.fixture(root)
            self.assertIsNone(frozen_observer_spec(root,cfg))
            cfg['five_observer_shadow']=dict(enabled=True,mode='forecast_only',controls_device=False,checkpoint=str(model),checkpoint_sha256=report['checkpoint_sha256'])
            self.assertEqual(frozen_observer_spec(root,cfg)['checkpoint_sha256'],report['checkpoint_sha256'])
            cfg['five_observer_shadow']['controls_device']=True
            with self.assertRaisesRegex(ValueError,'forecast-only'):frozen_observer_spec(root,cfg)
            cfg['five_observer_shadow'].update(controls_device=False,checkpoint_sha256='wrong')
            with self.assertRaisesRegex(ValueError,'differs'):frozen_observer_spec(root,cfg)

    def test_missing_instance_endpoint_and_embedding_are_reported_without_starting_anything(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);model,report,cfg,instances=self.fixture(root);instances[2]['android_started']=False;instances[3]['adb_port']=9999
            report['trained_role_hero_pairs']=report['trained_role_hero_pairs'][:-1];(model.parent/'latest-training.json').write_text(json.dumps(report),encoding='utf-8')
            r=prepare(root,cfg,model,instances)
            self.assertFalse(r['all_instances_ready']);self.assertFalse(r['all_five_observation_embeddings_trained']);self.assertFalse(r['starts_instances'])

    def test_incomplete_or_tampered_weights_are_never_selected(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);model,report,cfg,instances=self.fixture(root);model.write_bytes(b'partial')
            with self.assertRaisesRegex(ValueError,'changed'):prepare(root,cfg,model,instances)
            report['status']='training';(model.parent/'latest-training.json').write_text(json.dumps(report),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'Completed observer'):prepare(root,cfg,model,instances)

    def test_wrong_roster_or_duplicate_binding_is_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);model,report,cfg,instances=self.fixture(root);cfg['agents'][0]['hero_id']=999
            with self.assertRaisesRegex(ValueError,'roster'):prepare(root,cfg,model,instances)
            cfg['agents'][0]['hero_id']=166;cfg['agents'][0]['vm_index']=1
            with self.assertRaisesRegex(ValueError,'distinct'):prepare(root,cfg,model,instances)

if __name__=='__main__':unittest.main()
