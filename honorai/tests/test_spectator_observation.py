from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hok_ai.spectator_observation import SpectatorObservation,analysis_view,native_clock
from hok_ai.bot_observer import DemonstrationTracker,run
from hok_ai.bot_observer_training import load_samples,assign_splits
from hok_ai.bot_observation import identity
from hok_ai.bot_learning import OpponentLearner
from hok_ai.bot_skill_effects import other_friendly_samples
from hok_ai.bot_consistency_audit import verify_bundle
from hok_ai.bot_storage import open_text
from hok_ai.learning_metrics import decode_frame
from test_consistency_audit import bundle
from test_bot_observer import sample_frame,example_rows

def spectator_frame(tick=100,*,fallback=False):
    f,h,channels=bundle(tick)
    for c in channels:c['core_logic_tick_ms']=tick
    for name,c in zip(('native_core_observation','native_vision_observation','native_mechanics_observation'),channels):f[name]=deepcopy(c)
    if fallback:f['match_clock']=h['match_clock']=None
    return f,h,channels

def spectator_rows(n=2,match='spectator-game'):
    rows=example_rows(n,match=match)
    for r in rows:r.update(observation_mode='spectator',relation_to_observer='spectated',training_split_group='session-a')
    return rows

class SpectatorObservationTests(unittest.TestCase):
    def test_idle_has_no_monitor_and_resolves_aggregate_alert_once(self):
        observer=SpectatorObservation('settlement')
        observer.integrity_alert_active=True
        frame,_,_=spectator_frame(100);observer.annotate(frame)
        result=observer.integrity(analysis_view(frame),active=False)
        self.assertTrue(result['alert_resolved'])
        self.assertFalse(result['monitoring_active'])
        self.assertEqual(result['status'],'unavailable')
        self.assertFalse(observer.integrity(analysis_view(frame),active=False)['alert_resolved'])

    def test_user_confirmed_pause_preserves_wire_and_expires_on_resume(self):
        frame,_,_=spectator_frame(100)
        original=deepcopy(frame['match_clock'])
        scope=[frame['session_id'],frame['match_clock']['source_identity']]
        observer=SpectatorObservation('pause-test',user_confirmed_pause={'scope':scope,'tick_ms':100})
        observer.annotate(frame)
        self.assertEqual(frame['match_clock'],original)
        self.assertTrue(analysis_view(frame)['match_clock']['paused'])
        self.assertFalse(frame['spectator_observation']['learning_ready'])
        integrity=observer.integrity(analysis_view(frame))
        self.assertFalse(integrity['new_alert'])
        for tick in (232,364,496):
            frame,_,_=spectator_frame(tick);observer.annotate(frame)
        self.assertIsNone(observer.user_confirmed_pause)
        self.assertTrue(frame['spectator_observation']['learning_ready'])
    def test_unverified_backend_blocks_learning_even_with_plausible_positions(self):
        observer=SpectatorObservation('guard-test')
        for tick in (100,232,364):
            frame,_,_=spectator_frame(tick)
            frame['entities'][0]['position_read_status']='backend_unverified_or_changed'
            observer.annotate(frame)
            self.assertFalse(frame['spectator_observation']['learning_ready'])
            self.assertIn('position_backend_unverified_or_changed',frame['spectator_observation']['blocking_reasons'])
        for tick in (496,628,760):
            frame,_,_=spectator_frame(tick);observer.annotate(frame)
        self.assertTrue(frame['spectator_observation']['learning_ready'])
    def test_cached_camp_views_preserve_labels_and_every_online_weight(self):
        import numpy as np
        baseline=SpectatorObservation('group');optimized=SpectatorObservation('group')
        for index in range(12):
            f,_,_=spectator_frame(100+index*132)
            for at in (0,5):
                f['entities'][at]['client_skills'].append({'core_slot':6,'config_id':80116,'cooldown_ms':0})
                f['entities'][at]['position_raw'][0]+=index*100
            optimized.annotate(f);before=deepcopy(f)
            with patch('hok_ai.spectator_observation.camp_view',side_effect=lambda frame,camp:{**frame,'self_camp':3-camp}):
                expected=baseline.roles_and_labels(analysis_view(deepcopy(f)))
            actual=optimized.roles_and_labels(analysis_view(f))
            self.assertEqual(actual,expected);self.assertEqual(f,before)
        for key,a in baseline.learners.items():
            b=optimized.learners[key]
            for name in ('weights','bias','macro_weights','macro_bias'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
            self.assertEqual(a.updates,b.updates);self.assertEqual(a.habit_report(),b.habit_report())

    def test_three_advancing_snapshots_and_ten_players_required(self):
        s=SpectatorObservation('group')
        for index,tick in enumerate((100,232,364)):
            f,_,_=spectator_frame(tick);s.annotate(f)
            self.assertEqual(f['spectator_observation']['learning_ready'],index==2)
        f,_,_=spectator_frame(496);f['entities'].pop();s.annotate(f)
        self.assertFalse(f['spectator_observation']['learning_ready']);self.assertIsNone(f['spectator_observation']['analysis_clock'])

    def test_analysis_view_has_no_own_player_and_preserves_every_wire_field(self):
        s=SpectatorObservation('group');f,_,_=spectator_frame();before=deepcopy(f);s.annotate(f);v=analysis_view(f)
        self.assertIsNone(v['self_id']);self.assertIsNone(v['self_camp'])
        self.assertTrue(all(a['relation_to_self']=='spectator_observed' for a in v['entities']))
        for key in before:self.assertEqual(before[key],f[key])
        self.assertEqual(v['spectator_observation']['wire_state']['self_id'],1)

    def test_no_managed_match_clock_uses_explicit_coherent_received_native_clock(self):
        s=SpectatorObservation('group')
        for tick in (100,232,364):f,_,_=spectator_frame(tick,fallback=True);s.annotate(f)
        self.assertTrue(f['spectator_observation']['learning_ready']);self.assertIsNone(f['match_clock'])
        v=analysis_view(f);self.assertEqual(v['match_clock']['logic_tick_ms'],364)
        self.assertIsNone(v['spectator_observation']['live_server_delay_ms'])
        loaded=decode_frame(json.dumps(f).encode());self.assertEqual(loaded['match_clock'],v['match_clock'])

    def test_clock_disagreement_pause_and_rewind_do_not_create_training_ready_state(self):
        for problem in ('native_skew','paused','rewind'):
            s=SpectatorObservation('group')
            for tick in (100,232,364):f,_,_=spectator_frame(tick);s.annotate(f)
            f,_,_=spectator_frame(496)
            if problem=='native_skew':f['native_mechanics_observation']['core_logic_tick_ms']+=1000
            elif problem=='paused':f['match_clock']['paused']=True
            else:f['match_clock']['logic_tick_ms']=10
            s.annotate(f)
            with self.subTest(problem=problem):self.assertFalse(f['spectator_observation']['learning_ready'])

    def test_player_mode_cannot_be_accidentally_armed_in_spectator_configuration(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'should-not-exist'
            with self.assertRaisesRegex(ValueError,'cannot enable game input'):
                run({'observation_mode':'spectator','execute_control':True},target,1)
            self.assertFalse(target.exists())

    def test_real_human_learning_is_explicit_without_forging_bot_identity(self):
        a=sample_frame();b=sample_frame(300)
        for f in (a,b):f['entities'][1]['client_control']['is_auto_ai']=False
        b['entities'][1]['position_raw'][0]+=1000
        default=OpponentLearner();default.observe(a);self.assertEqual(default.observe(b),[])
        learner=OpponentLearner(allow_human_observation=True);learner.observe(a);labels=learner.observe(b)
        self.assertTrue(labels);self.assertIsNone(learner.confirmed_bot_camp)
        self.assertEqual(labels[0]['bot_identity_basis'],'spectator_observed_player_not_bot_confirmation')

    def test_smite_identifies_both_camps_without_hero_name_shortcut(self):
        s=SpectatorObservation('group')
        for tick in (100,232,364,496):
            f,_,_=spectator_frame(tick)
            for index in (0,5):f['entities'][index]['client_skills'].append({'core_slot':6,'config_id':80116,'cooldown_ms':0})
            s.annotate(f);roles,reports,_=s.roles_and_labels(analysis_view(f))
        self.assertEqual(roles[identity(f['entities'][0])],1);self.assertEqual(roles[identity(f['entities'][5])],1)
        self.assertFalse(reports['1:jungle']['role_verified'])
        self.assertTrue(all(r==1 for r in roles.values()))

    def test_all_ten_record_transitions_without_treating_followed_player_as_own_account(self):
        s=SpectatorObservation('group');tracker=DemonstrationTracker()
        for tick in (100,300):
            f,_,_=spectator_frame(tick);s.annotate(f);samples,events=tracker.observe(analysis_view(f),{})
        self.assertEqual(samples,[]);self.assertEqual(len(tracker.player_transitions),10)
        self.assertTrue(all(r['relation_to_observer']=='spectated' for r in tracker.player_transitions))
        self.assertTrue(all(r['training_split_group']=='group' for r in tracker.player_transitions))

    def test_actual_spectator_hero_allowed_only_with_valid_provenance(self):
        rows=spectator_rows()
        for r in rows:r['hero_id']=536;r['actor_identity'][2]=536
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'rows.jsonl'
            path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'Role/hero mismatch'):load_samples(path)
            self.assertEqual(load_samples(path,allow_actual_spectator_heroes=True)[0]['hero_id'],536)
            rows[0]['actor_identity'][2]=166;path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'provenance'):load_samples(path,allow_actual_spectator_heroes=True)

    def test_unknown_role_can_use_generic_head_without_self_account_requirement(self):
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'source';output=Path(d)/'output';(source/'observer').mkdir(parents=True);output.mkdir()
            (source/'config.json').write_text(json.dumps({'observation_mode':'spectator'}),encoding='utf-8')
            (output/'skill-effect-state.json').write_text(json.dumps({'self_identities':{}}),encoding='utf-8')
            rows=spectator_rows()
            for i,r in enumerate(rows):r.update(role_id=None,used_for_specialized_training=bool(i))
            with open_text(source/'observer/player-transitions.jsonl.zst','xt') as stream:
                for r in rows:stream.write(json.dumps(r)+'\n')
            result=other_friendly_samples(source,output)
            self.assertEqual(len(result),1);self.assertEqual(result[0]['role_id'],5)
            self.assertFalse(result[0]['observer_is_player'])

    def test_both_teams_and_reconnected_segments_share_partition(self):
        a=spectator_rows(match='segment-a');b=spectator_rows(match='segment-b')
        for r in b:r['actor_identity'][3]=1
        registry=assign_splits(a+b,{'old1':'train','old2':'train'})
        self.assertEqual(registry['segment-a'],'validation');self.assertEqual(registry['segment-b'],'validation')
        with self.assertRaisesRegex(ValueError,'cross whole-session'):
            assign_splits(a+b,{'spectator-group:session-a':'validation','segment-b':'train'})

    def test_spectator_audit_preserves_raw_identity_and_checks_native_fallback_clock(self):
        for fallback in (False,True):
            f,h,c=spectator_frame(fallback=fallback);SpectatorObservation('group').annotate(f);view=analysis_view(f)
            with patch('hok_ai.bot_consistency_audit.game_stream.decode_frame',return_value=h), \
                 patch('hok_ai.bot_consistency_audit.core_stream.decode_frame',side_effect=c):
                r=verify_bundle(view,(b'hks',b'hke',b'hkv',b'hkm'))
            with self.subTest(fallback=fallback):self.assertEqual(r['status'],'passed',r)
            self.assertFalse(r['observer_is_player'])

    def test_spectator_audit_rejects_forged_raw_identity(self):
        f,h,c=spectator_frame();SpectatorObservation('group').annotate(f);view=analysis_view(f)
        view['spectator_observation']['wire_state']['self_id']=999
        with patch('hok_ai.bot_consistency_audit.game_stream.decode_frame',return_value=h), \
             patch('hok_ai.bot_consistency_audit.core_stream.decode_frame',side_effect=c):
            r=verify_bundle(view,(b'hks',b'hke',b'hkv',b'hkm'))
        self.assertEqual(r['status'],'error');self.assertTrue(any('wire_state.self_id' in e for e in r['errors']))

if __name__=='__main__':unittest.main()
