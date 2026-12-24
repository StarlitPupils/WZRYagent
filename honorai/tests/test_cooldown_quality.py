import copy
import unittest
from unittest.mock import patch

from hok_ai.cooldown_quality import annotate,usable
from hok_ai.bot_observation import features
from hok_ai.bot_rich_features import rich_features,SLOTS
from hok_ai.bot_utility import ready,slot
from hok_ai.observation_views import NativeFrame
from hok_ai.bot_consistency_audit import confirm_reports
from hok_ai.bot_consistency_audit import verify_bundle
from test_consistency_audit import bundle
from test_bot_match import frame


class CooldownQualityTests(unittest.TestCase):
    def sample(self):
        f=frame();a=f['entities'][0]
        a['observed_guest_ns']=1000000000;a['managed_observed_guest_ns']=1001000000
        a['client_skills']=[{'core_slot':s,'cooldown_ms':c,'level':1,'is_enabled':True,'is_unloaded':False,
            'is_cd_ready':c==0,'can_operate':True,'config_id':80116 if s==6 else 16600+s*10} for s,c in [(1,3728),(2,1000),(6,0)]]
        a['cooldowns']=[{'core_slot':s,'remaining_ms':c,'confirmed':True} for s,c in [(1,0),(2,1000),(6,5000)]]
        return f

    def test_conflict_masks_only_disputed_cooldown_values_and_preserves_sources(self):
        f=self.sample();original=copy.deepcopy(f);annotate(f);a=f['entities'][0]
        self.assertFalse(usable(a,1));self.assertTrue(usable(a,2))
        self.assertEqual(a['client_skills'],original['entities'][0]['client_skills'])
        self.assertEqual(a['cooldowns'],original['entities'][0]['cooldowns'])
        v=features(f,a);self.assertEqual(v[13],0);self.assertEqual(v[29],0);self.assertEqual(v[30],1)
        rich=rich_features(f,a);offset=16+5*SLOTS.index(1)
        self.assertEqual(rich[64+offset],0);self.assertEqual(rich[64+offset+1],1)
        self.assertIsNone(slot(a,'SUMMONER'));self.assertFalse(ready(a,'SUMMONER'))

    def test_historical_frames_without_annotation_keep_recorded_feature_semantics(self):
        f=self.sample();v=features(f,f['entities'][0]);self.assertEqual(v[29],1)
        self.assertAlmostEqual(v[13],3728/60000)

    def test_confirmation_and_read_skew_are_required_for_masking(self):
        f=self.sample();a=f['entities'][0];a['cooldowns'][0]['confirmed']=False;annotate(f)
        self.assertTrue(usable(a,1))
        f=self.sample();a=f['entities'][0];a['managed_observed_guest_ns']=a['observed_guest_ns']+4000000000
        annotate(f);self.assertTrue(usable(a,1))

    def test_annotation_after_cached_features_is_rejected(self):
        f=NativeFrame(self.sample());rich_features(f,f['entities'][0])
        with self.assertRaisesRegex(ValueError,'before computing'):annotate(f)

    def test_frozen_positive_client_timer_is_diagnostic_and_remains_an_error(self):
        item={'identity':[1,1,166,1],'core_slot':1,'original_ms':0,'client_ms':3728,'tolerance_ms':150}
        a={'sequence':1,'independent_disagreements':[item]}
        b={'sequence':2,'independent_disagreements':[copy.deepcopy(item)],'status':'incomplete','errors':[],'unknown':[]}
        result=confirm_reports(a,b,1782)
        self.assertEqual(result['status'],'error')
        diagnostic=result['cooldown_temporal_diagnostics'][0]
        self.assertTrue(diagnostic['positive_client_value_unchanged'])
        self.assertFalse(diagnostic['authoritative_source_resolved'])

    def test_raw_audit_rebuilds_quality_annotation_and_rejects_tampering(self):
        f,h,c=bundle();annotate(f)
        with patch('hok_ai.bot_consistency_audit.game_stream.decode_frame',return_value=h),patch('hok_ai.bot_consistency_audit.core_stream.decode_frame',side_effect=c):
            self.assertEqual(verify_bundle(f,(b'hks',b'hke',b'hkv',b'hkm'))['status'],'passed')
        f['entities'][0]['cooldown_source_quality']['1']={'usable_for_decision_and_learning':False}
        with patch('hok_ai.bot_consistency_audit.game_stream.decode_frame',return_value=h),patch('hok_ai.bot_consistency_audit.core_stream.decode_frame',side_effect=c):
            r=verify_bundle(f,(b'hks',b'hke',b'hkv',b'hkm'))
        self.assertEqual(r['status'],'error');self.assertTrue(any('cooldown_source_quality' in x for x in r['errors']))


if __name__=='__main__':unittest.main()
