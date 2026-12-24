from pathlib import Path
import struct
import unittest
from test_core_stream import checked
from hok_ai.core_stream import decode_frame

FIXTURE=Path(__file__).parent/'fixtures/hkv1-synthetic-native-frame.bin'


class VisionStreamTests(unittest.TestCase):
    def setUp(self):self.raw=FIXTURE.read_bytes()

    def test_native_encoder_camps_and_signed_layers(self):
        frame=decode_frame(self.raw);actor=frame['actors'][0];a,b=actor['camp_visibility']
        self.assertEqual(frame['protocol'],'HKV1')
        self.assertTrue(a['visible_for_camp']);self.assertFalse(b['visible_for_camp'])
        self.assertEqual(b['layer_counts_raw'][1:3],[-1,1])
        self.assertFalse(b['positive_layers'][1]);self.assertTrue(b['positive_layers'][2])
        self.assertTrue(actor['ordinary_camp_rules_resolved'])
        self.assertFalse(actor['full_visibility_rules_complete'])

    def test_disguise_relation_requires_evaluation(self):
        raw=bytearray(self.raw);raw[256]=255;raw[257]=1
        actor=decode_frame(checked(raw))['actors'][0]
        self.assertIsNone(actor['camp_visibility'][1]['visible_for_camp'])
        self.assertFalse(actor['ordinary_camp_rules_resolved'])

    def test_gate_off_means_visible(self):
        raw=bytearray(self.raw);raw[230]=0;raw[256]=1
        self.assertTrue(decode_frame(checked(raw))['actors'][0]['camp_visibility'][1]['visible_for_camp'])

    def test_malformed_rules_and_reserved_bytes_are_rejected(self):
        for off,value in [(224,3),(230,2),(231,2),(256,1),(257,4),(258,1)]:
            raw=bytearray(self.raw);raw[off]=value
            with self.subTest(offset=off),self.assertRaises(ValueError):decode_frame(checked(raw))


class ExtendedVisionTests(unittest.TestCase):
    def setUp(self):self.raw=(FIXTURE.parent/'hkv2-synthetic-native-frame.bin').read_bytes()

    def test_native_encoder_observer_and_neutral_layer_rule(self):
        frame=decode_frame(self.raw);a=frame['actors'][0]
        self.assertEqual(frame['protocol'],'HKV2')
        self.assertEqual([r['viewer_camp'] for r in a['camp_visibility']],[1,2,41,0])
        self.assertTrue(a['camp_visibility'][2]['visible_for_camp'])
        self.assertFalse(a['camp_visibility'][3]['visible_for_camp'])
        self.assertTrue(a['neutral_viewer_rule_resolved'])

    def test_disguise_pair_grants_visibility_even_if_cache_is_zero(self):
        raw=bytearray(self.raw)
        for at in range(160,416,64):raw[at+33]=1
        raw[224+32]=1;raw[224+34]=1
        self.assertTrue(decode_frame(checked(raw))['actors'][0]['camp_visibility'][1]['visible_for_camp'])

    def test_neutral_unknown_helper_is_not_false(self):
        raw=bytearray(self.raw);raw[224+18]=0;raw[352+38]=0;raw[352+32]=255;raw[352+36]=255
        a=decode_frame(checked(raw))['actors'][0]
        self.assertIsNone(a['camp_visibility'][3]['visible_for_camp'])
        self.assertTrue(a['ordinary_camp_rules_resolved']);self.assertFalse(a['neutral_viewer_rule_resolved'])

    def test_neutral_force_overrides_positive_blocking_layer(self):
        raw=bytearray(self.raw);struct.pack_into('<Q',raw,168,1);raw[352+37]=1;raw[352+32]=1
        self.assertTrue(decode_frame(checked(raw))['actors'][0]['camp_visibility'][3]['visible_for_camp'])

    def test_extended_malformed_rules_rejected(self):
        for off,value in [(224,0),(224+34,2),(224+35,2),(288,40),(288+32,0),
                          (288+34,0),(352+36,3),(352+37,2),(352+39,1)]:
            raw=bytearray(self.raw);raw[off]=value
            with self.subTest(offset=off),self.assertRaises(ValueError):decode_frame(checked(raw))


class AndroidGeometryVisionTests(unittest.TestCase):
    def setUp(self):
        raw=bytearray((FIXTURE.parent/'hkv2-synthetic-native-frame.bin').read_bytes())
        raw[:6]=b'HKV3\x03\x01'
        self.raw=checked(raw)

    def test_hkv3_marks_scene_geometry_without_claiming_complete_faction_rules(self):
        frame=decode_frame(self.raw);actor=frame['actors'][0];neutral=actor['camp_visibility'][-1]
        self.assertEqual(frame['protocol'],'HKV3')
        self.assertTrue(frame['scene_geometry_in_neutral_helper'])
        self.assertTrue(actor['scene_geometry_in_neutral_helper'])
        self.assertTrue(neutral['neutral_scene_geometry_included'])
        self.assertFalse(actor['full_visibility_rules_complete'])
        self.assertFalse(frame['full_original_coverage'])

    def test_hkv2_never_claims_scene_geometry(self):
        raw=bytearray(self.raw);raw[:6]=b'HKV2\x02\x01'
        frame=decode_frame(checked(raw));actor=frame['actors'][0]
        self.assertFalse(frame['scene_geometry_in_neutral_helper'])
        self.assertFalse(actor['scene_geometry_in_neutral_helper'])
        self.assertIsNone(actor['camp_visibility'][-1]['neutral_scene_geometry_included'])

    def test_hkv3_preserves_reserved_bytes_and_protocol_checks(self):
        raw=bytearray(self.raw);raw[352+39]=1
        with self.assertRaises(ValueError):decode_frame(checked(raw))
        raw=bytearray(self.raw);raw[4]=2
        with self.assertRaises(ValueError):decode_frame(checked(raw))


if __name__=='__main__':unittest.main()
