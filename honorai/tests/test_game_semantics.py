from copy import deepcopy
import json
from pathlib import Path
import struct
import unittest
import zlib

from hok_ai.game_stream import decode_frame, frame_size, project_position, interpret_frame

ROOT=Path(__file__).resolve().parents[1]
FIXTURE=ROOT/'tests/fixtures/hks3-training-frame.bin'
ROWS=384


def checksum(data):
    data=bytearray(data);struct.pack_into('<I',data,92,0);struct.pack_into('<I',data,92,zlib.crc32(data)&0xffffffff)
    return bytes(data)


class GameSemanticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=FIXTURE.read_bytes();cls.frame=decode_frame(cls.raw)

    def test_real_hks3_actor_types_and_config_ids(self):
        self.assertEqual(self.frame['protocol'],'HKS3')
        self.assertEqual(struct.unpack_from('<H',self.raw,62)[0],224)
        heroes=[e for e in self.frame['entities'] if e['kind']=='heroes']
        self.assertTrue(all(e['actor_type_raw']==0 for e in heroes))
        structures=[e for e in self.frame['entities'] if e['actor_type_raw']==2]
        self.assertEqual(len(structures),24)
        self.assertTrue(all(e['unit_kind']=='structure' for e in structures))
        self.assertTrue(any(e['cooldowns'][0]['config_id'] for e in heroes))

    def test_unknown_position_backend_is_explicit_and_legacy_fields_do_not_change(self):
        self.assertNotIn('position_read_status',self.frame['entities'][0])
        raw=bytearray(self.raw)
        valid=struct.unpack_from('<I',raw,ROWS+20)[0]
        issues=struct.unpack_from('<I',raw,ROWS+24)[0]
        struct.pack_into('<II',raw,ROWS+20,valid&~4,issues|64)
        struct.pack_into('<I',raw,ROWS+28,0);struct.pack_into('<H',raw,ROWS+60,0)
        decoded=decode_frame(checksum(raw))['entities'][0]
        self.assertIsNone(decoded['position_raw'])
        self.assertEqual(decoded['position_read_status'],'backend_unverified_or_changed')
        self.assertEqual(decoded['hp'],self.frame['entities'][0]['hp'])
        self.assertEqual(raw[ROWS+40:ROWS+52],self.raw[ROWS+40:ROWS+52])

    def test_official_hero_and_summoner_names(self):
        entity=next(e for e in self.frame['entities'] if e['config_id']==537)
        self.assertEqual(entity['display_name'],'司空震')
        self.assertEqual(entity['summoner_skill_name'],'狂暴')
        self.assertEqual(entity['summoner_skill_id'],80110)
        self.assertEqual(entity['cooldowns'][0]['canonical_skill'],'skill_1')

    def test_world_speed_and_health_conversions(self):
        entity=next(e for e in self.frame['entities'] if e['config_id']==537)
        self.assertEqual(entity['world_position']['x'],entity['position_raw'][0]/1000)
        self.assertEqual(entity['move_speed'],entity['position_component_ac_raw']/10)
        self.assertAlmostEqual(entity['hp_percent'],100*entity['hp']/entity['max_hp'])

    def test_fractional_cooldown_is_not_ready_or_castable(self):
        raw=bytearray(self.raw)
        valid=struct.unpack_from('<I',raw,ROWS+20)[0]|(1<<8)
        struct.pack_into('<I',raw,ROWS+20,valid)
        struct.pack_into('<i',raw,ROWS+64,0)
        struct.pack_into('<i',raw,ROWS+84,8192*500)
        cooldown=decode_frame(checksum(raw))['entities'][0]['cooldowns'][0]
        self.assertEqual(cooldown['seconds'],0)
        self.assertEqual(cooldown['remaining_ms'],500)
        self.assertTrue(cooldown['cooldown_active'])
        self.assertIsNone(cooldown['castable'])

    def test_auxiliary_mask_and_ids_checked(self):
        raw=bytearray(self.raw);struct.pack_into('<I',raw,ROWS+204,8)
        with self.assertRaises(ValueError):decode_frame(checksum(raw))
        raw=bytearray(self.raw);struct.pack_into('<I',raw,ROWS+152,256)
        with self.assertRaises(ValueError):decode_frame(checksum(raw))
        raw=bytearray(self.raw);struct.pack_into('<i',raw,ROWS+144,99)
        with self.assertRaises(ValueError):decode_frame(checksum(raw))

    def test_unread_gameplay_states_remain_unknown(self):
        for entity in self.frame['entities']:
            for field in ('visibility','buffs','control_effects','gameplay_visibility','alive'):
                self.assertIsNone(entity[field])
            for skill in entity['cooldowns']+entity['auxiliary_skills']:
                self.assertIsNone(skill['castable'])
        self.assertIsNone(self.frame['match_clock_seconds'])

    def use_test_variant(self):
        from unittest.mock import patch
        from hok_ai.game_stream import semantic_catalog
        variant = dict(configuration_name="样例目标", configuration_species="样例",
                       soldier_type_enum="TEST_OBJECTIVE", runtime_configuration_name_verified=True)
        self.enterContext(patch.dict(semantic_catalog(), configured_resource_variants={"760001": variant}))

    def test_unspawned_resource_species_does_not_invent_live_state(self):
        self.use_test_variant()
        frame=deepcopy(self.frame)
        resource=next(e for e in frame['entities'] if e['kind']=='resources')
        resource.update(config_id=760001,presentation_config_id=None,runtime_name=None,actor_type_raw=None,
                        hp=None,max_hp=None,actor_subtype_raw=None)
        interpret_frame(frame)
        self.assertEqual(resource['configured_resource_variant']['soldier_type_enum'],'TEST_OBJECTIVE')
        self.assertFalse(resource['configured_resource_variant']['runtime_display_name_verified'])
        self.assertTrue(resource['configured_resource_variant']['runtime_configuration_name_verified'])
        self.assertEqual(resource['display_name'],'样例目标（配置760001）')
        self.assertIsNone(resource['runtime_name']);self.assertIsNone(resource['hp'])

    def test_active_variant_name_is_distinct_from_configuration_only_name(self):
        self.use_test_variant()
        frame=deepcopy(self.frame);resource=next(e for e in frame['entities'] if e['kind']=='resources')
        resource.update(config_id=760001,presentation_config_id=760001,runtime_name='样例目标',
                        game_object_id=6563,managed_core_sequence=143)
        interpret_frame(frame);variant=resource['configured_resource_variant']
        self.assertTrue(variant['current_active_unit_verified'])
        self.assertTrue(variant['runtime_display_name_verified'])
        self.assertTrue(variant['runtime_name_matches_configuration'])
        resource['presentation_config_id']=760002
        interpret_frame(frame)
        self.assertFalse(resource['configured_resource_variant']['current_active_unit_verified'])

    def test_projection_matches_observed_self_point_and_not_visibility(self):
        observation=json.loads((ROOT/'runs/live-20261016/projection-check.json').read_text())
        result=project_position(observation['xyz'],observation['matrix'],1600,900)
        self.assertAlmostEqual(result['x'],observation['screen'][0])
        self.assertAlmostEqual(result['y'],observation['screen'][1])
        self.assertIsNone(result['visibility'])
        self.assertLess(abs(result['x']-798),3)
        self.assertLess(abs(result['y']-509),3)
        self.assertIsNone(project_position(None,observation['matrix'],1600,900))

    def test_unknown_actor_type_invalidated(self):
        raw=bytearray(self.raw);valid=struct.unpack_from('<I',raw,ROWS+20)[0]&~(1<<20)
        struct.pack_into('<I',raw,ROWS+20,valid)
        entity=decode_frame(checksum(raw))['entities'][0]
        self.assertIsNone(entity['actor_type_raw'])
        self.assertIsNone(entity['actor_type_enum'])

    def test_cross_list_links_use_actor_and_reject_torn_records(self):
        frame=deepcopy(self.frame)
        hero=frame['entities'][0]
        resource=next(e for e in frame['entities'] if e['kind']=='resources')
        hero['related_actor_id']=resource['related_actor_id']=123456
        hero['issues']=resource['issues']=0
        interpret_frame(frame)
        self.assertIn(resource['id'],hero['same_actor_observation_ids'])
        resource['issues']=2
        interpret_frame(frame)
        self.assertIsNone(resource['canonical_actor_id'])
        self.assertNotIn(resource['id'],hero['same_actor_observation_ids'])


if __name__=='__main__':unittest.main()
