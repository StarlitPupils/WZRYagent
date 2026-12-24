from copy import deepcopy
from pathlib import Path
import struct
import unittest

from hok_ai.game_stream import (decode_frame, interpret_frame, frame_size, ActorTimeline, ResourceTimeline,
                               attach_client_slot_observation)
from test_game_stream import checked
from test_hks4_stream import observation
from test_resource_timeline import observation as resource_observation

FIXTURE=Path(__file__).parent/'fixtures/hks5-training-frame.bin'
ROWS=448


class HKS5Tests(unittest.TestCase):
    def setUp(self):
        self.raw=FIXTURE.read_bytes();self.frame=decode_frame(self.raw)
        self.own=next(e for e in self.frame['entities'] if e['id']==self.frame['self_id'])

    def test_real_clock_and_independent_health_backends(self):
        f,e=self.frame,self.own
        self.assertEqual(f['protocol'],'HKS5')
        self.assertEqual(f['source_tick'],f['match_clock']['frame_number'])
        self.assertEqual(f['match_clock_seconds'],f['match_clock']['logic_tick_ms']/1000)
        self.assertEqual(e['client_values']['hp'],e['hp'])
        self.assertEqual(e['client_values']['max_hp'],e['max_hp'])
        self.assertGreater(e['client_values']['level'],0)
        self.assertEqual(e['client_energy']['maximum'],6)

    def test_real_sixteen_slot_layout_and_runtime_config_ids(self):
        skills=self.own['client_skills']
        self.assertEqual(len(skills),16)
        self.assertEqual(skills[6]['config_id'],80110)
        self.assertEqual(skills[5]['config_id'],90003)
        self.assertEqual(skills[7]['config_id'],90005)
        self.assertIsNone(skills[4])
        for skill in skills:
            if skill:
                self.assertIsNone(skill['castable'])
                self.assertIsNotNone(skill['energy_cost_raw'])

    def test_extension_masks_reserved_fields_and_slot_ids(self):
        for offset,value in ((ROWS+512,32),(ROWS+580,1<<19),(ROWS+596,1<<16),
                             (ROWS+600,1<<4),(ROWS+604,1),(ROWS+1504,1),(ROWS+608,1),
                             (ROWS+608+36,64),(ROWS+1376,0)):
            data=bytearray(self.raw);struct.pack_into('<I',data,offset,value)
            with self.subTest(offset=offset),self.assertRaises(ValueError):decode_frame(checked(data))

    def test_clock_bounds_source_frame_and_finite_speed(self):
        for offset,fmt,value in ((96+96,'I',2),(96+104,'q',-1),(96+112,'q',604800001),
                                 (96+100,'I',0),(96+124,'I',8),(96+128,'f',float('nan')),
                                 (96+132,'I',1),(96+144,'Q',0),(96+152,'I',1),(48,'Q',1)):
            data=bytearray(self.raw);struct.pack_into('<'+fmt,data,offset,value)
            with self.subTest(offset=offset),self.assertRaises(ValueError):decode_frame(checked(data))

    def test_bounded_snapshot_retry_marker_preserves_clock(self):
        data=bytearray(self.raw);data[96+152:96+156]=b'RTY1';struct.pack_into('<I',data,96+156,1)
        f=decode_frame(checked(data))
        self.assertEqual(f['capture_retry'],{'discarded_registry_samples':1,'maximum_retries':1,'previous_frame_reused':False})
        self.assertEqual(f['match_clock'],self.frame['match_clock'])
        struct.pack_into('<I',data,96+156,2)
        with self.assertRaises(ValueError):decode_frame(checked(data))

    def test_invalid_detail_fields_do_not_escape_validity(self):
        for offset in (ROWS+224,ROWS+512):
            data=bytearray(self.raw);struct.pack_into('<I',data,offset,0)
            e=decode_frame(checked(data))['entities'][0]
            for key in ('client_values','client_energy','client_control','client_skills'):
                self.assertIsNone(e[key])

    def test_global_size_checked_before_body_receive(self):
        data=bytearray(self.raw[:96]);struct.pack_into('<H',data,82,96)
        with self.assertRaises(ValueError):frame_size(data)

    def test_client_control_does_not_claim_full_mechanical_state(self):
        control=self.own['client_control']
        self.assertEqual(control['scope'],'client_ObjLinkerWrapper')
        self.assertFalse(control['complete_mechanical_state'])
        self.assertIsNone(self.own['alive'])
        self.assertIsNone(self.own['gameplay_visibility'])

    def test_partial_managed_identity_is_only_an_unverified_continuity_hint(self):
        data=bytearray(self.raw);struct.pack_into('<I',data,ROWS+224,0)
        entity=decode_frame(checked(data))['entities'][0]
        self.assertIsNone(entity['game_object_id'])
        hint=entity['managed_identity_hint']
        self.assertFalse(hint['verified'])
        self.assertEqual(hint['reason'],'managed_mask_zero')
        self.assertEqual(hint['game_object_id'],self.frame['entities'][0]['game_object_id'])
        self.assertEqual(hint['presentation_config_id'],entity['config_id'])
        self.assertGreater(hint['core_sequence'],0)
        struct.pack_into('<I',data,ROWS+232,999)
        entity=decode_frame(checked(data))['entities'][0]
        self.assertIsNone(entity['managed_identity_hint'])

    def test_client_cast_evidence_is_separate_and_conservative(self):
        slot={'cast_evidence':{'known_blocking':False,'known_blockers':[],'unknown_conditions':[]}}
        source={'config_id':53710,'canonical_skill':1,'label':'skill','level':15,
                'cooldown_ms':0,'cooldown_max_ms':8000,'disabled_flags_raw':0,
                'is_cd_ready':True,'is_unloaded':True,'usable_at_zero_level':False,
                'is_enabled':True,'can_operate':True,'in_limited_operate_status':False,
                'energy_cost_raw':0}
        attach_client_slot_observation(slot,source,123)
        observation=slot['client_slot_observation'];evidence=slot['cast_evidence']
        self.assertEqual(observation['config_id'],53710)
        self.assertEqual(observation['observed_guest_ns'],123)
        self.assertTrue(evidence['known_blocking'])
        self.assertIn('client_skill_unloaded',evidence['known_blockers'])
        self.assertFalse(evidence['client_observation_atomic'])

        slot={'cast_evidence':{'known_blocking':False,'known_blockers':[],'unknown_conditions':[]}}
        source.update(is_unloaded=False,disabled_flags_raw=4)
        attach_client_slot_observation(slot,source)
        self.assertIsNone(slot['cast_evidence']['known_blocking'])
        self.assertIn('client_disabled_flags_raw_nonzero',slot['cast_evidence']['unknown_conditions'])

    def test_buff_logic_countdown_pause_and_unknown_cases(self):
        old=decode_frame((FIXTURE.parent/'hks4-training-frame.bin').read_bytes())
        e=next(e for e in old['entities'] if any(b['config_id']==902130 for b in e['client_buffs'] or []))
        buff=next(b for b in e['client_buffs'] if b['config_id']==902130)
        began=buff['ui_start_time_raw']
        old['match_clock']={'logic_tick_ms':began+1000}
        first=interpret_frame(deepcopy(old));a=next(e for e in first['entities'] if e['id']==first['self_id'])
        self.assertEqual(next(b for b in a['buffs'] if b['config_id']==902130)['remaining_ms'],69000)
        old['match_clock']['paused']=True
        second=interpret_frame(deepcopy(old));a=next(e for e in second['entities'] if e['id']==second['self_id'])
        self.assertEqual(next(b for b in a['buffs'] if b['config_id']==902130)['remaining_ms'],69000)
        for reason in ('delay','growth','sentinel','future','clock'):
            frame=deepcopy(old);entity=next(e for e in frame['entities'] if e['id']==frame['self_id'])
            for b in entity['client_buffs']:b['remaining_ms']=None
            b=next(b for b in entity['client_buffs'] if b['config_id']==902130)
            if reason=='delay':b['delay_raw']=10
            elif reason=='growth':b['duration_growth']=True
            elif reason=='sentinel':b['duration_ms']=None
            elif reason=='future':frame['match_clock']['logic_tick_ms']=began-1
            else:frame['match_clock']=None
            result=interpret_frame(frame)
            a=next(e for e in result['entities'] if e['id']==result['self_id'])
            self.assertIsNone(next(b for b in a['buffs'] if b['config_id']==902130)['remaining_ms'])

    def test_timelines_reset_on_clock_identity_or_tick_reset(self):
        for newclock in ({'source_identity':1,'logic_tick_ms':500},{'source_identity':2,'logic_tick_ms':2000}):
            actors=ActorTimeline();one=observation(1,buffs=[(902130,1,1)])
            one['match_clock']={'source_identity':1,'logic_tick_ms':1000};actors.apply(one)
            two=observation(2);two['match_clock']=newclock
            self.assertEqual(actors.apply(two)['game_events'],[])
            resources=ResourceTimeline();one=resource_observation(1,0,80000)
            one['match_clock']={'source_identity':1,'logic_tick_ms':1000};resources.apply(one)
            two=resource_observation(2,None,79900);two['match_clock']=newclock
            self.assertIsNone(resources.apply(two)['entities'][0]['resource_lifecycle']['respawn_remaining_seconds'])


if __name__=='__main__':unittest.main()
