from pathlib import Path
import struct
import unittest
import zlib
from hok_ai.core_stream import decode_frame

FIXTURE=Path(__file__).parent/'fixtures/hkm1-synthetic-native-frame.bin'


def checked(raw):
    raw=bytearray(raw);struct.pack_into('<I',raw,12,0)
    struct.pack_into('<I',raw,12,zlib.crc32(raw)&0xffffffff);return bytes(raw)


class MechanicsStreamTests(unittest.TestCase):
    def setUp(self):self.raw=FIXTURE.read_bytes()

    def test_readonly_derivation_cache_keeps_client_evidence_and_frames_isolated(self):
        from hok_ai.buff_catalog import ReadOnlyConfigurationCache
        from hok_ai.game_stream import attach_client_slot_observation
        raw=FIXTURE.with_name('hkm4-synthetic-native-frame.bin').read_bytes()
        cache=ReadOnlyConfigurationCache()
        cache.skill_evidence_cache=True
        original=decode_frame(raw)
        first=decode_frame(raw,configuration_cache=cache)
        second=decode_frame(raw,configuration_cache=cache)
        self.assertEqual(original,first)
        def slots(frame):return frame['actors'][0]['mechanics']['skill_restrictions']['slots']
        a,b=slots(first)[0],slots(second)[0]
        self.assertIsNot(a['cast_evidence'],b['cast_evidence'])
        attach_client_slot_observation(a,{'is_cd_ready':False,'level':1},123)
        self.assertNotIn('client',b['cast_evidence'])
        self.assertEqual(second,original)
        self.assertEqual(decode_frame(raw,configuration_cache=cache),original)

    def test_native_fixture_has_all_16_lists_and_exact_named_types(self):
        frame=decode_frame(self.raw);state=frame['actors'][0]['mechanics']
        self.assertEqual(frame['protocol'],'HKM1')
        self.assertEqual(len(state['immunity_context_lists']),16)
        silence=state['immunity_context_lists'][8]
        self.assertEqual(silence['native_class_name'],'SGCore::ImmuneContext_Silent')
        self.assertTrue(silence['has_registered_context'])
        self.assertEqual(silence['contexts'][0]['source_key_opaque_hex'],struct.pack('<Q',12345678).hex())
        self.assertIsNone(silence['effective_immunity_for_incoming_effect'])
        self.assertFalse(state['all_immunity_conditions_evaluated'])

    def test_native_multifragment_payload_has_no_allocator_or_vtable_bytes(self):
        state=decode_frame(self.raw)['actors'][0]['mechanics']
        custom=state['immunity_context_lists'][1]['contexts'][0]
        self.assertEqual(custom['native_bytes'],168)
        self.assertEqual(bytes.fromhex(custom['payload_hex']),b'Z'*152)
        self.assertFalse(custom['payload_semantics_complete'])

    def test_signed_counts_follow_native_greater_than_zero(self):
        state=decode_frame(self.raw)['actors'][0]['mechanics']
        self.assertEqual(len(state['ability_flag_counts_0_to_20']),21)
        self.assertEqual(state['ability_flag_counts_0_to_20'][5],-1)
        self.assertFalse(state['ability_flags_positive_0_to_20'][5])
        self.assertTrue(state['ability_flags_positive_0_to_20'][2])
        self.assertFalse(state['ability_flag_names_complete'])

    def test_empty_registered_list_and_unregistered_slot_are_distinct(self):
        lists=decode_frame(self.raw)['actors'][0]['mechanics']['immunity_context_lists']
        self.assertFalse(lists[4]['has_registered_context'])
        self.assertIsNotNone(lists[4]['native_class_name'])
        self.assertIsNone(lists[10]['native_class_name'])

    def test_mixed_generations_or_bad_fragment_offsets_are_rejected(self):
        # Native fixture's custom context fragments start at detail index 4.
        for delta,fmt,value in ((8,'I',54),(6,'H',17),(12,'H',24),(14,'H',33),(16,'Q',0),(24,'Q',0)):
            raw=bytearray(self.raw);struct.pack_into('<'+fmt,raw,160+5*64+delta,value)
            with self.subTest(delta=delta),self.assertRaises(ValueError):decode_frame(checked(raw))

    def test_list_bounds_kinds_and_padding_are_rejected(self):
        for at,fmt,value in ((160+4,'H',1),(160+64+6,'H',10),(160+3*64+8,'I',129),
                             (160+3*64+24,'I',1),(160+8*64+63,'B',1)):
            raw=bytearray(self.raw);struct.pack_into('<'+fmt,raw,at,value)
            with self.subTest(at=at),self.assertRaises(ValueError):decode_frame(checked(raw))

    def test_hkm2_reads_late_counter_and_preserves_hkm1_prefix(self):
        raw=FIXTURE.with_name('hkm2-synthetic-native-frame.bin').read_bytes()
        frame=decode_frame(raw);state=frame['actors'][0]['mechanics']
        self.assertEqual(frame['protocol'],'HKM2');self.assertEqual(state['ability_counter_prefix_count'],66)
        self.assertEqual(state['ability_flag_counts'][:21],state['ability_flag_counts_0_to_20'])
        late=state['ability_flags'][65]
        self.assertEqual((late['raw_count'],late['native_name'],late['active']),(7,'forbidClickPathFindingMove',True))
        self.assertFalse(state['all_ability_indices_complete'])
        self.assertEqual(len(state['immunity_context_lists']),16)

    def test_hkm2_malformed_counter_chunks_and_legacy_header_are_rejected(self):
        original=FIXTURE.with_name('hkm2-synthetic-native-frame.bin').read_bytes()
        for at,fmt,value in ((160+5*64+4,'H',59),(160+5*64+6,'H',7),(160+5*64+63,'B',1)):
            raw=bytearray(original);struct.pack_into('<'+fmt,raw,at,value)
            with self.subTest(at=at),self.assertRaises(ValueError):decode_frame(checked(raw))
        raw=bytearray(original);raw[:6]=b'HKM1\x01\x01'
        with self.assertRaises(ValueError):decode_frame(checked(raw))

    def test_semantic_names_are_partial_and_do_not_infer_control_priority(self):
        state=decode_frame(self.raw)['actors'][0]['mechanics']
        self.assertEqual(state['ability_flags'][1]['native_name'],'forbidMove')
        self.assertEqual(state['ability_flags'][5]['native_name'],'forbidMoveRotate')
        self.assertIsNone(state['ability_flags'][13]['native_name'])
        self.assertFalse(state['ability_flags'][1]['all_gameplay_conditions_evaluated'])

    def test_hkm3_force_counters_are_separate_and_signed(self):
        raw=FIXTURE.with_name('hkm3-synthetic-native-frame.bin').read_bytes()
        frame=decode_frame(raw);state=frame['actors'][0]['mechanics']
        self.assertEqual(frame['protocol'],'HKM3');self.assertEqual(len(state['ability_flag_counts']),66)
        self.assertEqual(state['force_ability_counts_1_to_4'],[2,-1,0,3])
        self.assertEqual([f['has_positive_count'] for f in state['force_abilities']],[True,False,False,True])
        self.assertEqual(state['force_abilities'][2]['native_source_field'],'forceControl')
        self.assertFalse(state['force_abilities'][0]['all_override_conditions_evaluated'])
        old=decode_frame(self.raw)['actors'][0]['mechanics'];self.assertIsNone(old['force_abilities'])
        self.assertEqual(state['ability_flags'][14]['native_name'],'abortMove')
        self.assertEqual(state['ability_flags'][18]['native_name'],'forbidMoveButCanRotate')

    def test_hkm3_force_padding_index_count_and_legacy_header_are_rejected(self):
        original=FIXTURE.with_name('hkm3-synthetic-native-frame.bin').read_bytes()
        for delta,fmt,value in ((0,'I',1),(4,'H',0),(6,'H',5),(8,'Q',0),(32,'B',1)):
            raw=bytearray(original);struct.pack_into('<'+fmt,raw,160+6*64+delta,value)
            with self.subTest(delta=delta),self.assertRaises(ValueError):decode_frame(checked(raw))
        raw=bytearray(original);raw[:6]=b'HKM2\x02\x01'
        with self.assertRaises(ValueError):decode_frame(checked(raw))

    def test_hkm4_skill_banks_identity_mask_and_unknown_semantics(self):
        raw=FIXTURE.with_name('hkm4-synthetic-native-frame.bin').read_bytes()
        frame=decode_frame(raw);state=frame['actors'][0]['mechanics'];skills=state['skill_restrictions']
        self.assertEqual(frame['protocol'],'HKM4');self.assertEqual(skills['component_sequence'],61)
        self.assertEqual(skills['ignore_forbid_mask_raw'],0x82);self.assertEqual(len(skills['slots']),16)
        self.assertEqual(skills['slots'][1]['forbid_count'],2)
        self.assertEqual(skills['slots'][15]['force_forbid_count'],-1)
        self.assertTrue(skills['slots'][1]['ignore_forbid_flag']);self.assertTrue(skills['slots'][7]['ignore_forbid_flag'])
        self.assertIsNone(skills['slots'][8]['ignore_forbid_flag'])
        self.assertEqual(skills['slots'][4]['unresolved_counter_2f4_raw'],3)
        self.assertEqual(skills['slots'][4]['secondary_forbid_count'],3)
        self.assertEqual(skills['slots'][12]['unresolved_counter_334_raw'],4)
        self.assertEqual(skills['counter_banks'][2]['name'],'passive_forbid_count')
        self.assertEqual(skills['slots'][4]['passive_forbid_count'],3)
        self.assertTrue(skills['counter_banks'][2]['semantics_verified'])
        self.assertEqual(skills['counter_banks'][2]['consumer_rva'],'0x36aa600')
        self.assertEqual(skills['counter_banks'][2]['getter_true_condition'],'selected_slot_count==0')
        self.assertFalse(skills['counter_banks'][2]['checks_ignore_mask'])
        self.assertEqual(skills['counter_banks'][3]['name'],'ui_disable_count')
        self.assertTrue(skills['counter_banks'][3]['semantics_verified'])
        self.assertEqual(skills['slots'][12]['ui_disable_count'],4)
        self.assertTrue(skills['slots'][12]['ui_disabled_by_duration'])
        self.assertTrue(skills['slots'][15]['native_ignore_forbid_effective'])
        self.assertEqual(skills['counter_banks'][3]['consumer_rva'],'0x332073c')
        self.assertFalse(skills['counter_banks'][3]['consumer_is_complete_cast_predicate'])
        self.assertTrue(all(s['castable'] is None for s in skills['slots']))
        old=decode_frame(FIXTURE.with_name('hkm3-synthetic-native-frame.bin').read_bytes())
        self.assertIsNone(old['actors'][0]['mechanics']['skill_restrictions'])

    def test_hkm4_cast_evidence_only_uses_interpreted_forbid_banks(self):
        raw=FIXTURE.with_name('hkm4-synthetic-native-frame.bin').read_bytes()
        skills=decode_frame(raw)['actors'][0]['mechanics']['skill_restrictions']
        self.assertFalse(skills['cast_evidence_complete'])
        self.assertEqual(skills['cast_evidence_scope'],'native_forbid_banks_plus_optional_client_ready_flags')
        # Slot 1 has a positive ordinary count but the verified low-bit mask ignores it.
        self.assertTrue(skills['slots'][1]['cast_evidence']['ordinary_forbid_ignored'])
        self.assertFalse(skills['slots'][1]['cast_evidence']['known_blocking'])
        # The passive getter returns forbidden, without proving an active-cast block.
        self.assertIsNone(skills['slots'][4]['cast_evidence']['known_blocking'])
        self.assertIn('native_passive_forbid_cast_effect_not_evaluated',skills['slots'][4]['cast_evidence']['unknown_conditions'])
        self.assertFalse(skills['slots'][4]['cast_evidence']['secondary_forbid_getter_not_forbidden'])
        self.assertFalse(skills['slots'][4]['cast_evidence']['secondary_forbid_getter_checks_ignore_mask'])
        # The named UI-disable count still does not establish a cast verdict.
        self.assertIsNone(skills['slots'][12]['cast_evidence']['known_blocking'])
        self.assertIn('native_ui_disable_cast_effect_not_evaluated',skills['slots'][12]['cast_evidence']['unknown_conditions'])
        self.assertTrue(skills['slots'][12]['selection_state_counter_334_positive'])
        self.assertFalse(skills['slots'][15]['cast_evidence']['known_blocking'])
        self.assertIsNone(skills['slots'][15]['castable'])

    def test_hkm4_positive_unignored_forbid_keeps_override_gate_unknown(self):
        raw=bytearray(FIXTURE.with_name('hkm4-synthetic-native-frame.bin').read_bytes())
        meta=160+7*64
        # First skill-bank record starts after the kind=9 identity record.
        struct.pack_into('<i',raw,meta+64+16+2*4,1)
        skills=decode_frame(checked(raw))['actors'][0]['mechanics']['skill_restrictions']
        evidence=skills['slots'][2]['cast_evidence']
        self.assertIsNone(evidence['known_blocking'])
        self.assertEqual(evidence['known_blockers'],[])
        self.assertIn('native_forbid_override_gate_not_evaluated',evidence['unknown_conditions'])
        self.assertIsNone(skills['slots'][2]['castable'])

    def test_hkm4_force_count_alone_does_not_create_a_forbid(self):
        raw=bytearray(FIXTURE.with_name('hkm4-synthetic-native-frame.bin').read_bytes())
        meta=160+7*64
        struct.pack_into('<i',raw,meta+64*3+16+2*4,1)
        slot=decode_frame(checked(raw))['actors'][0]['mechanics']['skill_restrictions']['slots'][2]
        self.assertTrue(slot['has_force_forbid_source'])
        self.assertFalse(slot['cast_evidence']['known_blocking'])
        self.assertFalse(slot['cast_evidence']['native_forbid_predicate'])

    def test_hkm4_nonzero_force_prevents_override_gate_suppression(self):
        raw=bytearray(FIXTURE.with_name('hkm4-synthetic-native-frame.bin').read_bytes())
        meta=160+7*64
        struct.pack_into('<i',raw,meta+64+16+2*4,1)
        struct.pack_into('<i',raw,meta+64*3+16+2*4,-1)
        slot=decode_frame(checked(raw))['actors'][0]['mechanics']['skill_restrictions']['slots'][2]
        self.assertTrue(slot['cast_evidence']['known_blocking'])
        self.assertIn('native_forbid_predicate_true',slot['cast_evidence']['known_blockers'])

    def test_hkm4_secondary_negative_count_matches_exact_zero_getter(self):
        raw=bytearray(FIXTURE.with_name('hkm4-synthetic-native-frame.bin').read_bytes())
        meta=160+7*64
        # Bank 2 is the mirror of +0x2f4; slot 4 is the fourth i32 in its prefix.
        struct.pack_into('<i',raw,meta+64*5+16+4*4,-1)
        skills=decode_frame(checked(raw))['actors'][0]['mechanics']['skill_restrictions']
        evidence=skills['slots'][4]['cast_evidence']
        self.assertIsNone(evidence['known_blocking'])
        self.assertIn('native_passive_forbid_cast_effect_not_evaluated',evidence['unknown_conditions'])
        self.assertFalse(evidence['secondary_forbid_getter_not_forbidden'])
        self.assertIsNone(skills['slots'][4]['castable'])

    def test_hkm4_unavailable_component_retains_immune_observation(self):
        raw=bytearray(FIXTURE.with_name('hkm4-synthetic-native-frame.bin').read_bytes())
        meta=160+7*64;struct.pack_into('<HH',raw,meta+4,1,0);raw[meta+16:meta+64]=bytes(48)
        del raw[meta+64:meta+9*64]
        struct.pack_into('<I',raw,8,len(raw));struct.pack_into('<I',raw,60,30);struct.pack_into('<I',raw,72,30*64)
        struct.pack_into('<HH',raw,96+44,30,30)
        state=decode_frame(checked(raw))['actors'][0]['mechanics']
        self.assertEqual(state['skill_restrictions']['status'],'unavailable');self.assertIsNone(state['skill_restrictions']['slots'])
        self.assertEqual(len(state['immunity_context_lists']),16);self.assertEqual(len(state['ability_flag_counts']),66)

    def test_hkm4_bad_metadata_bank_order_and_mixed_timestamps_are_rejected(self):
        original=FIXTURE.with_name('hkm4-synthetic-native-frame.bin').read_bytes();meta=160+7*64;bank=meta+64
        for at,fmt,value in ((meta+4,'H',2),(meta+6,'H',0),(meta+16,'Q',0),(meta+29,'B',1),
                             (bank,'I',6),(bank+4,'H',1),(bank+6,'H',13),(bank+8,'Q',0),(bank+64+32,'B',1)):
            raw=bytearray(original);struct.pack_into('<'+fmt,raw,at,value)
            with self.subTest(at=at),self.assertRaises(ValueError):decode_frame(checked(raw))
        raw=bytearray(original);raw[:6]=b'HKM3\x03\x01'
        with self.assertRaises(ValueError):decode_frame(checked(raw))


if __name__=='__main__':unittest.main()
