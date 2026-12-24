import copy
import struct
import unittest

from hok_ai.shared_frame_commands import (BASE, SKILL, LAYOUTS, decode_shared_command,
                                         verify_command_read_evidence, collector_clock_identity)


def fixture(name, *, player=1807):
    classes = {'0x10000': {'name': 'FrameCommand', 'parent': '0x0',
                          'fields': [{'name': k, 'offset': v} for k, v in BASE.items()]},
               '0x20000': {'name': 'SkillCommand', 'parent': '0x10000',
                          'fields': [{'name': k, 'offset': v} for k, v in SKILL.items()]},
               '0x30000': {'name': name, 'parent': '0x20000' if name.startswith('Use') and name != 'UseCommonAttackCommand' else '0x10000',
                          'fields': [{'name': k, 'offset': v} for k, v in LAYOUTS.get(name, ({}, 0))[0].items()]}}
    raw = bytearray(0x80)
    struct.pack_into('<Q', raw, 0, 0x30000)
    struct.pack_into('<III', raw, 0x1c, player, 16033, 210)
    row = {'class_name': name, 'class_pointer': '0x30000', 'raw_hex': raw.hex(), 'declared_bytes_stable': True}
    bindings = [{'compressed_key': 18, 'player_id': 1807, 'actor_identity': [49, 35, 548, 2]}]
    return row, raw, classes, bindings


def decode(name, mutate=None, *, player=1807):
    row, raw, classes, bindings = fixture(name, player=player)
    if mutate:
        mutate(raw)
    row['raw_hex'] = raw.hex()
    return decode_shared_command(row, classes, bindings)


class SharedCommandTests(unittest.TestCase):
    def test_actual_saved_hks_clock_token_matches_same_frame_synchr(self):
        self.assertEqual(collector_clock_identity(0x7631ce26acc0, 349808952044376638), 13394990211074808841)

    def test_other_clock_or_collector_session_cannot_join_by_similar_ticks(self):
        token = collector_clock_identity(0x7631ce26acc0, 349808952044376638)
        self.assertNotEqual(token, collector_clock_identity(0x7631ce26acd0, 349808952044376638))
        self.assertNotEqual(token, collector_clock_identity(0x7631ce26acc0, 349808952044376639))
    def evidence(self):
        row, raw, _, _ = fixture('StopMoveCommand')
        row.update(address='0x50000', array_index=3, status='raw_observed')
        queue = bytearray(0x28); struct.pack_into('<Q', queue, 8, 0x60000)
        return {'queue_before_hex': queue.hex(), 'commands': [row], 'read_capture': [
            {'address': '0x50000', 'size': 128, 'data_hex': raw.hex()},
            {'address': '0x50000', 'size': 0x29, 'data_hex': raw[:0x29].hex()},
            {'address': hex(0x60000 + 0x18 + 3 * 8), 'size': 8, 'data_hex': struct.pack('<Q', 0x50000).hex()}]}

    def test_stable_raw_command_reread_and_slot_evidence_verifies(self):
        self.assertEqual(verify_command_read_evidence(self.evidence()),
                         {'raw_command_rows_verified': 1, 'stable_command_rows_verified': 1})

    def test_false_stability_flag_does_not_survive_changed_prefix_or_slot(self):
        for index in (0, 1, 2):
            s = self.evidence()
            s['read_capture'][index]['data_hex'] = '00' * s['read_capture'][index]['size']
            with self.assertRaises(ValueError):
                verify_command_read_evidence(s)

    def test_missing_reread_cannot_verify_a_stable_command(self):
        s = self.evidence(); s['read_capture'] = s['read_capture'][:1]
        with self.assertRaises(ValueError):
            verify_command_read_evidence(s)

    def test_sc_move_uses_compressed_owner_not_zero_base_player(self):
        def fill(raw):
            struct.pack_into('<H', raw, 0x2a, (18 << 11) | 0x100 | 90)
        result = decode('PlayerSCMoveDirCommand', fill, player=0)
        self.assertEqual(result['actor_identity'], [49, 35, 548, 2])
        self.assertEqual(result['fields']['degree_raw'], -90)
        self.assertEqual(result['compressed_player_key'], 18)
        self.assertFalse(result['training_enabled']); self.assertFalse(result['execution_verified'])

    def test_all_ten_compressed_keys_sign_and_flags_keep_owner(self):
        row, raw, classes, _ = fixture('PlayerSCMoveDirCommand', player=0)
        bindings = [{'compressed_key': key, 'player_id': 1000 + key, 'actor_identity': [key, 1, 100 + key, 1 if key < 16 else 2]}
                    for key in [8, 9, 10, 11, 12, 16, 17, 18, 19, 20]]
        for key in [8, 9, 10, 11, 12, 16, 17, 18, 19, 20]:
            for sign in [0, 0x100]:
                for flags in range(4):
                    struct.pack_into('<H', raw, 0x2a, (key << 11) | (flags << 9) | sign | 125)
                    row['raw_hex'] = raw.hex(); r = decode_shared_command(row, classes, bindings)
                    self.assertEqual(r['compressed_player_key'], key)
                    self.assertEqual(r['hero_id'], 100 + key)
                    self.assertEqual(r['fields']['degree_raw'], -125 if sign else 125)
                    self.assertEqual(r['fields']['unresolved_flags_raw'], flags)

    def test_sc_attack_separates_owner_from_raw_attack_bits(self):
        def fill(raw):
            raw[0x29] = (18 << 3) | 5; struct.pack_into('<H', raw, 0x2a, 65000)
        r = decode('PlayerSCCommonAttackCommand', fill, player=0)
        self.assertEqual(r['fields']['attack_state_raw'], 5)
        self.assertEqual(r['fields']['target_object_id'], 65000)
        self.assertEqual(r['hero_id'], 548)
        self.assertFalse(r['physical_input_observed'])

    def test_player_id_is_not_game_object_id(self):
        r = decode('StopMoveCommand')
        self.assertEqual(r['player_id'], 1807)
        self.assertEqual(r['actor_identity'][0], 49)
        self.assertEqual(r['frame_number_raw'], 16033)

    def test_missing_sender_is_unknown_not_followed_hero(self):
        r = decode('StopMoveCommand', player=999)
        self.assertIsNone(r['actor_identity'])
        self.assertEqual(r['reason'], 'sender_binding_missing_or_ambiguous')

    def test_duplicate_sender_mapping_is_not_resolved(self):
        row, _, classes, bindings = fixture('StopMoveCommand')
        r = decode_shared_command(row, classes, bindings + copy.deepcopy(bindings))
        self.assertIsNone(r['hero_id'])

    def test_directional_skill_preserves_signed_fields_and_sentinels(self):
        def fill(raw):
            struct.pack_into('<I', raw, 0x2c, 3); struct.pack_into('<H', raw, 0x30, 65535)
            struct.pack_into('<I', raw, 0x34, 0xffffffff); raw[0x38] = 2
            struct.pack_into('<h3i', raw, 0x3a, -9000, -1, 0, 1)
        r = decode('UseDirectionalSkillCommand', fill)
        self.assertEqual(r['fields']['degree_raw'], -9000)
        self.assertEqual(r['fields']['secure_raw'], [-1, 0, 1])
        self.assertEqual(r['fields']['target_object_id'], 0xffffffff)
        self.assertEqual(r['fields']['skill_sequence_raw'], 65535)
        self.assertFalse(r['world_coordinates_calibrated'])

    def test_position_uses_two_inline_int32_not_a_pointer(self):
        def fill(raw):
            struct.pack_into('<2ii', raw, 0x3c, -12000, 9000, 77)
        r = decode('UsePositionSkillCommand', fill)
        self.assertEqual(r['fields']['position_raw'], [-12000, 9000])
        self.assertEqual(r['fields']['skill_id_raw'], 77)

    def test_objective_custom_byte_is_not_invented_boolean(self):
        r = decode('UseObjectiveSkillCommand', lambda raw: raw.__setitem__(0x39, 9))
        self.assertEqual(r['fields']['custom_int_byte_raw'], 9)

    def test_rotate_is_distinct_from_movement(self):
        def fill(raw): struct.pack_into('<hB', raw, 0x2a, -18, 255)
        r = decode('RotateDirectionCommand', fill)
        self.assertEqual(r['kind'], 'rotate_direction')
        self.assertEqual(r['fields'], {'degree_raw': -18, 'sequence_raw': 255})

    def test_unknown_kind_can_retain_verified_sender_without_action_label(self):
        row, _, classes, bindings = fixture('UseChargeSkillCommamd')
        r = decode_shared_command(row, classes, bindings)
        self.assertEqual(r['decode_status'], 'unknown')
        self.assertEqual(r['hero_id'], 548)
        self.assertEqual(r['kind'], 'unknown')
        self.assertFalse(r['training_enabled'])

    def test_unknown_kind_still_requires_real_base_header(self):
        row, raw, classes, bindings = fixture('UseChargeSkillCommamd')
        struct.pack_into('<Q', raw, 0, 0x40000); row['raw_hex'] = raw.hex()
        self.assertIsNone(decode_shared_command(row, classes, bindings)['actor_identity'])

    def test_class_layout_or_inheritance_mismatch_rejected(self):
        for variant in ('own', 'base', 'parent'):
            row, _, classes, bindings = fixture('UseDirectionalSkillCommand')
            if variant == 'own': classes['0x30000']['fields'][0]['offset'] = 0x3c
            elif variant == 'base': classes['0x10000']['fields'][0]['offset'] = 0x18
            else: classes['0x30000']['parent'] = '0x0'
            r = decode_shared_command(row, classes, bindings)
            self.assertEqual(r['decode_status'], 'unknown'); self.assertIsNone(r['actor_identity'])

    def test_short_bytes_are_unknown_not_empty_operation(self):
        row, _, classes, bindings = fixture('PlayerSCMoveDirCommand')
        row['raw_hex'] = bytes(10).hex()
        r = decode_shared_command(row, classes, bindings)
        self.assertEqual(r['decode_status'], 'unknown')

    def test_unstable_read_or_future_frame_does_not_enable_training(self):
        row, _, classes, bindings = fixture('StopMoveCommand')
        row['declared_bytes_stable'] = False
        r = decode_shared_command(row, classes, bindings)
        self.assertFalse(r['read_stability_verified']); self.assertFalse(r['training_enabled'])
        self.assertFalse(r['execution_verified'])

    def test_stop_rotate_not_inferred_from_unchanged_position(self):
        r = decode('StopRotateCommand')
        self.assertEqual(r['kind'], 'stop_rotate')
        self.assertEqual(r['fields'], {})


if __name__ == '__main__':
    unittest.main()
