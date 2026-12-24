import unittest

from hok_ai.skill_execution import analyze_skill_execution, identity_matches


IDENTITY = {
    "game_object_id": 8,
    "core_sequence": 25,
    "config_id": 193,
    "camp": 1,
}
TARGET = {
    "game_object_id": 36,
    "core_sequence": 33,
    "config_id": 620,
    "camp": 2,
}


def row(index, ready, cooldown, hp, self_position, target_position):
    return {
        "sample_index": index,
        "host_offset_ms": index * 100,
        "self_identity": dict(IDENTITY),
        "self_slot": {
            "core_slot": 2,
            "is_cd_ready": ready,
            "cooldown_ms": cooldown,
            "target_object_id": TARGET["game_object_id"],
        },
        "self_position_raw": self_position,
        "target_identity": dict(TARGET),
        "target_hp": hp,
        "target_position_raw": target_position,
        "target_effects": [],
    }


class SkillExecutionTests(unittest.TestCase):
    def test_effect_hit_and_direction_are_connected_by_identity(self):
        samples = [
            row(0, True, 0, 5000, [0, 0, 0], [1000, 0, 0]),
            row(1, True, 0, 5000, [0, 0, 0], [1000, 0, 0]),
            row(2, False, 4000, 4200, [800, 0, 0], [1000, 0, 0]),
            row(3, False, 3800, 4200, [1200, 0, 0], [1000, 0, 0]),
        ]
        result = analyze_skill_execution(
            samples, IDENTITY, TARGET, core_slot=2, input_index=1)
        self.assertTrue(result["cooldown_transition_verified"])
        self.assertEqual(result["target_hp_drop"], 800)
        self.assertTrue(result["directional_displacement_verified"])
        self.assertTrue(
            result["skill_effect_applied_to_target_verified"])
        self.assertFalse(result["server_input_acknowledgement_verified"])

    def test_identity_change_does_not_create_target_damage(self):
        samples = [
            row(0, True, 0, 5000, [0, 0, 0], [1000, 0, 0]),
            row(1, False, 4000, 4000, [800, 0, 0], [1000, 0, 0]),
        ]
        samples[1]["target_identity"]["core_sequence"] = 34
        result = analyze_skill_execution(
            samples, IDENTITY, TARGET, core_slot=2, input_index=0)
        self.assertFalse(result["target_hp_drop_verified"])
        self.assertFalse(
            result["skill_effect_applied_to_target_verified"])

    def test_movement_away_from_target_is_not_directional(self):
        samples = [
            row(0, True, 0, 5000, [0, 0, 0], [1000, 0, 0]),
            row(1, False, 4000, 4000, [-800, 0, 0], [1000, 0, 0]),
        ]
        result = analyze_skill_execution(
            samples, IDENTITY, TARGET, core_slot=2, input_index=0)
        self.assertFalse(result["directional_displacement_verified"])
        self.assertFalse(
            result["skill_effect_applied_to_target_verified"])

    def test_missing_target_hp_remains_unknown(self):
        samples = [
            row(0, True, 0, None, [0, 0, 0], [1000, 0, 0]),
            row(1, False, 4000, None, [800, 0, 0], [1000, 0, 0]),
        ]
        result = analyze_skill_execution(
            samples, IDENTITY, TARGET, core_slot=2, input_index=0)
        self.assertIsNone(result["target_hp_drop"])
        self.assertFalse(result["target_hp_drop_verified"])

    def test_target_displacement_alone_can_show_an_effect(self):
        samples = [
            row(0, True, 0, 5000, [0, 0, 0], [1000, 0, 0]),
            row(1, False, 4000, 5000, [800, 0, 0], [1000, 300, 0]),
        ]
        result = analyze_skill_execution(
            samples, IDENTITY, TARGET, core_slot=2, input_index=0)
        self.assertFalse(result["target_hp_drop_verified"])
        self.assertTrue(result["target_position_change_verified"])
        self.assertTrue(
            result["skill_effect_applied_to_target_verified"])

    def test_new_hard_control_effect_is_retained(self):
        samples = [
            row(0, True, 0, 5000, [0, 0, 0], [1000, 0, 0]),
            row(1, False, 4000, 5000, [800, 0, 0], [1000, 0, 0]),
        ]
        samples[1]["target_effects"] = [{
            "config_id": 193290,
            "instance_id": 21627,
            "control_effect_type": "hard",
            "countdown_ms": 934,
        }]
        result = analyze_skill_execution(
            samples, IDENTITY, TARGET, core_slot=2, input_index=0)
        self.assertTrue(result["new_target_hard_control_effect_verified"])
        self.assertEqual(
            result["new_target_hard_control_effect"]["config_id"], 193290)
        self.assertTrue(
            result["skill_effect_applied_to_target_verified"])

    def test_incomplete_identity_does_not_match(self):
        incomplete = dict(IDENTITY)
        incomplete["core_sequence"] = None
        self.assertFalse(identity_matches(incomplete, IDENTITY))


if __name__ == "__main__":
    unittest.main()
