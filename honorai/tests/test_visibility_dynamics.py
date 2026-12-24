import unittest

from hok_ai.visibility_dynamics import analyze_visibility_series


def sample(index, object_id, sequence, values, config_id=100, camp=1):
    return {
        "sample_index": index,
        "host_offset_ms": index * 100,
        "actors": [{
            "game_object_id": object_id,
            "core_sequence": sequence,
            "config_id": config_id,
            "camp": camp,
            "camp_visibility": [{
                "viewer_camp": viewer,
                "visible_for_camp": value,
                "visibility_gate_active": False,
                "global_fow_enabled": True,
                "disguise_relation_active": False,
                "force_visible_from_marker": False,
                "positive_layers": [False, False, False, False, value is False,
                                   False, False, False],
                "observed_guest_ns": index * 1_000_000,
            } for viewer, value in values.items()],
        }],
    }


class VisibilityDynamicsTests(unittest.TestCase):
    def test_identity_checked_true_false_path(self):
        result = analyze_visibility_series([
            sample(0, 8, 25, {1: True, 2: False}),
            sample(1, 8, 25, {1: True, 2: True}),
            sample(2, 8, 25, {1: True, 2: False}),
        ])
        self.assertEqual(result["transition_counts"], {"ordinary": 2})
        self.assertEqual(result["direction_counts"], {
            "ordinary:false->true": 1,
            "ordinary:true->false": 1,
        })
        self.assertIn("length_3:false>true>false",
                      result["returning_state_path_counts"])
        self.assertFalse(result["full_visibility_dynamic_matrix_complete"])

    def test_identity_change_does_not_create_a_transition(self):
        result = analyze_visibility_series([
            sample(0, 8, 25, {2: False}),
            sample(1, 8, 26, {2: True}),
        ])
        self.assertEqual(result["transitions"], [])
        self.assertEqual(result["actor_viewer_pair_count"], 2)

    def test_unknown_breaks_a_transition(self):
        result = analyze_visibility_series([
            sample(0, 8, 25, {2: False}),
            sample(1, 8, 25, {2: None}),
            sample(2, 8, 25, {2: True}),
        ])
        self.assertEqual(result["transitions"], [])
        self.assertEqual(result["observation_counts"]["ordinary:none"], 1)

    def test_contexts_are_preserved_as_observations_not_coverage_claims(self):
        rows = [
            sample(0, 8, 25, {2: False}),
            sample(1, 8, 25, {2: True}),
        ]
        rows[0]["actors"][0]["camp_visibility"][0][
            "disguise_relation_active"] = True
        result = analyze_visibility_series(rows)
        self.assertEqual(result["observed_context_values"][
                             "disguise_relation_active"], [False, True])
        self.assertFalse(result["full_visibility_dynamic_matrix_complete"])


if __name__ == "__main__":
    unittest.main()
