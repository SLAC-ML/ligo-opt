"""Saved-trajectory checks catch mislabeled steps, records, and response shape."""

import math
from pathlib import Path
import pickle
import tempfile
import unittest

import h5py
import networkx as nx
import numpy as np

from analysis.surrogate_diagnostics.compare_runs import _cost_components
from analysis.surrogate_diagnostics.dataset import DIRECTIONS
from analysis.surrogate_diagnostics.stencil_run_audit import (
    analyze_online, assert_recorded_cost, cavity_g, shape_metrics, sign_metrics,
    saved_run_label, saved_scale_controls, verify_feedback_graphs, without_scale_multiplier,
)


class StencilRunAuditTests(unittest.TestCase):
    def test_run_labels_follow_saved_metadata_for_new_and_legacy_variants(self):
        def metadata(number, **settings):
            return {"settings": {"experiment": {"run_number": number}, "surrogate_type": "MLP", **settings}}
        self.assertEqual(saved_run_label(metadata(2, surrogate_variant="stencil")), "stencil_run2")
        self.assertEqual(saved_run_label(metadata(1, surrogate_variant="stencil")), "stencil_run1")
        self.assertEqual(saved_run_label(metadata(8)), "pointwise_run8")
        with self.assertRaisesRegex(ValueError, "Unknown"):
            saved_run_label(metadata(2, surrogate_variant="unknown"))
        with self.assertRaisesRegex(ValueError, "positive integer"):
            saved_run_label(metadata(True))

    def test_legacy_and_explicit_scale_metadata_keep_actual_intervention_visible(self):
        legacy = saved_scale_controls({"delta_scale_w": 8.925})
        current = saved_scale_controls({"delta_scale_w": .8925, "delta_scale_reference_w": 8.925,
                                        "delta_scale_multiplier": .1})
        self.assertEqual(legacy["delta_scale_multiplier"], 1.)
        self.assertEqual(legacy["delta_scale_reference_w"], current["delta_scale_reference_w"])
        self.assertTrue(current["effective_scale_matches_reference_times_multiplier"])
        self.assertAlmostEqual(current["delta_scale_w"] / legacy["delta_scale_w"], .1)
        broken = saved_scale_controls({"delta_scale_w": 8.925, "delta_scale_reference_w": 8.925,
                                       "delta_scale_multiplier": .1})
        self.assertFalse(broken["effective_scale_matches_reference_times_multiplier"])
        with self.assertRaisesRegex(ValueError, "positive and finite"):
            saved_scale_controls({"delta_scale_w": float("nan")})

    def test_normalized_training_controls_remove_only_multiplier(self):
        legacy = {"base": {"n_epochs": 1000, "loss": {"delta_weight": 10}}, "finetune": {"n_epochs": 20}}
        new = {"base": {**legacy["base"], "delta_scale_multiplier": .1},
               "finetune": {**legacy["finetune"], "delta_scale_multiplier": .1}}
        self.assertEqual(without_scale_multiplier(new), legacy)
        new["base"]["n_epochs"] = 10
        self.assertNotEqual(without_scale_multiplier(new), legacy)
        self.assertIn("delta_scale_multiplier", new["base"])

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.params = np.array([-2600., 2600.])
        self.steps = tuple(np.abs(self.params) * .0033)
        self.powers = dict(zip(DIRECTIONS, (282.094, 282.091, 282.090, 282.092, 282.089)))
        self.record = {"params": self.params.copy(), "powers": self.powers.copy(),
                       "delta": self.steps, "pd_name": "p_ITM_p2_i", "model_path": "base.pt",
                       "cost_mode": "full", "power_weight": .5, "perturbation_weight": .5}
        self.record["cost"] = _cost_components(self.powers, self.steps)["total_cost"]

    def write_graphs(self, power_change=0., geometry_change=0.):
        features = np.tile(self.params, (5, 1))
        features[1, 0] += self.steps[0]
        features[2, 0] -= self.steps[0]
        features[3, 1] += self.steps[1]
        features[4, 1] -= self.steps[1]
        features[4, 1] += geometry_change
        with h5py.File(self.root / "round1.h5", "w") as handle:
            handle.attrs["design_group_size"] = 5
            for index, direction in enumerate(DIRECTIONS):
                graph = nx.DiGraph()
                graph.add_node("ITM.p1.i", Rc=features[index, 0], q_re=-1800., q_im=400.)
                graph.add_node("ETM.p1.i", Rc=features[index, 1])
                graph.add_node("ITM.p2.i", pd=self.powers[direction] + power_change)
                handle.create_dataset(f"sim_{index}", data=np.void(pickle.dumps(graph)))

    def test_cost_reconstruction_detects_small_corruption_and_invalid_sentinel(self):
        components = _cost_components(self.powers, self.steps)
        assert_recorded_cost(self.record, components)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            assert_recorded_cost({**self.record, "cost": self.record["cost"] + 1e-10}, components)
        assert_recorded_cost({"cost": math.inf}, {"total_cost": None})
        with self.assertRaisesRegex(ValueError, "infinite"):
            assert_recorded_cost({"cost": 0.}, {"total_cost": None})

    def test_exact_graph_steps_powers_and_signed_g(self):
        self.write_graphs()
        result = verify_feedback_graphs(self.root / "round1.h5", self.params, self.record)
        self.assertEqual(result["graph_count"], 5)
        self.assertTrue(result["valid_fixed_q"])
        self.assertTrue(result["all_five_geometrically_stable"])
        self.assertAlmostEqual(result["g_nominal"], (1 + 3994.47 / -2600) * (1 - 3994.47 / 2600))
        self.assertEqual(result["power_max_abs_graph_record_disagreement_w"], 0.)
        self.assertLess(cavity_g(-4134., 1745.), 0.)

    def test_graph_record_power_mismatch_rejected(self):
        self.write_graphs(power_change=.00001)
        with self.assertRaisesRegex(ValueError, "powers disagree"):
            verify_feedback_graphs(self.root / "round1.h5", self.params, self.record)

    def test_wrong_partner_step_rejected(self):
        self.write_graphs(geometry_change=.001)
        with self.assertRaisesRegex(ValueError, "geometry disagrees"):
            verify_feedback_graphs(self.root / "round1.h5", self.params, self.record)

    def test_sign_threshold_is_explicit_and_zero_prediction_not_correct(self):
        rows = [{"direction": "ITM_plus", "delta_power": -.003, "predicted_delta_power": 0.},
                {"direction": "ITM_minus", "delta_power": -.004, "predicted_delta_power": -.001},
                {"direction": "nominal", "delta_power": 0., "predicted_delta_power": 0.}]
        self.assertIsNone(sign_metrics(rows, .1)["accuracy"])
        self.assertEqual(sign_metrics(rows, .0001), {"threshold_w": .0001, "count": 2,
                         "correct": 1, "accuracy": .5, "true_negative_count": 2, "true_positive_count": 0})

    def test_even_and_odd_responses_preserve_two_sided_decrease(self):
        rows = [{"round": 1, "direction": "ITM_plus", "delta_power": -.003, "predicted_delta_power": .002},
                {"round": 1, "direction": "ITM_minus", "delta_power": -.005, "predicted_delta_power": -.002}]
        result = shape_metrics(rows)["ITM"]
        self.assertEqual(result["true_both_negative_count"], 1)
        self.assertEqual(result["predicted_both_negative_count"], 0)
        self.assertEqual(result["both_negative_classification_correct"], 0)
        self.assertAlmostEqual(result["odd_response_mae_w"], .001)
        self.assertAlmostEqual(result["even_response_mae_w"], .004)

    def fake_run(self):
        self.write_graphs()
        result = {"data": [self.params], "evaluations_surrogate": [self.record],
                  "evaluations_finesse": [self.record], "costs_surrogate": [self.record["cost"]],
                  "costs_finesse": [self.record["cost"]]}
        return {"root": self.root, "label": "synthetic", "result": result,
                "result_path": self.root / "final_result.pkl",
                "metadata": {"settings": {"experiment": {"planned_rounds": 1},
                             "training": {"base": {}},
                             "objective": {"cost_mode": "full", "power_weight": .5,
                                           "perturbation_weight": .5, "roc_perturbation_fraction": .0033}}}}

    def test_trajectory_uses_original_records_and_cumulative_best(self):
        rows, rounds, summary = analyze_online(self.fake_run())
        self.assertEqual(len(rows), 5)
        self.assertEqual(summary["feedback_graph_count"], 5)
        self.assertEqual(summary["best_true_full_cost_round"], 1)
        self.assertEqual(summary["delta_mae"], 0.)
        self.assertEqual(rounds[0]["cumulative_best_true_full_cost"], self.record["cost"])
        self.assertEqual(summary["sign_thresholds"]["0.0001"]["correct"], 4)

    def test_misassociated_geometry_and_top_level_costs_rejected(self):
        run = self.fake_run()
        run["result"]["data"] = [self.params + 1.]
        with self.assertRaisesRegex(ValueError, "misassociated"):
            analyze_online(run)
        run = self.fake_run()
        run["result"]["costs_surrogate"] = [2.]
        with self.assertRaisesRegex(ValueError, "Top-level cost"):
            analyze_online(run)


if __name__ == "__main__":
    unittest.main()
