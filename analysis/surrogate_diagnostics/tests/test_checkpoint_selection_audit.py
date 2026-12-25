"""Check that audit follows the selected objective instead of power minima."""

import copy
from pathlib import Path
import unittest

from analysis.surrogate_diagnostics.checkpoint_selection_audit import (
    _selection_row, _weight_rule_row, _without_delta_weight, _pso_seed_note,
)


class CheckpointSelectionAuditTests(unittest.TestCase):
    def setUp(self):
        self.metadata = {
            "checkpoint_selection": "nominal_delta_loss", "best_epoch": 10,
            "best_validation_loss": 0.15, "best_selection_score": 0.20,
            "validation_mode": "held_out", "training_row_count": 400,
            "delta_scale_w": 9.0,
            "history": [
                {"epoch": 5, "validation_loss": 0.10,
                 "validation_power_loss": 0.10, "validation_nominal_loss": 0.20,
                 "validation_delta_loss": 0.05, "validation_nominal_delta_loss": 0.25},
                {"epoch": 10, "validation_loss": 0.15,
                 "validation_power_loss": 0.15, "validation_nominal_loss": 0.16,
                 "validation_delta_loss": 0.04, "validation_nominal_delta_loss": 0.20}],
            "selection_rule_minima": {
                "all_row_power_loss": {"epoch": 5, "score": 0.10},
                "nominal_delta_loss": {"epoch": 10, "score": 0.20}},
        }

    def test_different_selection_winners_and_components_are_preserved(self):
        row = _selection_row(5, 1, Path("checkpoint.pt"), self.metadata)
        self.assertEqual(row["best_epoch"], 10)
        self.assertEqual(row["power_best_epoch"], 5)
        self.assertEqual(row["nominal_delta_best_epoch"], 10)
        self.assertTrue(row["different_rule_winner"])
        self.assertEqual(row["best_selection_score"], 0.20)
        self.assertEqual(row["selected_validation_power_loss"], 0.15)
        self.assertEqual(row["delta_weight"], 1.0)
        self.assertEqual(row["selected_weighted_delta_loss"], 0.04)
        self.assertAlmostEqual(row["selected_delta_fraction"], 0.20)

    def test_weight_ten_uses_weighted_delta_share_and_recorded_selection_score(self):
        self.metadata["loss_config"] = {"delta_weight": 10.0}
        # The resolved saved loss configuration takes precedence over defaults.
        self.metadata["hyperparams"] = {"loss": {"delta_weight": 1.0}}
        for row in self.metadata["history"]:
            row["validation_nominal_delta_loss"] = (
                row["validation_nominal_loss"] + 10 * row["validation_delta_loss"])
        score = self.metadata["history"][1]["validation_nominal_delta_loss"]
        self.metadata["best_selection_score"] = score
        self.metadata["selection_rule_minima"]["nominal_delta_loss"]["score"] = score

        row = _selection_row(6, 1, Path("checkpoint.pt"), self.metadata)

        self.assertEqual(row["delta_weight"], 10.0)
        self.assertEqual(row["selected_validation_delta_loss"], 0.04)
        self.assertAlmostEqual(row["selected_weighted_delta_loss"], 0.40)
        self.assertAlmostEqual(row["selected_delta_fraction"], 0.40 / 0.56)
        self.assertAlmostEqual(row["best_selection_score"], 0.56)
        self.assertAlmostEqual(
            row["best_selection_score"],
            row["selected_validation_nominal_loss"] + row["selected_weighted_delta_loss"])
        self.assertTrue(row["selected_epoch_matches_rule"])

    def test_hyperparam_weight_is_used_when_resolved_loss_config_is_unavailable(self):
        self.metadata["loss_config"] = None
        self.metadata["hyperparams"] = {"loss": {"delta_weight": 10.0}}
        for row in self.metadata["history"]:
            row["validation_nominal_delta_loss"] = (
                row["validation_nominal_loss"] + 10 * row["validation_delta_loss"])
        score = self.metadata["history"][1]["validation_nominal_delta_loss"]
        self.metadata["best_selection_score"] = score
        self.metadata["selection_rule_minima"]["nominal_delta_loss"]["score"] = score
        row = _selection_row(6, 1, Path("checkpoint.pt"), self.metadata)
        self.assertEqual(row["delta_weight"], 10.0)
        self.assertAlmostEqual(row["selected_weighted_delta_loss"], 0.40)

    def test_missing_or_null_weight_defaults_to_one(self):
        for metadata in (self.metadata,
                         {**self.metadata, "loss_config": {"delta_weight": None}},
                         {**self.metadata, "loss_config": None, "hyperparams": None}):
            with self.subTest(loss_config=metadata.get("loss_config")):
                row = _selection_row(5, 1, Path("checkpoint.pt"), metadata)
                self.assertEqual(row["delta_weight"], 1.0)
                self.assertEqual(row["selected_weighted_delta_loss"], 0.04)
                self.assertAlmostEqual(row["selected_delta_fraction"], 0.20)

    def test_legacy_power_selection_has_no_invented_nominal_minimum(self):
        metadata = copy.deepcopy(self.metadata)
        for key in ("checkpoint_selection", "best_selection_score", "selection_rule_minima"):
            metadata.pop(key)
        metadata.update(best_epoch=5, best_validation_loss=0.10)
        metadata["history"] = [{"epoch": 5, "validation_loss": 0.10},
                               {"epoch": 10, "validation_loss": 0.15}]
        row = _selection_row(4, 0, Path("checkpoint.pt"), metadata)
        self.assertEqual(row["checkpoint_selection"], "all_row_power_loss")
        self.assertIsNone(row["nominal_delta_best_epoch"])
        self.assertIsNone(row["different_rule_winner"])
        self.assertEqual(row["delta_weight"], 1.0)
        self.assertIsNone(row["selected_weighted_delta_loss"])
        self.assertIsNone(row["selected_delta_fraction"])

    def test_inconsistent_recorded_minimum_is_rejected(self):
        self.metadata["selection_rule_minima"]["all_row_power_loss"]["epoch"] = 10
        with self.assertRaisesRegex(ValueError, "minimum"):
            _selection_row(5, 1, Path("checkpoint.pt"), self.metadata)

    def test_saved_epoch_must_follow_selected_rule(self):
        self.metadata.update(best_epoch=5, best_validation_loss=0.10,
                             best_selection_score=0.25)
        with self.assertRaisesRegex(ValueError, "selection rule"):
            _selection_row(5, 1, Path("checkpoint.pt"), self.metadata)

    def test_weight_comparison_reranks_one_saved_trajectory(self):
        metadata = copy.deepcopy(self.metadata)
        metadata["loss_config"] = {"delta_weight": 10.0}
        metadata["history"] = [
            {"epoch": 5, "validation_nominal_loss": 0.1, "validation_delta_loss": 0.04,
             "delta_mae": 0.4},
            {"epoch": 10, "validation_nominal_loss": 0.2, "validation_delta_loss": 0.02,
             "delta_mae": 0.2},
        ]
        row = _weight_rule_row(6, 1, metadata, 1.0)
        self.assertEqual(row["reference_weight_best_epoch"], 5)
        self.assertEqual(row["target_weight_best_epoch"], 10)
        self.assertTrue(row["different_weight_winner"])
        self.assertTrue(row["target_weight_minimum_matches_saved_epoch"])
        self.assertAlmostEqual(row["reference_weight_choice_reference_weight_score"], 0.14)
        self.assertAlmostEqual(row["target_weight_choice_target_weight_score"], 0.4)
        self.assertIsNone(_weight_rule_row(4, 0, {"history": [{"epoch": 1}]}, 1.0))

    def test_weight_control_retains_other_loss_and_selection_settings(self):
        settings = {"epochs": 1000, "checkpoint_selection": "nominal_delta_loss",
                    "loss": {"name": "nominal_delta", "delta_weight": 10.0, "center_weight": 10.0}}
        stripped = _without_delta_weight(settings)
        self.assertEqual(stripped["loss"], {"name": "nominal_delta", "center_weight": 10.0})
        self.assertEqual(stripped["checkpoint_selection"], "nominal_delta_loss")
        self.assertEqual(settings["loss"]["delta_weight"], 10.0)

    def test_seed_notes_follow_saved_controls_for_historical_and_seeded_runs(self):
        old = {"pso": {"pop": 20}}
        new = {"pso": {"seed": 1729, "round_seeds": [1730, 1731],
                       "round_seed_rule": "seed + round (1-based)", "rng": "MT19937"}}
        self.assertIn("Neither run", _pso_seed_note(old, old))
        self.assertIn("not a matched-seed", _pso_seed_note(new, old))
        self.assertIn("schedules match", _pso_seed_note(new, new))
        other = copy.deepcopy(new)
        other["pso"]["round_seeds"][-1] += 1
        self.assertIn("schedules differ", _pso_seed_note(new, other))


if __name__ == "__main__":
    unittest.main()
