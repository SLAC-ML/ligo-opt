"""Scientific-cohort, missing-label and GP evaluation contracts."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from archive.GP.stencil.data import (
    StencilData, concatenate_data, decode_targets, load_feedback,
    prepare_initial_data, save_prepared_data, targets_from_powers,
)
from archive.GP.stencil.evaluation import (
    cost_shape_metrics, evaluate_model, evaluate_predictions,
    objective_costs, uncertainty_coverage,
)
from utils import calc


def sample_data(powers=None):
    powers = np.asarray([[100., 105., 95., 102., 104.]] if powers is None else powers)
    targets, mask = targets_from_powers(powers)
    count = len(powers)
    return StencilData(np.tile([-2500., 3000.], (count, 1)), targets, mask, powers,
                       np.tile([8.25, 9.9], (count, 1)), tuple(f"design_{i}" for i in range(count)))


class FakeSource(SimpleNamespace):
    def __len__(self):
        return len(self.x)


def feedback_source(powers, *, rocs=(-2500., 3000.), nominal_valid=True, partner_valid=None):
    count = len(powers)
    partner_valid = [True] * 4 if partner_valid is None else partner_valid
    return FakeSource(
        x=torch.tensor([rocs], dtype=torch.float64),
        row_powers=[torch.tensor(powers, dtype=torch.float64)],
        nominal_q_valid=torch.tensor([nominal_valid]),
        fixed_q_valid=torch.tensor([partner_valid]),
        group_sizes=torch.tensor([count]),
        step_sizes=torch.tensor([[abs(rocs[0]) * .0033, abs(rocs[1]) * .0033]], dtype=torch.float64),
        group_ids=["feedback:design_0"],
    )


class StencilGPDataTests(unittest.TestCase):
    def test_pair_targets_round_trip_signed_and_symmetric_response(self):
        data = sample_data()
        np.testing.assert_allclose(data.targets[0], [np.log1p(100.), 5., 0., -1., 3.], rtol=0, atol=1e-14)
        np.testing.assert_allclose(decode_targets(data.targets), data.powers, rtol=0, atol=1e-12)
        self.assertTrue(data.mask.all())

    def test_missing_partners_have_no_fabricated_response_targets(self):
        values, mask = targets_from_powers([[100., np.nan, np.nan, np.nan, np.nan]])
        np.testing.assert_array_equal(mask, [[True, False, False, False, False]])
        self.assertTrue(np.isnan(values[0, 1:]).all())
        # One sign cannot identify both antisymmetric and symmetric coefficients.
        values, mask = targets_from_powers([[100., 105., np.nan, 102., 104.]])
        np.testing.assert_array_equal(mask, [[True, False, False, True, True]])

    def test_failed_zero_q_partner_rejects_entire_complete_feedback_group(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "round1.h5"
            path.write_bytes(b"mock immutable feedback")
            failed = feedback_source([100., 0., 95., 102., 104.],
                                     partner_valid=[False, True, True, True])
            with patch("archive.GP.stencil.data.StencilDataset", return_value=failed):
                data, manifest = load_feedback(path)
            self.assertEqual(len(data), 0)
            self.assertEqual(manifest["failed_native_design_count"], 1)
            self.assertEqual(manifest["stable_failed_design_count"], 1)
            self.assertIn("failed_nominal_or_fixed_q_partner", manifest["excluded_designs"][0]["reasons"])
            self.assertEqual(path.read_bytes(), b"mock immutable feedback")

    def test_valid_zero_partner_is_kept_as_physical_label(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "round1.h5"
            path.write_bytes(b"mock feedback")
            source = feedback_source([100., 0., 95., 102., 104.])
            with patch("archive.GP.stencil.data.StencilDataset", return_value=source):
                data, manifest = load_feedback(path)
            self.assertEqual(len(data), 1)
            self.assertTrue(data.mask.all())
            self.assertEqual(data.powers[0, 1], 0.)
            self.assertEqual(manifest["failed_native_design_count"], 0)
            np.testing.assert_allclose(decode_targets(data.targets), data.powers, atol=1e-12)

    def test_nominal_only_success_and_failed_nominal_have_distinct_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "round1.h5"
            path.write_bytes(b"mock feedback")
            successful = feedback_source([100.], partner_valid=[False] * 4)
            with patch("archive.GP.stencil.data.StencilDataset", return_value=successful):
                data, manifest = load_feedback(path)
            np.testing.assert_array_equal(data.mask, [[True, False, False, False, False]])
            self.assertTrue(np.isnan(data.powers[0, 1:]).all())
            self.assertEqual(manifest["nominal_only_design_count"], 1)
            failed = feedback_source([0.], nominal_valid=False, partner_valid=[False] * 4)
            with patch("archive.GP.stencil.data.StencilDataset", return_value=failed):
                data, manifest = load_feedback(path)
            self.assertEqual(len(data), 0)
            self.assertEqual(manifest["stable_without_valid_target_count"], 1)

    def test_all_five_geometry_filter_is_applied_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "round1.h5"
            path.write_bytes(b"mock feedback")
            source = feedback_source([100., 105., 95., 102., 104.], rocs=(-1000., 1000.))
            with patch("archive.GP.stencil.data.StencilDataset", return_value=source):
                data, manifest = load_feedback(path)
            self.assertEqual(len(data), 0)
            self.assertEqual(manifest["unstable_geometry_design_count"], 1)

    def test_concatenation_preserves_masks_and_rejects_duplicate_observation_ids(self):
        first = sample_data()
        second = StencilData(first.x.copy(), first.targets.copy(), first.mask.copy(),
                             first.powers.copy(), first.steps.copy(), ("new_feedback",))
        combined = concatenate_data([first, second])
        self.assertEqual(combined.ids, ("design_0", "new_feedback"))
        np.testing.assert_array_equal(combined.mask, np.ones((2, 5), dtype=bool))
        with self.assertRaisesRegex(ValueError, "unique"):
            concatenate_data([first, first])

    def test_new_data_persistence_round_trips_without_overwriting(self):
        first = sample_data()
        with tempfile.TemporaryDirectory() as directory:
            paths = save_prepared_data(directory, first, first, {"sources": {}, "count": 1})
            with np.load(paths["data"], allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["train_targets"], first.targets)
                np.testing.assert_array_equal(saved["validation_mask"], first.mask)
                self.assertEqual(saved["train_ids"].tolist(), list(first.ids))
            self.assertEqual(json.loads(paths["manifest"].read_text())["count"], 1)
            with self.assertRaises(FileExistsError):
                save_prepared_data(directory, first, first, {})

    def test_original_run4_cohort_is_verified_without_nn_weights_or_reserved_labels(self):
        with (patch.object(torch.nn.Module, "load_state_dict", side_effect=AssertionError("NN weights reused")),
              patch.object(calc, "_record_full_cost", side_effect=AssertionError("Unexpected cost logging")),
              patch.object(h5py, "File", wraps=h5py.File) as opened):
            train, validation, manifest = prepare_initial_data({"run_name": "stencil_gp_test"})
        self.assertEqual((train.x.shape, validation.x.shape), ((80, 2), (15, 2)))
        self.assertTrue(train.mask.all() and validation.mask.all())
        self.assertTrue(set(train.ids).isdisjoint(validation.ids))
        self.assertEqual(sum(row["source_kind"] == "supplemental_initial" for row in manifest["training_records"]), 17)
        self.assertEqual(manifest["source_power_label_count"], 475)
        self.assertFalse(manifest["trained_weights_reused"])
        self.assertFalse(manifest["evaluation_labels_opened_during_preparation"])
        self.assertFalse(any("evaluation_25" in str(call.args[0]) for call in opened.call_args_list))
        np.testing.assert_allclose(decode_targets(train.targets), train.powers, rtol=1e-14, atol=1e-12)


class StencilGPEvaluationTests(unittest.TestCase):
    def test_cost_matches_existing_objective_including_valid_zero_partner(self):
        powers = np.array([[100., 0., 95., 102., 104.], [200., 200., 200., 200., 200.]])
        steps = np.array([[2., 4.], [3., 5.]])
        actual = objective_costs(powers, steps)
        names = [["p_ITM_p2_i"]] * 3
        with patch.multiple(calc, COST_MODE="full", RECORD_FULL_COST=False,
                            FULL_POWER_WEIGHT=.5, FULL_PERTURBATION_WEIGHT=.5):
            for index, (nominal, ip, im, ep, em) in enumerate(powers):
                reference = calc.calc_cost(None, [[ip], [nominal], [im]], [[ep], [nominal], [em]],
                                           names, names, steps[index], "p_ITM_p2_i")
                self.assertAlmostEqual(actual[index], reference, places=14)
        invalid = powers.copy()
        invalid[0, 1] = -1.
        self.assertTrue(np.isinf(objective_costs(invalid, steps)[0]))

    def test_perfect_predictions_and_zero_response_baseline(self):
        data = sample_data()
        result = evaluate_predictions(data, data.targets, np.ones((1, 5)) * .1)
        self.assertLess(result["power_mae_w"], 1e-12)
        self.assertLess(result["delta_mae_w"], 1e-12)
        self.assertAlmostEqual(result["zero_response_delta_mae_w"], 4.)
        self.assertEqual(result["target_uncertainty"]["coverage_95_percent"], 1.)
        class Model:
            def predict(self, x, return_std=True):
                return data.targets, np.ones_like(data.targets) * .1
        self.assertEqual(evaluate_model(Model(), data), result)

    def test_missing_response_labels_do_not_enter_baseline_or_cost_metrics(self):
        powers = np.array([[100., np.nan, np.nan, np.nan, np.nan]])
        targets, mask = targets_from_powers(powers)
        data = StencilData([[-2500., 3000.]], targets, mask, powers, [[8.25, 9.9]], ("nominal",))
        predicted = np.array([[np.log1p(100.), 100., 50., 100., 50.]])
        result = evaluate_predictions(data, predicted)
        self.assertEqual(result["power_label_count"], 1)
        self.assertEqual(result["delta_label_count"], 0)
        self.assertIsNone(result["zero_response_delta_mae_w"])
        self.assertEqual(result["true_finite_cost_design_count"], 0)
        self.assertIsNone(result["full_cost_mae"])

    def test_target_coverage_uses_physical_std_and_accounts_for_invalid_predictions(self):
        truth = np.zeros((2, 5))
        mean = np.zeros((2, 5))
        mean[0, 1] = 2.
        mean[1, 2] = np.nan
        std = np.ones((2, 5))
        result = uncertainty_coverage(truth, mean, std)
        self.assertEqual(result["per_output"]["a_ITM"]["coverage_95_percent"], .5)
        self.assertEqual(result["per_output"]["b_ITM"]["invalid_prediction_count"], 1)
        std[0, 0] = -1.
        with self.assertRaises(ValueError):
            uncertainty_coverage(truth, mean, std)

    def test_rank_shape_is_invariant_to_monotone_calibration_and_penalizes_invalids(self):
        truth = np.array([[.001, .002], [.003, .004]])
        perfect = cost_shape_metrics(truth, truth, core_threshold=.0031)
        scaled = cost_shape_metrics(truth, truth**2, core_threshold=.0031)
        self.assertAlmostEqual(perfect["global_spearman"], 1.)
        self.assertEqual(perfect["global_spearman"], scaled["global_spearman"])
        self.assertEqual(perfect["low_cost_region_overlap"], scaled["low_cost_region_overlap"])
        invalid = truth.copy()
        invalid[0, 0] = np.nan
        result = cost_shape_metrics(truth, invalid, core_threshold=.0031)
        self.assertEqual(result["invalid_prediction_count"], 1)
        self.assertLess(result["low_cost_region_overlap"]["recall"], 1.)
        self.assertLess(result["global_spearman"], 1.)


if __name__ == "__main__":
    unittest.main()
