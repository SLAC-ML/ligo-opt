"""Ensure the common-domain grid audit does not count exclusions as NN errors."""

import unittest

import numpy as np

from analysis.surrogate_diagnostics.stencil_stability_grid_audit import complete_case_metrics, point_record, power_costs
from analysis.surrogate_diagnostics.stencil_grid_audit import metric_subset


class StableGridAuditTests(unittest.TestCase):
    def test_rank_excludes_better_out_of_domain_costs(self):
        params = np.array([[-2500., 2600.], [-2600., 2700.], [-2700., 2800.]])
        true = np.array([.001, .003, .004])
        domain = np.array([False, True, True])
        record = point_record(1, params, true, true, domain)
        self.assertEqual(record["cached_true_cost_rank_among_eligible_finite"], 1)
        self.assertEqual(record["cached_cost_relative_gap_from_eligible_cached_best"], 0)
        self.assertIsNone(point_record(0, params, true, true, domain)["cached_true_cost_rank_among_eligible_finite"])

    def test_geometry_exclusion_is_not_an_invalid_prediction_in_shared_metrics(self):
        metrics = metric_subset(np.array([np.inf, .003, np.inf]), np.array([.001, .003, .004]), [False, True, True])
        self.assertEqual(metrics["selected_count"], 2)
        self.assertEqual(metrics["invalid_prediction_count"], 1)
        self.assertEqual(metrics["jointly_finite_count"], 1)

    def test_zero_response_comparator_uses_same_predicted_nominal(self):
        settings = {"cost_mode": "full", "power_weight": .5, "perturbation_weight": .5}
        powers = np.array([[200., 199., 199., 199., 199.], [200., -1., 199., 199., 199.]])
        cost, zero = power_costs(powers, np.array([[10., 10.], [10., 10.]]), settings)
        self.assertAlmostEqual(cost[0], .2025)
        self.assertTrue(np.isinf(cost[1]))
        np.testing.assert_allclose(zero, [.0025, .0025])

    def test_complete_case_metrics_use_one_denominator_for_all_models(self):
        predictions = {"a": np.array([.003, .004, np.inf]), "b": np.array([.003, .005, .006])}
        selected, metrics = complete_case_metrics(predictions, np.array([.002, .003, .004]),
                                                  np.array([False, True, True]), np.array([False, True, False]))
        np.testing.assert_array_equal(selected, [False, True, False])
        self.assertEqual(metrics["a"]["common_all_models_jointly_finite_cost"]["selected_count"], 1)
        self.assertEqual(metrics["b"]["common_all_models_jointly_finite_cost"]["selected_count"], 1)


if __name__ == "__main__":
    unittest.main()
