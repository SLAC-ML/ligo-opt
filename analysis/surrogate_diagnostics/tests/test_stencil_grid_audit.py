"""Check analytic guards and invalid-cost accounting used by the cached grid."""

import unittest

import numpy as np
import torch

from analysis.surrogate_diagnostics.stencil_grid_audit import analytic_flags, guarded_predictions, metric_subset, trajectory_for_saved_run


class ConstantStencil:
    config = {"perturbation_fraction": .0033}

    def __init__(self, odd=0., even=-.003):
        self.odd, self.even = odd, even

    def __call__(self, params):
        return torch.tensor([[np.log1p(282.), self.odd, self.even, self.odd, self.even]], dtype=torch.float64).repeat(len(params), 1)


class StencilGridAuditTests(unittest.TestCase):
    def test_grid_selects_the_matching_saved_trajectory_and_rejects_missing_run(self):
        metadata = {"settings": {"surrogate_type": "MLP", "surrogate_variant": "stencil",
                                 "experiment": {"run_number": 2}}}
        summary = {"online": {"stencil_run1": {"best": 1}, "stencil_run2": {"best": 2}}}
        self.assertEqual(trajectory_for_saved_run(summary, metadata), ("stencil_run2", {"best": 2}))
        with self.assertRaisesRegex(ValueError, "no original online records for stencil_run2"):
            trajectory_for_saved_run({"online": {"stencil_run1": {"best": 1}}}, metadata)

    def test_nominal_and_each_partner_receive_geometric_guard(self):
        params = np.array([[-2600., 2600.], [-4134., 1745.], [-1396., 2600.]])
        flags, steps = analytic_flags(params, .0033)
        self.assertTrue(flags[0].all())
        self.assertFalse(flags[1].any())
        self.assertTrue(flags[2, 0])
        self.assertFalse(flags[2, 1])
        np.testing.assert_allclose(steps, np.abs(params) * .0033)

    def test_invalid_partner_is_zero_but_negative_network_power_rejected(self):
        params = np.array([[-2600., 2600.], [-1396., 2600.], [-4134., 1745.]])
        settings = {"cost_mode": "full", "power_weight": .5, "perturbation_weight": .5}
        powers, costs, flags, raw = guarded_predictions(ConstantStencil(), params, settings)
        self.assertTrue(np.isfinite(costs[:2]).all())
        self.assertEqual(powers[1, 1], 0.)
        self.assertTrue(np.isposinf(costs[2]))
        np.testing.assert_array_equal(powers[2], 0.)
        _, invalid_cost, _, _ = guarded_predictions(ConstantStencil(even=-300.), params[:1], settings)
        self.assertTrue(np.isposinf(invalid_cost[0]))

    def test_metrics_keep_invalid_prediction_count_and_denominator_explicit(self):
        result = metric_subset(np.array([2., np.inf, 9., 1.]), np.array([1., 2., 3., np.inf]), np.array([True, True, True, False]))
        self.assertEqual(result["selected_count"], 3)
        self.assertEqual(result["jointly_finite_count"], 2)
        self.assertEqual(result["invalid_prediction_count"], 1)
        self.assertEqual(result["mean_absolute_cost_error"], 3.5)
        self.assertEqual(result["median_absolute_relative_cost_error"], 1.5)


if __name__ == "__main__":
    unittest.main()
