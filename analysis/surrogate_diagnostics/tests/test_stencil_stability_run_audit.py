"""Geometry boundaries and saved subset invariants in the run3 analysis."""

from copy import deepcopy
import unittest

import numpy as np

from analysis.surrogate_diagnostics.stencil_stability_run_audit import (
    comparison_metrics, strict_geometry_mask, verify_eligibility,
)


class StencilStabilityRunAuditTests(unittest.TestCase):
    def test_all_five_required_and_critical_boundaries_excluded(self):
        length = 3994.47
        geometry = np.tile(np.array([-2600., 2600.]), (5, 5, 1))
        geometry[1, 4] = [-10000., 2600.]  # unstable partner only
        geometry[2, :, 0] = -length  # g=0
        geometry[3, :, :] = [-length / 2, length / 2]  # g=1
        geometry[4, 1, 0] = 0
        mask, g = strict_geometry_mask(geometry, length)
        self.assertEqual(mask.tolist(), [True, False, False, False, False])
        self.assertTrue(np.all((g[0] > 0) & (g[0] < 1)))
        with self.assertRaisesRegex(ValueError, "shape"):
            strict_geometry_mask(geometry[:, :4], length)

    def test_saved_eligibility_must_match_geometry_and_original_split(self):
        mask = [True, False, True, False]
        training = {"base_stability_mask": mask, "train_group_indices": [1, 2],
                    "validation_group_indices": [3, 0],
                    "eligible_train_group_indices": [2], "excluded_train_group_indices": [1],
                    "eligible_validation_group_indices": [0], "excluded_validation_group_indices": [3],
                    "eligible_base_train_group_count": 1, "excluded_base_train_group_count": 1,
                    "eligible_base_validation_group_count": 1, "excluded_base_validation_group_count": 1}
        verify_eligibility(training, mask)
        for key, replacement in (("base_stability_mask", [True] * 4),
                                 ("eligible_train_group_indices", [1, 2]),
                                 ("excluded_validation_group_indices", []),
                                 ("eligible_base_validation_group_count", 2)):
            bad = deepcopy(training)
            bad[key] = replacement
            with self.assertRaises(ValueError):
                verify_eligibility(bad, mask)

    def test_percent_changes_are_explicitly_adaptive_comparisons(self):
        comparison = comparison_metrics({"best_true_full_cost": 1.03, "delta_mae": 0.5},
                                        {"best_true_full_cost": 1., "delta_mae": 1.})
        changes = comparison["percent_change_run3_relative_to_reference"]
        self.assertAlmostEqual(changes["best_true_full_cost"], 3.)
        self.assertAlmostEqual(changes["delta_mae"], -50.)
        self.assertFalse(comparison["online_comparison_is_paired"])


if __name__ == "__main__":
    unittest.main()
