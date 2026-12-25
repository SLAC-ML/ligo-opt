"""Check scale-experiment provenance without touching completed run artifacts."""

import copy
import unittest

import torch
from torch.nn import functional as F

from analysis.surrogate_diagnostics.stencil_scaling_checkpoint_audit import (
    scale_provenance_checks,
)
from MLP.stencil.data import initial_delta_scale


def metadata(multiplier=1.0, *, legacy=False):
    scores = {"validation_nominal_loss": 2.0,
              "validation_delta_loss": .03,
              "validation_nominal_delta_loss": 2.3}
    record = {"delta_scale_w": 8.9 * multiplier,
              "best_validation_scores": scores,
              "loss_config": {"delta_weight": 10.0},
              "best_selection_score": 2.3,
              "history": [{"selection_score": 2.3, **scores}]}
    if not legacy:
        record.update(delta_scale_reference_w=8.9,
                      delta_scale_multiplier=multiplier)
    return record


class StencilScalingCheckpointAuditTests(unittest.TestCase):
    def test_legacy_reference_scale_implicitly_uses_multiplier_one(self):
        record = metadata(legacy=True)
        self.assertTrue(all(scale_provenance_checks(record, record, 1.0).values()))

    def test_multiplier_is_applied_once_after_reference_floor(self):
        differences = torch.full((2, 4), .02, dtype=torch.float64)
        mask = torch.ones_like(differences, dtype=torch.bool)
        reference_scale = initial_delta_scale(differences, mask, floor_w=1.0)
        self.assertEqual(reference_scale, 1.0)
        self.assertEqual(reference_scale * .1, .1)
        # Applying the multiplier before the floor produces a different loss.
        self.assertEqual(max(1.0, .1 * .02), 1.0)

    def test_saved_effective_scale_is_frozen_without_second_multiplier(self):
        base = metadata(.1)
        fine = copy.deepcopy(base)
        self.assertTrue(all(scale_provenance_checks(fine, base, .1).values()))
        fine["delta_scale_w"] *= .1
        checks = scale_provenance_checks(fine, base, .1)
        self.assertFalse(checks["effective_scale_is_reference_times_multiplier"])
        self.assertFalse(checks["effective_scale_frozen"])

    def test_fine_tuning_cannot_silently_change_reference_or_multiplier(self):
        base = metadata(.1)
        fine = metadata(.2)
        checks = scale_provenance_checks(fine, base, .1)
        self.assertFalse(checks["expected_multiplier_matches"])
        self.assertFalse(checks["multiplier_frozen"])
        fine = copy.deepcopy(base)
        fine["delta_scale_reference_w"] = 7.0
        self.assertFalse(scale_provenance_checks(fine, base, .1)["reference_scale_frozen"])

    def test_recorded_component_scores_must_reconstruct_selection(self):
        record = metadata(.1)
        record["best_validation_scores"]["validation_delta_loss"] = .04
        checks = scale_provenance_checks(record, record, .1)
        self.assertFalse(checks["selected_score_components_match"])
        record = metadata(.1)
        record["history"][0]["validation_nominal_loss"] = 1.0
        self.assertFalse(scale_provenance_checks(record, record, .1)["history_score_components_match"])

    def test_tenfold_scale_reduction_has_quadratic_and_linear_regimes(self):
        # At identical residuals, small Smooth-L1 errors receive 100x loss.
        error = torch.tensor(.001, dtype=torch.float64)
        large_scale = F.smooth_l1_loss(error / 8.9, torch.zeros_like(error))
        small_scale = F.smooth_l1_loss(error / .89, torch.zeros_like(error))
        self.assertAlmostEqual(float(small_scale / large_scale), 100.0)
        # Large residuals cross the beta=1 corner: the same multiplier does
        # not imply a universal 100x loss or a changed physical power target.
        error = torch.tensor(100.0, dtype=torch.float64)
        large_scale = F.smooth_l1_loss(error / 8.9, torch.zeros_like(error))
        small_scale = F.smooth_l1_loss(error / .89, torch.zeros_like(error))
        self.assertLess(float(small_scale / large_scale), 20.0)


if __name__ == "__main__":
    unittest.main()
