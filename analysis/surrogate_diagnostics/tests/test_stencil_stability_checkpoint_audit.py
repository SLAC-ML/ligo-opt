"""Prevent out-of-domain rejection from masquerading as prediction accuracy."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from analysis.surrogate_diagnostics.stencil_stability_checkpoint_audit import (
    cohort_exposure, evaluate_cohort, group_stability, prediction_for_policy,
)


def group(itm=-2000., etm=2500., power=100.):
    features = np.tile([itm, etm, 0., 1.], (5, 1))
    steps = np.abs([itm, etm]) * .0033
    for index, axis, sign in ((1, 0, 1), (2, 0, -1), (3, 1, 1), (4, 1, -1)):
        features[index, axis] += sign * steps[axis]
    return SimpleNamespace(features=features, powers=np.full(5, power), steps=steps,
                           deltas=np.zeros(4), valid_fixed_q=True, nominal_q_valid=True,
                           group_id=f"{itm}_{etm}", group_index=0, round=0)


class CountingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.samples = 0

    def forward(self, inputs):
        self.samples += len(inputs)
        outputs = torch.zeros((len(inputs), 5), dtype=torch.float64)
        outputs[:, 0] = np.log1p(100.)
        return outputs


class StencilStabilityCheckpointAuditTests(unittest.TestCase):
    def test_stable_zero_label_retained_and_unstable_positive_label_excluded(self):
        self.assertEqual(group_stability([group(power=0.), group(-4100., power=100.)]).tolist(), [True, False])

    def test_run3_production_never_invokes_model_on_rejected_geometry(self):
        model = CountingModel()
        groups = [group(), group(-4100., power=0.)]
        predictions, accepted = prediction_for_policy(model, groups, "stencil3", "production",
                                                      np.stack([g.features for g in groups]), np.ones((2, 5), dtype=bool))
        self.assertEqual(model.samples, 1)
        self.assertEqual(accepted.tolist(), [True, False])
        self.assertTrue(np.isnan(predictions[1]).all())

    def test_rejected_zero_placeholder_never_improves_cohort_mae(self):
        groups = [group(power=90.), group(-4100., power=0.)]
        row, records, _ = evaluate_cohort(CountingModel(), groups, "stencil3", "base", "initial_all", "production",
                                          np.stack([g.features for g in groups]), np.ones((2, 5), dtype=bool))
        self.assertEqual(row["requested_groups"], 2)
        self.assertEqual(row["rejected_groups"], 1)
        self.assertEqual(row["groups"], 1)
        self.assertAlmostEqual(row["power_mae"], 10.)
        self.assertEqual(len(records), 1)

    def test_raw_extrapolation_is_still_evaluated_and_labeled(self):
        model = CountingModel()
        groups = [group(-4100., power=0.)]
        row, _, _ = evaluate_cohort(model, groups, "stencil3", "final", "initial_validation_excluded", "raw",
                                    np.stack([g.features for g in groups]), np.ones((1, 5), dtype=bool))
        self.assertEqual(model.samples, 1)
        self.assertEqual(row["exposure"], "excluded_geometry_extrapolation")
        self.assertAlmostEqual(row["power_mae"], 100.)

    def test_all_rejected_cohort_has_no_power_accuracy_score(self):
        groups = [group(-4100., power=0.)]
        row, records, deltas = evaluate_cohort(CountingModel(), groups, "stencil3", "base", "initial_validation_excluded", "production",
                                               np.stack([g.features for g in groups]), np.ones((1, 5), dtype=bool))
        self.assertEqual(row["groups"], 0)
        self.assertIsNone(row["power_mae"])
        self.assertEqual((records, deltas), ([], []))

    def test_own_feedback_fit_is_not_labeled_as_holdout(self):
        self.assertEqual(cohort_exposure("stencil3", "final", "stencil3_feedback_stable"), "own_feedback_replay_fit")
        self.assertEqual(cohort_exposure("stencil3", "base", "stencil3_feedback_stable"), "adaptive_feedback_labels_not_trained_by_this_checkpoint")
        self.assertEqual(cohort_exposure("stencil3", "final", "initial_validation_stable"), "checkpoint_selection_holdout")


if __name__ == "__main__":
    unittest.main()
