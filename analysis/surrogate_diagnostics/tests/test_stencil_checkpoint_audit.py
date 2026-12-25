"""Physical comparison semantics for the stencil saved-checkpoint audit."""

import math

import numpy as np
import unittest
import torch

from analysis.surrogate_diagnostics.stencil_checkpoint_audit import (
    SavedGroup, full_costs, metric_summary, production_predictions,
    raw_predictions, selection_score,
)
from MLP.stencil.model import StencilMLP, encode_deltas


def group(powers, *, q_valid=True):
    itm, etm = -2000., 2500.
    features = np.array([[itm, etm, -1000., 500.],
                         [itm + 6.6, etm, -1000., 500.],
                         [itm - 6.6, etm, -1000., 500.],
                         [itm, etm + 8.25, -1000., 500.],
                         [itm, etm - 8.25, -1000., 500.]])
    if not q_valid:
        features[:, 2:] = 0.
    return SavedGroup("test:0", "test.h5", 0, 1, features,
                      np.asarray(powers, dtype=float), np.array([6.6, 8.25]),
                      q_valid, q_valid)


def constant_stencil(nominal=100., deltas=(-1., -2., -3., -4.)):
    model = StencilMLP(hidden_sizes=[2])
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        z = math.log1p(nominal)
        model.nominal_head.bias.fill_(math.log(math.expm1(z)))
        model.response_head.bias.copy_(encode_deltas(torch.tensor([deltas], dtype=torch.float64))[0])
    return model


class StencilCheckpointAuditTests(unittest.TestCase):
    def test_full_cost_reproduces_five_point_objective_and_invalidity(self):
        powers = np.array([[100., 99., 98., 97., 96.],
                           [100., -1., 98., 97., 96.],
                           [0., 0., 0., 0., 0.]])
        sensitivity, costs, valid = full_costs(powers, np.array([[2., 4.]] * 3))
        self.assertAlmostEqual(sensitivity[0], 1/2 + 2/2 + 3/4 + 4/4)
        self.assertAlmostEqual(costs[0], 0.5/100 + 0.5 * sensitivity[0])
        self.assertEqual(valid.tolist(), [True, False, False])
        self.assertTrue(np.isinf(costs[1:]).all())


    def test_delta_baseline_and_both_negative_shape_are_separate_from_power(self):
        saved = group([100., 99., 98., 97., 96.])
        predicted = np.full((1, 5), 110.)
        metrics = metric_summary([saved], predicted)
        self.assertAlmostEqual(metrics["zero_delta_mae"], 2.5)
        self.assertAlmostEqual(metrics["delta_mae"], 2.5)
        self.assertAlmostEqual(metrics["delta_to_zero_ratio"], 1.)
        self.assertAlmostEqual(metrics["nominal_power_mae"], 10.)
        self.assertEqual(metrics["true_both_negative_ETM_count"], 1)
        self.assertEqual(metrics["predicted_both_negative_ETM_count"], 0)
        self.assertAlmostEqual(metrics["even_ETM_mae"], 3.5)
        self.assertAlmostEqual(metrics["odd_ETM_mae"], 0.5)


    def test_invalid_predictions_are_counted_instead_of_disappearing_from_metrics(self):
        saved = group([100., 99., 98., 97., 96.])
        metrics = metric_summary([saved], np.array([[100., -1., 98., 97., 96.]]))
        self.assertEqual(metrics["negative_predicted_power_count"], 1)
        self.assertEqual(metrics["predicted_invalid_cost_count"], 1)
        self.assertEqual(metrics["full_cost_sample_count"], 0)
        self.assertIsNone(metrics["full_cost_mae"])
        self.assertAlmostEqual(metrics["delta_mae"], 25.)


    def test_production_uses_trace_flags_not_saved_zero_q_lock_failure(self):
        saved = group([0., 0., 0., 0., 0.], q_valid=False)
        model = constant_stencil()
        traced = saved.features.copy()[None]
        traced[:, :, 2:] = [-1000., 500.]
        flags = np.ones((1, 5), dtype=bool)
        prediction = production_predictions(model, [saved], "stencil1", traced, flags)
        np.testing.assert_allclose(prediction[0], [100., 99., 98., 97., 96.], rtol=0, atol=1e-10)
        # Only an independently invalid trace enforces the production zero rule.
        flags[:, 0] = False
        prediction = production_predictions(model, [saved], "stencil1", traced, flags)
        self.assertTrue(np.array_equal(prediction, np.zeros((1, 5))))


    def test_invalid_partner_changes_response_to_minus_nominal_without_clipping_heads(self):
        saved = group([100., 99., 98., 97., 96.])
        model = constant_stencil()
        flags = np.ones((1, 5), dtype=bool)
        flags[:, 2] = False
        raw = raw_predictions(model, [saved], "stencil1")
        predicted = production_predictions(model, [saved], "stencil1", saved.features[None], flags)
        self.assertAlmostEqual(raw[0, 2], 98.)
        self.assertEqual(predicted[0, 2], 0.)
        self.assertAlmostEqual(predicted[0, 2] - predicted[0, 0], -100.)


    def test_joint_selection_reconstructs_physical_targets_without_extra_row_loss(self):
        saved = group([100., 99., 98., 97., 96.])
        model = constant_stencil()
        payload = {"training_metadata": {"loss_config": {"delta_weight": 10.}, "delta_scale_w": 8.9}}
        self.assertAlmostEqual(selection_score(model, payload, [saved], "stencil1"), 0., delta=1e-20)
        # A coherent 10 W nominal bias does not invent a response error.
        shifted = constant_stencil(110.)
        criterion_score = selection_score(shifted, payload, [saved], "stencil1")
        self.assertGreater(criterion_score, 0)
        output = raw_predictions(shifted, [saved], "stencil1")
        np.testing.assert_allclose(output[0, 1:] - output[0, 0], saved.deltas, rtol=0, atol=1e-10)

if __name__ == "__main__":
    unittest.main()
