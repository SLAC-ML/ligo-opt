"""All-five gating tests: geometry math, saved policy, and no invalid solves."""

from dataclasses import replace
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from MLP.stencil.checkpoint import save_checkpoint
from MLP.stencil.model import build_stencil_predictor
from MLP.stencil.predictor import StencilPowerPredictor, stencil_cost
from MLP.stencil.tests.test_predictor import DETECTOR, FakeKat, predictor
from utils import calc
from utils.cavity_stability import (
    DEFAULT_CAVITY_LENGTH_M, cavity_g, stable_stencil_mask,
    stencil_stability_flags, validate_stability_policy,
)


GOOD = [-2500.0, 2600.0]
# Nominal g is positive, but each +/- neighborhood crosses a g=0 boundary.
BAD_PARTNER = [-4000.0, 4000.0]


class StabilityMathTests(unittest.TestCase):
    def test_signed_convention_and_perturbation_order(self):
        from perturbation import calc_perturbed_params
        points = np.asarray([GOOD, BAD_PARTNER, [-1434., 1745.]])
        flags = stencil_stability_flags(points)
        for index, (itm, etm) in enumerate(points):
            (ip, im), (ep, em), _ = calc_perturbed_params(itm, etm)
            geometries = [(itm, etm), (ip, etm), (im, etm), (itm, ep), (itm, em)]
            gs = np.asarray([cavity_g(i, e) for i, e in geometries])
            np.testing.assert_array_equal(flags[index], (gs > 0) & (gs < 1))
        self.assertTrue(flags[1, 0])
        self.assertFalse(flags[1].all())
        np.testing.assert_array_equal(stable_stencil_mask(points), flags.all(axis=1))

    def test_invalid_rocs_and_critical_boundaries_are_ineligible(self):
        length = DEFAULT_CAVITY_LENGTH_M
        points = [[0, 2600], [-2500, 0], [np.nan, 2600], [-2500, np.inf],
                  [-length, 2600], [-2500, length], [-length / 2, length / 2]]
        self.assertFalse(stable_stencil_mask(points).any())
        self.assertTrue(np.isnan(cavity_g(0, 2600)))
        self.assertTrue(np.isnan(cavity_g(-2500, np.inf)))
        self.assertEqual(stencil_stability_flags(np.empty((0, 2))).shape, (0, 5))
        for policy in (None, "nominal", 3):
            with self.assertRaises(ValueError):
                validate_stability_policy(policy)
        for value in (0, -1, np.nan, np.inf, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                stencil_stability_flags([GOOD], length_m=value)
        with self.assertRaises(ValueError):
            stencil_stability_flags([1, 2])

    def test_agrees_with_native_stability_away_from_critical_boundaries(self):
        from utils.finesse_base import gnn_base_kat
        points = [GOOD, BAD_PARTNER, [-1934., 2245.], [-1434., 1745.], [-3500., 3500.],
                  [-4000., 3900.], [-3990., 4000.]]
        model = gnn_base_kat.deepcopy()
        for itm, etm in points:
            model.ITM.Rc, model.ETM.Rc = itm, etm
            g = cavity_g(itm, etm)
            self.assertEqual(bool(model.cavArm.is_stable), bool(0 < g < 1))


class StabilityPipelineTests(unittest.TestCase):
    def setUp(self):
        settings = patch.multiple(calc, COST_MODE="full", RECORD_FULL_COST=False)
        settings.start()
        self.addCleanup(settings.stop)

    def all_five_predictor(self):
        instance = predictor()
        instance.stability_policy = "all_five"
        instance.cavity_length_m = DEFAULT_CAVITY_LENGTH_M
        return instance

    def test_predictor_skips_trace_and_network_for_unstable_partner(self):
        instance = self.all_five_predictor()
        with patch("MLP.stencil.predictor._TraceModels", side_effect=AssertionError("must not trace")):
            result = instance.predict_stencil_batch([BAD_PARTNER], FakeKat())[0]
        self.assertTrue(result.valid_flags[0])
        self.assertFalse(all(result.valid_flags))
        self.assertEqual(instance.model.inputs, [])
        self.assertEqual(stencil_cost(result, DETECTOR), np.inf)
        # Even positive fabricated powers cannot bypass the cost adapter's gate.
        self.assertEqual(stencil_cost(replace(result, powers=(100.,) * 5), DETECTOR), np.inf)

    def test_mixed_batch_infers_only_eligible_designs_and_preserves_q(self):
        instance, base = self.all_five_predictor(), FakeKat()
        results = instance.predict_stencil_batch([BAD_PARTNER, GOOD], base)
        np.testing.assert_array_equal(instance.model.inputs[0].numpy(), [GOOD])
        self.assertEqual(len(base.calls), 5)
        self.assertEqual([entry[2] for entry in base.calls], [complex(*GOOD)] * 5)
        self.assertEqual(stencil_cost(results[0], DETECTOR), np.inf)
        self.assertTrue(np.isfinite(stencil_cost(results[1], DETECTOR)))

    def test_native_partner_failure_also_excludes_whole_stencil(self):
        instance = self.all_five_predictor()
        base = FakeKat(stable=lambda itm, etm: itm <= -2495.)
        result = instance.predict_stencil_batch([GOOD], base)[0]
        self.assertEqual(result.valid_flags, (True, False, True, True, True))
        self.assertEqual(instance.model.inputs, [])
        self.assertEqual(stencil_cost(result, DETECTOR), np.inf)

    def test_calc_defensive_gate_rejects_positive_powers_for_any_cost_mode(self):
        powers, names = [[100.]] * 3, [[DETECTOR]] * 3
        for mode in ("design_power", "perturbation", "full"):
            with patch.object(calc, "COST_MODE", mode):
                self.assertEqual(calc.calc_cost(
                    None, powers, powers, names, names, [13.2, 13.2], DETECTOR,
                    nominal_rocs=BAD_PARTNER, stability_policy="all_five"), np.inf)
        with self.assertRaisesRegex(ValueError, "requires nominal_rocs"):
            calc.calc_cost(None, powers, powers, names, names, [1., 1.], DETECTOR,
                           stability_policy="all_five")

    def test_checkpoint_policy_is_automatic_and_old_checkpoints_stay_legacy(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            model = build_stencil_predictor({"hidden_sizes": [4]})
            for metadata, expected in (({}, "legacy"), ({"stability_policy": "all_five",
                    "cavity_length_m": DEFAULT_CAVITY_LENGTH_M}, "all_five")):
                save_checkpoint(path, model, DETECTOR, metadata)
                loaded = StencilPowerPredictor(path, device="cpu")
                self.assertEqual(loaded.stability_policy, expected)
                self.assertEqual(loaded.cavity_length_m, DEFAULT_CAVITY_LENGTH_M)

    def test_finesse_rejection_runs_nothing_and_writes_no_feedback(self):
        import PSOoptimizer as optimizer
        with patch.object(optimizer, "_power_output", side_effect=AssertionError("no solve")) as solve:
            objective = optimizer.main_wrapper_PSO(None, DETECTOR, stability_policy="all_five")
            self.assertEqual(objective(BAD_PARTNER), np.inf)
            solve.assert_not_called()

    def test_valid_finesse_candidate_keeps_five_evaluations_and_record(self):
        import PSOoptimizer as optimizer
        from utils.power_results import PowerEvaluationRecorder
        recorder = PowerEvaluationRecorder()
        with patch.object(optimizer, "_power_output", return_value=([DETECTOR], [100.], 3 + 4j)) as solve, \
                patch.object(optimizer, "kat_manipulation", return_value=None):
            objective = optimizer.main_wrapper_PSO(None, DETECTOR, stability_policy="all_five",
                                                   evaluation_recorder=recorder)
            cost = objective(GOOD)
            self.assertEqual(solve.call_count, 5)
            self.assertTrue(np.isfinite(cost))
            self.assertEqual(recorder.verified_record(GOOD, cost)["powers"]["nominal"], 100.)

    def test_pso_gates_before_predictor_and_records_valid_candidate(self):
        import PSOoptimizer as optimizer
        from utils.power_results import PowerEvaluationRecorder
        instance = self.all_five_predictor()
        recorder = PowerEvaluationRecorder()
        with patch("MLP.stencil.predictor.StencilPowerPredictor", return_value=instance):
            objective = optimizer.main_wrapper_PSO(
                FakeKat(), DETECTOR, model_path="model.pt", surrogate_type="MLP",
                surrogate_variant="stencil", evaluation_recorder=recorder)
            costs = objective([BAD_PARTNER, GOOD])
            self.assertEqual(costs[0], np.inf)
            self.assertTrue(np.isfinite(costs[1]))
            self.assertEqual(recorder.verified_record(GOOD, costs[1])["params"].tolist(), GOOD)
            with patch.object(instance, "predict_stencil_batch", side_effect=AssertionError("no NN")):
                self.assertTrue(np.isinf(objective([BAD_PARTNER])).all())
            with self.assertRaisesRegex(ValueError, "cannot be disabled"):
                optimizer.main_wrapper_PSO(None, DETECTOR, model_path="model.pt", surrogate_type="MLP",
                    surrogate_variant="stencil", stability_policy="legacy")

    def test_explicit_gate_also_protects_pointwise_surrogates(self):
        import PSOoptimizer as optimizer
        mocked = Mock()
        with patch.object(optimizer, "GNNPowerPredictor", return_value=mocked), \
                patch.object(optimizer, "_ReusableGNNKats"):
            objective = optimizer.main_wrapper_PSO(None, DETECTOR, model_path="scalar.pt",
                                                   stability_policy="all_five")
            self.assertTrue(np.isinf(objective([BAD_PARTNER])).all())
            mocked.run_batch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
