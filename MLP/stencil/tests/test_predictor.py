"""Check the stencil's fixed-q policy and objective without optical solves."""
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from MLP.stencil.checkpoint import save_checkpoint
from MLP.stencil.model import BEAM_RADII_OUTPUT_MODE, build_stencil_predictor
from MLP.stencil.predictor import StencilBeamPredictor, StencilPowerPredictor, stencil_cost
from utils import calc


DETECTOR = "p_ITM_p2_i"


class FakeKat:
    """Mutable tracing fixture with explicitly observable fixed-q behavior."""

    def __init__(self, stable=None, calls=None):
        self.ITM = SimpleNamespace(Rc=-1934.0)
        self.ETM = SimpleNamespace(Rc=2245.0)
        self.stable = stable or (lambda itm, etm: True)
        self.calls = [] if calls is None else calls
        self.optical_network = SimpleNamespace(nodes=lambda: ["ITM.p1.i"])

    @property
    def cavArm(self):
        return SimpleNamespace(is_stable=self.stable(self.ITM.Rc, self.ETM.Rc))

    def deepcopy(self):
        result = FakeKat(self.stable, self.calls)
        result.ITM.Rc, result.ETM.Rc = self.ITM.Rc, self.ETM.Rc
        return result

    def parse(self, command):
        q = complex(command.split("q=")[1])
        self.fixed_q_value = SimpleNamespace(qx=q, qy=q)

    def beam_trace(self):
        if not self.cavArm.is_stable:
            raise AssertionError("Unstable geometries must not reach beam_trace.")
        if hasattr(self, "fixed_q_value"):
            q = complex(self.fixed_q_value.qx)
            assert q == complex(self.fixed_q_value.qy)
        else:
            q = complex(self.ITM.Rc, self.ETM.Rc)
        self.calls.append((self.ITM.Rc, self.ETM.Rc, q))
        return {"ITM.p1.i": SimpleNamespace(qx=q)}


class ConstantModel:
    config = {"perturbation_fraction": 0.0033}

    def __init__(self, outputs=None):
        self.outputs = outputs or [math.log1p(100.0), 0.03, -0.05, -0.01, -0.02]
        self.inputs = []

    def eval(self):
        """Fixed fixture outputs have no training-dependent behavior."""
        return self

    def __call__(self, inputs):
        assert inputs.dtype == torch.float64
        self.inputs.append(inputs.clone())
        return torch.tensor(self.outputs, dtype=torch.float64).expand(len(inputs), -1)


def predictor(outputs=None):
    instance = object.__new__(StencilPowerPredictor)
    instance.device = torch.device("cpu")
    instance.model = ConstantModel(outputs)
    instance.detector = DETECTOR
    instance.perturbation_fraction = 0.0033
    instance._trace_base = None
    instance._trace_models = None
    return instance


class StencilPredictorTests(unittest.TestCase):
    def setUp(self):
        controls = patch.multiple(calc, COST_MODE="full", RECORD_FULL_COST=False)
        controls.start()
        self.addCleanup(controls.stop)

    def test_odd_even_reconstruction_and_shared_original_cost(self):
        instance, base = predictor(), FakeKat()
        result = instance.predict_stencil_batch([[-2000.0, 2500.0]], base)[0]
        np.testing.assert_allclose(result.delta_powers, [-0.02, -0.08, -0.03, -0.01], atol=1e-13)
        self.assertEqual(result.valid_flags, (True,) * 5)
        self.assertAlmostEqual(result.nominal_power, 100.0)
        self.assertEqual(result.nominal_q, -2000.0 + 2500.0j)
        expected = 0.5 / 100.0 + 0.5 * (0.10 / 6.6 + 0.04 / 8.25)
        self.assertAlmostEqual(stencil_cost(result, DETECTOR), expected)
        # All four partners use this design's q, rather than their own eigenmodes.
        self.assertEqual([call[2] for call in base.calls], [result.nominal_q] * 5)
        self.assertEqual((base.ITM.Rc, base.ETM.Rc), (-1934.0, 2245.0))

    def test_swarm_snapshots_and_repeated_calls_keep_distinct_nominal_q(self):
        instance, base = predictor(), FakeKat()
        points = np.array([[-2000.0, 2500.0], [-3500.0, 3500.0]])
        for params in (points, points[::-1]):
            results = instance.predict_stencil_batch(params, base)
            np.testing.assert_array_equal(instance.model.inputs[-1].numpy(), params)
            self.assertEqual([result.nominal_q for result in results],
                             [complex(*row) for row in params])
        self.assertEqual(instance.predict_stencil_batch(np.empty((0, 2)), base), [])
        self.assertEqual(len(instance.model.inputs), 2)

    def test_invalid_partner_zero_power_is_large_negative_response(self):
        instance = predictor()
        base = FakeKat(stable=lambda itm, etm: itm <= -1995.0)
        result = instance.predict_stencil_batch([[-2000.0, 2500.0]], base)[0]
        self.assertEqual(result.valid_flags, (True, False, True, True, True))
        self.assertEqual(result.powers[1], 0.0)
        self.assertEqual(result.delta_powers[0], -result.nominal_power)
        self.assertEqual(len(base.calls), 4)  # Unstable partner never traced.
        self.assertTrue(np.isfinite(stencil_cost(result, DETECTOR)))

    def test_invalid_nominal_skips_network_and_beam_trace(self):
        instance, base = predictor(), FakeKat(stable=lambda itm, etm: False)
        result = instance.predict_stencil_batch([[-2000.0, 2500.0]], base)[0]
        self.assertEqual(result.powers, (0.0,) * 5)
        self.assertEqual(result.valid_flags, (False,) * 5)
        self.assertEqual(base.calls, [])
        self.assertEqual(instance.model.inputs, [])
        self.assertEqual(stencil_cost(result, DETECTOR), np.inf)

    def test_negative_and_nonfinite_network_powers_are_not_clipped(self):
        cases = [
            [math.log1p(100.0), 0.0, -101.0, 0.0, 0.0],
            [math.log1p(100.0), np.nan, 0.0, 0.0, 0.0],
            [1000.0, 0.0, 0.0, 0.0, 0.0],
        ]
        for outputs in cases:
            with self.subTest(outputs=outputs):
                instance = predictor(outputs)
                result = instance.predict_stencil_batch([[-2000.0, 2500.0]], FakeKat())[0]
                self.assertEqual(stencil_cost(result, DETECTOR), np.inf)
        self.assertLess(predictor(cases[0]).predict_stencil_batch(
            [[-2000.0, 2500.0]], FakeKat())[0].powers[1], 0.0)

    def test_contract_rejects_wrong_fraction_shape_and_detector(self):
        instance, base = predictor(), FakeKat()
        for params in ([1.0, 2.0], [[1.0, 2.0, 3.0]], [[np.nan, 2.0]]):
            with self.subTest(params=params), self.assertRaises(ValueError):
                instance.predict_stencil_batch(params, base)
        result = instance.predict_stencil_batch([[-2000.0, 2500.0]], base)[0]
        with self.assertRaisesRegex(ValueError, "objective requests"):
            stencil_cost(result, "p_other")
        instance.perturbation_fraction = 0.01
        with self.assertRaisesRegex(ValueError, "perturbation fraction"):
            instance.predict_stencil_batch([[-2000.0, 2500.0]], base)

    def test_pso_and_cost_map_use_same_reconstructed_recorded_powers(self):
        import PSOoptimizer as optimizer
        from analysis import perturbation_cost_map_mlp as cost_map
        from utils.power_results import PowerEvaluationRecorder

        instance, base = predictor(), FakeKat()
        recorder = PowerEvaluationRecorder()
        points = np.array([[-2000.0, 2500.0], [-3500.0, 3500.0]])
        with patch("MLP.stencil.predictor.StencilPowerPredictor", return_value=instance), \
                patch.object(optimizer, "COST_MODE", "full"), \
                patch.object(optimizer, "EVALUATION_MODE", "perturbed"):
            objective = optimizer.main_wrapper_PSO(
                base, DETECTOR, model_path="stencil.pt", surrogate_type="MLP",
                surrogate_variant="stencil", evaluation_recorder=recorder,
            )
            self.assertEqual(objective.mode, "vectorization")
            costs = objective(points)
            self.assertEqual(objective(np.empty((0, 2))).shape, (0,))
        self.assertAlmostEqual(recorder.best["cost"], min(costs))
        expected = instance.predict_stencil_batch([recorder.best["params"]], base)[0]
        self.assertAlmostEqual(recorder.best["powers"]["nominal"], expected.nominal_power)
        # Cost-map helper has its own base template but consumes the identical adapter.
        import utils.finesse_base as finesse_base
        with patch.object(finesse_base, "base_kat", base):
            mapped = cost_map.full_mlp_cost(*points[0], DETECTOR, instance)
        self.assertAlmostEqual(mapped, costs[0])

    def test_nominal_only_does_not_trace_partners(self):
        instance, base = predictor(), FakeKat()
        result = instance.predict_stencil_batch(
            [[-2000.0, 2500.0]], base, evaluation_mode="nominal",
        )[0]
        self.assertEqual(len(base.calls), 1)
        with patch.object(calc, "COST_MODE", "design_power"):
            self.assertAlmostEqual(stencil_cost(result, DETECTOR, nominal_only=True), 0.01)

    def test_real_beam_trace_policy_matches_fresh_scalar_geometries(self):
        from utils.cavity_geometry import kat_manipulation
        from perturbation import calc_perturbed_params
        from utils.finesse_base import gnn_base_kat

        instance = predictor()
        points = [[-1934.0, 2245.0], [-3500.0, 3500.0], [-1434.0, 1745.0]]
        results = instance.predict_stencil_batch(points, gnn_base_kat)
        for (itm, etm), result in zip(points, results):
            nominal = kat_manipulation(itm, etm, gnn_base_kat, include_aperture_maps=False)
            q = instance._input_q(nominal)
            self.assertAlmostEqual(result.nominal_q.real, q.real)
            self.assertAlmostEqual(result.nominal_q.imag, q.imag)
            expected = [q != 0]
            (ip, im), (ep, em), _ = calc_perturbed_params(itm, etm)
            if q != 0:
                for partner_itm, partner_etm in ((ip, etm), (im, etm), (itm, ep), (itm, em)):
                    kat = kat_manipulation(
                        partner_itm, partner_etm, gnn_base_kat,
                        nominal_q_value=q, include_aperture_maps=False,
                    )
                    expected.append(instance._input_q(kat) != 0)
            else:
                expected.extend([False] * 4)
            self.assertEqual(result.valid_flags, tuple(expected))

    def test_cost_map_detects_real_checkpoint_kind_and_preserves_scalar(self):
        from analysis.perturbation_cost_map_mlp import _load_predictor
        from MLP.checkpoint import save_checkpoint as save_scalar
        from MLP.model import build_power_predictor
        from MLP.predictor import MLPPowerPredictor
        from MLP.stencil.checkpoint import save_checkpoint
        from MLP.stencil.model import build_stencil_predictor

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stencil_path, scalar_path = root / "stencil.pt", root / "scalar.pt"
            model = build_stencil_predictor({"hidden_sizes": [4]})
            save_checkpoint(stencil_path, model, DETECTOR)
            loaded = _load_predictor(stencil_path, device="cpu")
            self.assertIsInstance(loaded, StencilPowerPredictor)
            self.assertEqual(loaded.model_kind, "stencil")
            self.assertTrue(all(value.dtype == torch.float64 for value in loaded.model.parameters()))
            save_scalar(scalar_path, build_power_predictor({"hidden_sizes": [4]}), DETECTOR)
            self.assertIsInstance(_load_predictor(scalar_path, device="cpu"), MLPPowerPredictor)

    def test_cost_map_does_not_reinterpret_corrupt_scalar_checkpoint(self):
        from analysis.perturbation_cost_map_mlp import _load_predictor
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.pt"
            torch.save({"schema_version": 99}, path)
            with self.assertRaisesRegex(ValueError, "Unsupported MLP checkpoint schema"):
                _load_predictor(path, device="cpu")

    def test_cost_map_variant_directories_and_resume_guard(self):
        from analysis import perturbation_cost_map_mlp as cost_map

        scalar = cost_map.default_output_path("run9/model.pt", DETECTOR, "full")
        stencil = cost_map.default_output_path(
            "run9/model.pt", DETECTOR, "full", model_kind="stencil",
        )
        self.assertEqual(scalar.parent, cost_map.OUTPUT_DIRECTORY)
        self.assertEqual(stencil.parent, cost_map.STENCIL_OUTPUT_DIRECTORY)
        self.assertNotEqual(scalar, stencil)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "map.npz"
            metadata = {"mlp_checkpoint_path": "stencil.pt", "mlp_checkpoint_sha256": "same-hash",
                        "mlp_model_kind": "stencil"}
            shape = (cost_map.GRID_SIZE, cost_map.GRID_SIZE)
            cost_map._save_checkpoint(
                path, np.ones(shape), np.ones(shape, dtype=bool),
                pd_name=DETECTOR, model_metadata=metadata,
            )
            with self.assertRaisesRegex(ValueError, "different MLP model kind"):
                cost_map._load_or_initialize(
                    path, DETECTOR, False, {**metadata, "mlp_model_kind": "pointwise"},
                )
            costs, completed = cost_map._load_or_initialize(path, DETECTOR, False, metadata)
            np.testing.assert_array_equal(costs, np.ones(shape))
            self.assertTrue(completed.all())


class StencilBeamPredictorTests(unittest.TestCase):
    def test_radius_checkpoint_decodes_metres_and_gates_nominal_geometry(self):
        model = build_stencil_predictor({
            "hidden_sizes": [4], "output_mode": BEAM_RADII_OUTPUT_MODE, "output_size": 2,
        })
        # The second point has stable nominal geometry and an unstable partner.
        rocs = np.array([[-1934., 2245.], [-4005., 4005.], [-1934., 4005.], [np.nan, 2245.]])
        model.set_normalization(rocs[:2])
        model.eval()
        with torch.inference_mode():
            expected = model(torch.as_tensor(rocs[:2])).exp().numpy()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "beam.pt"
            save_checkpoint(path, model)
            predictor = StencilBeamPredictor(path, device="cpu")
            radii = predictor.predict_beam_radii_batch(rocs)
            np.testing.assert_array_equal(radii[:2], expected)
            self.assertTrue(np.isnan(radii[2:]).all())
            self.assertEqual(predictor.predict_beam_radii_batch(np.empty((0, 2))).shape, (0, 2))
            with self.assertRaisesRegex(ValueError, "five-output"):
                StencilPowerPredictor(path, device="cpu")

    def test_radius_predictor_rejects_a_power_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "power.pt"
            save_checkpoint(path, build_stencil_predictor({"hidden_sizes": [4]}), DETECTOR)
            with self.assertRaisesRegex(ValueError, "beam-radii"):
                StencilBeamPredictor(path, device="cpu")


if __name__ == "__main__":
    unittest.main()
