"""Deterministic acquisition and simulation-free feedback/replay contracts."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from archive.GP.stencil.acquisition import StencilExpectedImprovement
from archive.GP.stencil.checkpoint import load_checkpoint
from archive.GP.stencil.data import StencilData, targets_from_powers
from archive.GP.stencil.predictor import GPStencilPredictor, decode_targets, full_costs
from archive.GP.stencil import run
from utils import calc
from utils.cavity_stability import stable_stencil_mask


class AnalyticPosterior:
    """A deterministic backend with nonconstant mean and latent uncertainty."""

    def __init__(self):
        self.calls = []

    def predict(self, inputs, return_std=True):
        x = np.asarray(inputs)
        if not stable_stencil_mask(x).all():
            raise AssertionError("Unstable input reached GP inference")
        self.calls.append(x.copy())
        t = (x[:, 0] + 3000.) / 1000.
        mean = np.column_stack((np.log1p(200.) + .1 * t, .05 * t, .01 * t**2,
                                .08 * t, -.01 * t))
        std = np.tile([.03, .02, .01, .03, .01], (len(x), 1))
        return (mean, std) if return_std else mean


class AcquisitionContracts(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[-2600., 2900.], [-2800., 3100.], [-3200., 3000.]])

    def acquisition(self, **kwargs):
        predictor = GPStencilPredictor(AnalyticPosterior())
        return StencilExpectedImprovement(predictor, .03, samples=32, seed=203, **kwargs)

    def test_frozen_mc_is_identical_for_repeated_split_and_reordered_candidates(self):
        whole = self.acquisition()
        expected = whole(self.x)
        np.testing.assert_array_equal(whole(self.x), expected)
        split = self.acquisition()
        actual = np.concatenate((split(self.x[:1]), split(self.x[1:])))
        np.testing.assert_array_equal(actual, expected)
        reversed_acquisition = self.acquisition()
        np.testing.assert_array_equal(reversed_acquisition(self.x[::-1])[::-1], expected)
        self.assertTrue((expected < 0).any())
        record = whole.selected_record(self.x[0])
        self.assertEqual(record["acquisition_score"], expected[0])
        self.assertGreater(record["cost_at_mean_targets"], 0.)
        self.assertNotEqual(record["acquisition_score"], record["cost_at_mean_targets"])

    def test_all_five_stability_guard_precedes_gp_inference(self):
        model = AnalyticPosterior()
        predictor = GPStencilPredictor(model)
        unstable = np.array([[-1000., 1000.]])
        result = predictor.predict(unstable)
        self.assertEqual(model.calls, [])
        self.assertTrue(np.isinf(result["cost_at_mean_targets"]).all())
        acquisition = StencilExpectedImprovement(predictor, .03, samples=8)
        self.assertTrue(np.isinf(acquisition(unstable)).all())
        self.assertEqual(model.calls, [])
        result = predictor.predict(np.vstack((self.x[:1], unstable)))
        self.assertEqual(len(model.calls), 1)
        np.testing.assert_array_equal(model.calls[0], self.x[:1])
        self.assertEqual(result["eligible"].tolist(), [True, False])

    def test_invalid_posterior_draws_keep_full_monte_carlo_denominator(self):
        class PrescribedCosts:
            fraction, length_m = .0033, 3994.47

            def posterior_costs(self, inputs, base_normals):
                count = len(inputs)
                return {"cost_samples": np.tile([[.1], [np.inf], [.9], [np.inf]], (1, count)),
                        "mean": np.zeros((count, 5)), "std": np.ones((count, 5)),
                        "powers": np.ones((count, 5)), "cost_at_mean_targets": np.ones(count)}
        acquisition = StencilExpectedImprovement(PrescribedCosts(), 1., samples=4)
        np.testing.assert_allclose(acquisition(self.x[:1]), [-.25], rtol=0, atol=1e-15)
        record = acquisition.selected_record(self.x[0])
        self.assertEqual(record["valid_sample_fraction"], .5)
        self.assertEqual(record["expected_improvement"], .25)

    def test_observed_and_nearby_designs_are_excluded_before_model_call(self):
        acquisition = self.acquisition(excluded_inputs=self.x[:1], min_separation_m=1.)
        requested = np.vstack((self.x[0], self.x[0] + [.5, 0.], self.x[1]))
        scores = acquisition(requested)
        self.assertTrue(np.isinf(scores[:2]).all())
        self.assertTrue(np.isfinite(scores[2]))
        calls = acquisition.predictor.model.calls
        np.testing.assert_array_equal(np.concatenate(calls), self.x[1:2])
        with self.assertRaisesRegex(ValueError, "ineligible|duplicates"):
            acquisition.selected_record(self.x[0])

    def test_posterior_sample_objective_matches_physical_cost_without_recording(self):
        powers = np.array([[100., 105., 95., 102., 104.], [200., 0., 200., 202., 198.]])
        steps = np.array([[8.25, 9.9], [8., 10.]])
        samples = np.stack((powers, powers * 2))
        actual = full_costs(samples, steps)
        names = [["p_ITM_p2_i"]] * 3
        with patch.multiple(calc, COST_MODE="full", RECORD_FULL_COST=False,
                            FULL_POWER_WEIGHT=.5, FULL_PERTURBATION_WEIGHT=.5):
            for sample in range(2):
                for index, (nominal, ip, im, ep, em) in enumerate(samples[sample]):
                    reference = calc.calc_cost(None, [[ip], [nominal], [im]], [[ep], [nominal], [em]],
                                               names, names, steps[index], "p_ITM_p2_i")
                    self.assertAlmostEqual(actual[sample, index], reference, places=14)
        self.assertTrue(np.isinf(full_costs(np.array([[-1., 0., 0., 0., 0.]]), steps[:1])[0]))


def fixture_data():
    x = np.array([[-2500., 2700.], [-2800., 2900.], [-3100., 3100.], [-3400., 3300.]])
    nominal = np.array([180., 200., 220., 210.])
    coefficients = np.array([[.08, .01, -.05, .02], [.05, .02, -.03, .01],
                             [-.04, .01, .06, .03], [.03, -.01, .02, .01]])
    targets = np.column_stack((np.log1p(nominal), coefficients))
    powers = decode_targets(targets)
    train = StencilData(x, targets, np.ones((4, 5), dtype=bool), powers, np.abs(x) * .0033,
                        tuple(f"initial_{i}" for i in range(4)))
    vx = np.array([[-2700., 2800.], [-3200., 3200.]])
    vt = targets[[1, 2]].copy()
    validation = StencilData(vx, vt, np.ones((2, 5), dtype=bool), decode_targets(vt),
                             np.abs(vx) * .0033, ("validation_0", "validation_1"))
    return train, validation


class RunnerContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.training, self.validation = fixture_data()
        self.source = self.root / "immutable_source.txt"
        self.source.write_text("synthetic initial Finesse labels for integration tests\n")
        self.manifest = {"schema_version": 1, "detector": "p_ITM_p2_i",
                         "sources": {"fixture": {"path": str(self.source), "sha256": run.file_hash(self.source)}},
                         "training_design_ids": list(self.training.ids),
                         "validation_design_ids": list(self.validation.ids)}
        self.config = json.loads(run.DEFAULT_CONFIG_PATH.read_text())
        self.config["run_name"] = "gp_test"
        self.config["runtime"] = {"device": "cpu"}
        self.config["total_rounds"] = 2
        self.config["gp"].update(maxiter=2, n_restarts=0)
        self.config["pso"].update(pop=3, max_iter=2)
        self.config["acquisition"].update(samples=8, fallback_grid_n=5)
        self.config["paths"] = {"data_dir": "archive/GP/stencil/data/test", "models_dir": "archive/GP/stencil/models/test",
                                  "output_dir": "analysis/gp_test", "grid": "analysis/no_grid.npz"}
        self.calls = []
        self.fail_feedback = False
        self.interrupt_after_write = False
        self.partial_write = False

    def prepare(self, *args, **kwargs):
        return self.training, self.validation, deepcopy(self.manifest)

    def physical_record(self, path, params, config):
        value = json.loads(Path(path).read_text())
        if value.get("complete") is not True or not np.array_equal(np.asarray(value["params"]), params):
            raise RuntimeError("Incomplete or mismatched mock feedback")
        powers = np.asarray(value["powers"], dtype=float)
        if powers.shape != (5,):
            raise RuntimeError("Incomplete mock stencil")
        return {"params": np.asarray(params).tolist(),
                "powers": dict(zip(("nominal", "ITM_plus", "ITM_minus", "ETM_plus", "ETM_minus"), powers.tolist())),
                "delta": (np.abs(params) * .0033).tolist(), "pd_name": "p_ITM_p2_i", "model_path": None,
                "evaluation_mode": "perturbed", "cost_mode": "full", "power_weight": .5,
                "perturbation_weight": .5, "cost": float(full_costs(powers[None], np.abs(params)[None] * .0033)[0])}

    def feedback(self, path, **kwargs):
        value = json.loads(Path(path).read_text())
        params, powers = np.asarray(value["params"]), np.asarray(value["powers"])
        if value["valid"]:
            targets, mask = targets_from_powers(powers[None])
            data = StencilData(params[None], targets, mask, powers[None], np.abs(params)[None] * .0033,
                               (f"{Path(path).resolve()}:design_0",))
        else:
            data = StencilData(np.empty((0, 2)), np.empty((0, 5)), np.empty((0, 5), dtype=bool),
                               np.empty((0, 5)), np.empty((0, 2)), ())
        return data, {"retained_design_count": len(data), "failed_native_design_count": int(not value["valid"]),
                      "source": {"path": str(path), "sha256": run.file_hash(path)}}

    def oracle(self, params, path, config):
        self.calls.append(np.asarray(params).copy())
        path = Path(path)
        if path.exists():
            raise AssertionError("Oracle tried to append/replay an existing file")
        if self.partial_write:
            path.write_bytes(b'{"incomplete":')
            raise RuntimeError("Simulated interruption during five-point evaluation")
        nominal = 1000. if len(self.calls) == 1 else 800.
        powers = [nominal] * 5
        if self.fail_feedback:
            powers[1] = 0.
        path.write_text(json.dumps({"complete": True, "valid": not self.fail_feedback,
                                    "params": np.asarray(params).tolist(), "powers": powers}))
        record = self.physical_record(path, params, config)
        if self.interrupt_after_write:
            raise RuntimeError("Simulated interruption after complete feedback")
        return record

    def execute(self, **kwargs):
        with (patch.object(run, "prepare_initial_data", side_effect=self.prepare),
              patch.object(run, "_feedback_record", side_effect=self.physical_record),
              patch.object(run, "load_feedback", side_effect=self.feedback)):
            return run.execute(self.config, repo_root=self.root, oracle=self.oracle,
                               make_reports=False, **kwargs)

    def test_two_round_feedback_retains_best_true_design_and_resume_never_resimulates(self):
        result = self.execute()
        self.assertEqual(len(self.calls), 2)
        self.assertEqual([record["training_designs"] for record in result["rounds"]], [5, 6])
        self.assertEqual(result["best_verified"]["round"], 1)
        self.assertAlmostEqual(result["best_verified"]["cost"], .0005)
        self.assertEqual(result["best_online"]["round"], 1)
        for number, record in enumerate(result["rounds"], 1):
            self.assertTrue(record["accepted_for_training"])
            self.assertNotEqual(record["proposal"]["acquisition_score"], record["physical_record"]["cost"])
            self.assertEqual(record["proposal"]["mc_seed"], self.config["seeds"]["mc"] + number)
        model, _ = load_checkpoint(result["final_checkpoint"], device="cpu")
        self.assertEqual(len(model.X), 6)
        base, _ = load_checkpoint(self.root / self.config["paths"]["models_dir"] / "base_gp.npz", device="cpu")
        np.testing.assert_array_equal(base.target_mean, model.target_mean)
        np.testing.assert_array_equal(base.target_scale, model.target_scale)
        checkpoints = {path: run.file_hash(path) for path in (self.root / self.config["paths"]["models_dir"]).glob("*.npz")}
        with patch.object(run, "fit_model", side_effect=AssertionError("Completed resume retrained")):
            resumed = self.execute(resume=True)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(resumed["best_verified"], result["best_verified"])
        self.assertEqual([record["training_designs"] for record in resumed["rounds"]], [5, 6])
        self.assertEqual(checkpoints, {path: run.file_hash(path) for path in checkpoints})
        self.assertEqual(run.file_hash(self.source), self.manifest["sources"]["fixture"]["sha256"])

    def test_failed_feedback_uses_budget_without_training_or_false_incumbent(self):
        self.config["total_rounds"] = 1
        self.fail_feedback = True
        result = self.execute()
        self.assertEqual(len(self.calls), 1)
        record = result["rounds"][0]
        self.assertFalse(record["accepted_for_training"])
        self.assertEqual(record["training_designs"], 4)
        self.assertEqual(result["best_verified"]["source"], "initial_training")
        self.assertIsNone(result["best_online"])
        model, _ = load_checkpoint(result["final_checkpoint"], device="cpu")
        np.testing.assert_array_equal(model.X, self.training.x)
        np.testing.assert_array_equal(model.Y, self.training.targets)

    def test_source_manifest_change_blocks_resume_before_simulation(self):
        self.execute(prepare_only=True)
        self.manifest["sources"]["fixture"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.execute(resume=True)
        self.assertEqual(self.calls, [])

    def test_partial_feedback_is_preserved_and_resume_refuses_replay(self):
        self.config["total_rounds"] = 1
        self.partial_write = True
        with self.assertRaisesRegex(RuntimeError, "interruption"):
            self.execute()
        pending = self.root / self.config["paths"]["data_dir"] / "round1.pending.h5"
        before = pending.read_bytes()
        self.partial_write = False
        with self.assertRaisesRegex(RuntimeError, "incomplete|Preserved"):
            self.execute(resume=True)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(pending.read_bytes(), before)
        self.assertFalse(pending.with_name("round1.h5").exists())

    def test_complete_pending_feedback_is_recovered_without_another_oracle_call(self):
        self.config["total_rounds"] = 1
        self.interrupt_after_write = True
        with self.assertRaisesRegex(RuntimeError, "interruption"):
            self.execute()
        pending = self.root / self.config["paths"]["data_dir"] / "round1.pending.h5"
        before = pending.read_bytes()
        self.interrupt_after_write = False
        result = self.execute(resume=True)
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(pending.exists())
        self.assertEqual(pending.with_name("round1.h5").read_bytes(), before)
        self.assertTrue(result["rounds"][0]["accepted_for_training"])

    def test_completed_physical_record_tampering_is_rejected(self):
        self.config["total_rounds"] = 1
        self.execute()
        path = self.root / self.config["paths"]["data_dir"] / "rounds/round1.json"
        record = json.loads(path.read_text())
        record["physical_record"]["cost"] *= .5
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "physical|Finesse|record|feedback"):
            self.execute(resume=True)
        self.assertEqual(len(self.calls), 1)

    def test_config_validation_and_artifact_path_guards(self):
        mutations = [lambda c: c["acquisition"].update(samples=7),
                     lambda c: c["pso"].update(pop=0),
                     lambda c: c["physics"].update(stability_policy="legacy"),
                     lambda c: c["seeds"].update(mc=True),
                     lambda c: c.update(total_rounds=-1)]
        for mutate in mutations:
            config = deepcopy(self.config)
            mutate(config)
            with self.subTest(config=config), self.assertRaises(ValueError):
                run.validate_run_config(config)
        config = deepcopy(self.config)
        config["paths"]["models_dir"] = "MLP/stencil/models/run4"
        with self.assertRaisesRegex(ValueError, "under"):
            run.run_paths(config, self.root)
        config["paths"]["models_dir"] = config["paths"]["data_dir"]
        with self.assertRaises(ValueError):
            run.run_paths(config, self.root)

    def test_candidate_search_excludes_holdout_and_attempts_and_restores_rng(self):
        model, _ = run.fit_model(self.training.x, self.training.targets, self.training.mask,
                                 input_bounds=self.config["input_bounds"], config=self.config["gp"], seed=13,
                                 device="cpu")
        attempts = [[-3800., 3500.]]
        captured = []

        def acquisition_factory(*args, **kwargs):
            acquisition = StencilExpectedImprovement(*args, **kwargs)
            captured.append(acquisition)
            return acquisition

        previous = np.random.get_state()
        with patch.object(run, "StencilExpectedImprovement", side_effect=acquisition_factory):
            params, _ = run.select_candidate(model, self.training, attempts, run._incumbent(self.training),
                                             self.config, 1, validation_inputs=self.validation.x)
        current = np.random.get_state()
        self.assertEqual(previous[0], current[0])
        np.testing.assert_array_equal(previous[1], current[1])
        self.assertEqual(previous[2:], current[2:])
        excluded = np.vstack((self.training.x, self.validation.x, attempts))
        self.assertTrue(np.isinf(captured[0](excluded)).all())
        self.assertGreater(np.linalg.norm(excluded - params, axis=1).min(),
                           self.config["acquisition"]["min_separation_m"])

    def test_pso_import_preserves_an_existing_spawn_context(self):
        code = """
import multiprocessing as mp
mp.set_start_method('spawn')
from archive.GP.stencil.pso import load_pso_class
PSO = load_pso_class()
assert mp.get_start_method() == 'spawn'
assert PSO.__name__ == 'SteppablePSO'
print('existing context preserved')
"""
        completed = subprocess.run([sys.executable, "-c", code],
                                   cwd=Path(__file__).resolve().parents[4],
                                   text=True, capture_output=True, timeout=60, check=False)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("existing context preserved", completed.stdout)


if __name__ == "__main__":
    unittest.main()
