"""Exact GPyTorch parity, device selection, and portable checkpoint contracts."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
import torch

from archive.GP.stencil.checkpoint import load_checkpoint, save_checkpoint
from archive.GP.stencil.model import (GPStencilModel, _ExactOutputGP, _gpytorch_objective,
                              matern52_kernel, negative_log_marginal_likelihood,
                              resolve_device)
from archive.GP.stencil.training import fit_model


class GPyTorchBackendTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(43)
        self.bounds = np.array([[-4134., -1434.], [1745., 4245.]])
        self.unit = rng.uniform(.1, .9, (11, 2))
        self.X = self.bounds[:, 0] + self.unit * np.diff(self.bounds, axis=1).ravel()
        u, v = self.unit.T
        self.Y = np.column_stack([5 + u + v, np.sin(3*u), v*v, u*v, np.cos(4*v)])
        self.theta = np.log([.3, .7, 1.4])
        self.config = {"n_restarts": 0, "maxiter": 3, "noise_variance": 1e-8}

    def test_kernel_and_summed_nll_autograd_match_numpy_reference(self):
        y = (self.Y[:, 1] - self.Y[:, 1].mean()) / self.Y[:, 1].std()
        gp = _ExactOutputGP(torch.tensor(self.unit, dtype=torch.float64),
                            torch.tensor(y, dtype=torch.float64), 1e-8, 1e-10, self.theta)
        actual_cov = gp.covar_module(gp.train_inputs[0]).to_dense().detach().numpy()
        np.testing.assert_allclose(actual_cov, matern52_kernel(self.unit, self.unit, self.theta),
                                   rtol=2e-14, atol=2e-14)
        expected, gradient = negative_log_marginal_likelihood(self.theta, self.unit, y, 1e-8, 1e-10)
        actual, actual_gradient = _gpytorch_objective(gp, self.theta)
        self.assertAlmostEqual(actual, expected, places=8)
        np.testing.assert_allclose(actual_gradient, gradient, rtol=2e-9, atol=2e-8)
        # Physical noise remains below GPyTorch's default floor; numerical
        # jitter is separately applied once to the conditioning covariance.
        np.testing.assert_array_equal(gp.likelihood.noise.detach().numpy(), np.full(11, 1e-8))
        self.assertEqual(gp.likelihood.numerical_jitter, 1e-10)

    def test_latent_mean_std_and_masks_match_numpy_reference(self):
        mask = np.ones_like(self.Y, dtype=bool)
        mask[:3, 1:] = False
        targets = np.where(mask, self.Y, np.nan)
        model = GPStencilModel(self.bounds, self.config, device="cpu")
        model.log_parameters = np.repeat(self.theta[None], 5, axis=0)
        model.fit(self.X, targets, mask, refit=False)
        unit_query = np.array([[.04, .05], [.46, .56], [1.1, .5]])
        query = self.bounds[:, 0] + unit_query * np.diff(self.bounds, axis=1).ravel()
        mean, std = model.predict(query)
        for j in range(5):
            x = self.unit[mask[:, j]]
            y = (targets[mask[:, j], j] - model.target_mean[j]) / model.target_scale[j]
            covariance = matern52_kernel(x, x, self.theta)
            covariance.flat[::len(x)+1] += 1e-8 + 1e-10
            factor = cho_factor(covariance, lower=True)
            cross = matern52_kernel(x, unit_query, self.theta)
            expected_mean = model.target_mean[j] + model.target_scale[j] * cross.T @ cho_solve(factor, y)
            projected = solve_triangular(factor[0], cross, lower=True)
            expected_std = model.target_scale[j] * np.sqrt(np.exp(self.theta[2]) - np.sum(projected**2, axis=0))
            np.testing.assert_allclose(mean[:, j], expected_mean, rtol=2e-11, atol=2e-11)
            np.testing.assert_allclose(std[:, j], expected_std, rtol=2e-10, atol=2e-11)
        tensor_mean, tensor_std = model.predict_torch(torch.tensor(query))
        self.assertEqual(tensor_mean.device.type, "cpu")
        self.assertEqual(tensor_mean.dtype, torch.float64)
        np.testing.assert_array_equal(tensor_mean.numpy(), mean)
        np.testing.assert_array_equal(tensor_std.numpy(), std)
        self.assertEqual(model.predict(np.empty((0, 2)))[0].shape, (0, 5))

    def test_device_errors_are_explicit_and_auto_does_not_search_idle_devices(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(resolve_device("auto"), torch.device("cpu"))
            with self.assertRaisesRegex(ValueError, "cannot access CUDA"):
                resolve_device("cuda:0")
        with patch("torch.cuda.is_available", return_value=True), patch("torch.cuda.device_count", return_value=4):
            self.assertEqual(resolve_device("auto"), torch.device("cuda:0"))
            self.assertEqual(resolve_device("cuda:3"), torch.device("cuda:3"))
            with self.assertRaisesRegex(ValueError, "does not exist"):
                resolve_device("cuda:4")
        for invalid in ("invalid", "mps", "cpu:0", "cuda:-1"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                resolve_device(invalid)

    def test_schema_one_legacy_checkpoint_reloads_without_backend_metadata(self):
        model, _ = fit_model(self.X, self.Y, config=self.config, refit=False, device="cpu")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.npz"
            save_checkpoint(path, model, {"round": 0})
            with np.load(path, allow_pickle=False) as archive:
                arrays = {key: archive[key].copy() for key in archive.files}
            payload = json.loads(str(arrays["payload_json"]))
            payload.pop("backend")
            for key in model.backend_metadata:
                payload["fit_summary"].pop(key, None)
            arrays["payload_json"] = np.array(json.dumps(payload))
            np.savez_compressed(path, **arrays)
            restored, metadata = load_checkpoint(path, device="cpu")
            self.assertEqual(metadata, {"round": 0})
            self.assertEqual(restored.fit_summary["backend"], "gpytorch")
            np.testing.assert_array_equal(restored.target_mean, model.target_mean)
            np.testing.assert_array_equal(restored.target_scale, model.target_scale)
            for actual, expected in zip(restored.predict(self.X), model.predict(self.X)):
                np.testing.assert_array_equal(actual, expected)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_fit_prediction_and_cross_device_checkpoint(self):
        # The shared server's GPUs 0--2 run user jobs; use the fourth GPU for
        # this brief test when visible, otherwise the first visible device.
        device = "cuda:3" if torch.cuda.device_count() > 3 else "cuda:0"
        cpu, _ = fit_model(self.X, self.Y, config=self.config, refit=False, device="cpu")
        gpu, summary = fit_model(self.X, self.Y, config=self.config, refit=True, device=device)
        self.assertEqual(summary["device"], device)
        self.assertEqual(summary["backend"], "gpytorch")
        self.assertTrue(all(output["nll"] <= output["initial_nll"] + 1e-8 for output in summary["outputs"]))
        self.assertTrue(all(next(output.parameters()).device.type == "cuda" for output in gpu._posteriors))
        gpu.log_parameters = cpu.log_parameters.copy()
        gpu.fit(self.X, self.Y, refit=False)
        for actual, expected in zip(gpu.predict(self.X), cpu.predict(self.X)):
            np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=2e-9)
        tensors = gpu.predict_torch(self.X)
        self.assertTrue(all(tensor.device == gpu.device for tensor in tensors))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gpu.npz"
            save_checkpoint(path, gpu)
            restored, _ = load_checkpoint(path, device="cpu")
            self.assertEqual(restored.device, torch.device("cpu"))
            np.testing.assert_array_equal(restored.target_mean, gpu.target_mean)
            np.testing.assert_array_equal(restored.target_scale, gpu.target_scale)
            for actual, expected in zip(restored.predict(self.X), gpu.predict(self.X)):
                np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=2e-9)


if __name__ == "__main__":
    unittest.main()
