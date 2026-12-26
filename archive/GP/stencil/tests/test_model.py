"""Numerical and persistence contracts for the independent exact GPs."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.optimize._numdiff import approx_derivative

from archive.GP.stencil.checkpoint import load_checkpoint, save_checkpoint
from archive.GP.stencil.model import (GPStencilModel, matern52_kernel,
                              negative_log_marginal_likelihood)


class GPStencilModelTests(unittest.TestCase):
    def setUp(self):
        generator = np.random.default_rng(7)
        self.bounds = np.array([[-4134., -1434.], [1745., 4245.]])
        self.unit = generator.uniform(0.1, 0.9, (12, 2))
        self.X = self.bounds[:, 0] + self.unit * np.diff(self.bounds, axis=1).ravel()
        u, v = self.unit.T
        self.Y = np.column_stack([5 + u + v, np.sin(u * 3), v * v,
                                  u * v, np.cos(v * 4)])
        self.config = {"n_restarts": 0, "maxiter": 25, "noise_variance": 1e-8}

    def model(self, refit=False, mask=None):
        model = GPStencilModel(self.bounds, self.config, device="cpu")
        model.fit(self.X, self.Y, mask, refit=refit)
        return model

    def test_kernel_analytic_gradient(self):
        theta = np.log([.3, .7, 1.4])
        covariance, analytical = matern52_kernel(self.unit, self.unit[:4], theta, gradients=True)
        numerical = approx_derivative(lambda value: matern52_kernel(self.unit, self.unit[:4], value).ravel(),
                                      theta, method="3-point").reshape(12, 4, 3)
        np.testing.assert_allclose(analytical, numerical, rtol=1e-6, atol=1e-9)
        self.assertTrue(np.isfinite(covariance).all())

    def test_marginal_likelihood_analytic_gradient(self):
        theta = np.log([.3, .7, 1.4])
        y = (self.Y[:, 1] - self.Y[:, 1].mean()) / self.Y[:, 1].std()
        loss = lambda value: negative_log_marginal_likelihood(value, self.unit, y, 1e-6, 1e-10)
        numerical = approx_derivative(lambda value: np.array([loss(value)[0]]), theta,
                                      method="3-point").ravel()
        np.testing.assert_allclose(loss(theta)[1], numerical, rtol=1e-5, atol=1e-6)

    def test_interpolation_and_latent_uncertainty(self):
        model = self.model()
        mean, std = model.predict(self.X)
        np.testing.assert_allclose(mean, self.Y, atol=2e-6)
        self.assertTrue(np.all(std >= 0))
        far = self.bounds[:, 1] + np.array([4000., 4000.])
        _, far_std = model.predict(far[None])
        self.assertTrue(np.all(far_std > std.max(axis=0)))
        np.testing.assert_array_equal(model.predict(self.X, return_std=False), mean)

    def test_fit_improves_likelihood_and_normalization_is_frozen(self):
        model = self.model(refit=True)
        for output in model.fit_summary["outputs"]:
            self.assertLessEqual(output["nll"], output["initial_nll"] + 1e-9)
        original_mean, original_scale = model.target_mean.copy(), model.target_scale.copy()
        updated_y = np.vstack([self.Y, self.Y[:1] + 100.])
        model.fit(np.vstack([self.X, self.X[:1] + 10.]), updated_y, refit=False)
        np.testing.assert_array_equal(model.target_mean, original_mean)
        np.testing.assert_array_equal(model.target_scale, original_scale)

    def test_missing_responses_only_condition_available_outputs(self):
        mask = np.ones_like(self.Y, dtype=bool)
        mask[:3, 1:] = False
        targets = self.Y.copy()
        targets[~mask] = np.nan
        model = GPStencilModel(self.bounds, self.config, device="cpu")
        summary = model.fit(self.X, targets, mask, refit=False)
        self.assertEqual([value["observations"] for value in summary["outputs"]], [12, 9, 9, 9, 9])
        mean, std = model.predict(self.X)
        self.assertTrue(np.isfinite(mean).all() and np.isfinite(std).all())
        np.testing.assert_allclose(mean[mask], self.Y[mask], atol=2e-6)

    def test_checkpoint_reproduces_posterior_and_refuses_overwrite(self):
        model = self.model(refit=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "base.npz"
            save_checkpoint(path, model, {"round": 0})
            restored, metadata = load_checkpoint(path, device="cpu")
            self.assertEqual(metadata, {"round": 0})
            for original, loaded in zip(model.predict(self.X), restored.predict(self.X)):
                np.testing.assert_array_equal(loaded, original)
            self.assertEqual(restored.fit_summary, model.fit_summary)
            with self.assertRaises(FileExistsError):
                save_checkpoint(path, model)
            save_checkpoint(path, model, overwrite=True)

    def test_invalid_data_and_configuration_are_rejected(self):
        with self.assertRaises(ValueError):
            GPStencilModel(config={"noise_variance": -1})
        with self.assertRaises(ValueError):
            GPStencilModel(config={"typo": 1})
        invalid = self.Y.copy()
        invalid[0, 0] = np.nan
        with self.assertRaises(ValueError):
            GPStencilModel().fit(self.X, invalid)
        mask = np.ones_like(self.Y, dtype=bool)
        mask[:, 2] = False
        with self.assertRaises(ValueError):
            GPStencilModel().fit(self.X, self.Y, mask)


if __name__ == "__main__":
    unittest.main()
