"""Device-resident posterior sampling must retain the physical EI semantics."""

import unittest

import numpy as np
import torch

from archive.GP.stencil.acquisition import StencilExpectedImprovement
from archive.GP.stencil.predictor import (GPStencilPredictor, decode_targets, decode_targets_torch,
                                  full_costs, full_costs_torch)
from utils.cavity_stability import stable_stencil_mask


class NumpyPosterior:
    def __init__(self):
        self.calls = []

    def predict(self, inputs, return_std=True):
        x = np.asarray(inputs)
        if not stable_stencil_mask(x).all():
            raise AssertionError("An unstable geometry reached the posterior")
        self.calls.append(x.copy())
        t = (x[:, 0] + 3000.) / 1000.
        mean = np.column_stack((np.log1p(200.) + .1 * t, .05 * t, .01 * t**2,
                                .08 * t, -.01 * t))
        std = np.tile([.03, .02, .01, .03, .01], (len(x), 1))
        return (mean, std) if return_std else mean


class TorchPosterior(NumpyPosterior):
    def __init__(self, device):
        super().__init__()
        self.device = torch.device(device)

    def predict(self, *args, **kwargs):
        raise AssertionError("The NumPy posterior must not be called for a Torch model")

    def predict_torch(self, inputs, return_std=True):
        x = torch.as_tensor(inputs, dtype=torch.float64, device=self.device)
        reference = x.detach().cpu().numpy()
        if not stable_stencil_mask(reference).all():
            raise AssertionError("An unstable geometry reached the Torch posterior")
        self.calls.append(reference.copy())
        t = (x[:, 0] + 3000.) / 1000.
        mean = torch.stack((np.log1p(200.) + .1 * t, .05 * t, .01 * t**2,
                            .08 * t, -.01 * t), dim=-1)
        std = torch.tensor([.03, .02, .01, .03, .01], dtype=x.dtype,
                           device=self.device).expand(len(x), -1)
        return (mean, std) if return_std else mean


class DeviceAcquisitionTests(unittest.TestCase):
    device = "cpu"

    def setUp(self):
        self.x = np.array([[-2600., 2900.], [-2800., 3100.], [-3200., 3000.]])

    def predictor(self):
        return GPStencilPredictor(TorchPosterior(self.device))

    def acquisition(self):
        return StencilExpectedImprovement(self.predictor(), .03, samples=32, seed=203)

    def test_device_cost_arithmetic_matches_numpy_including_invalid_samples(self):
        generator = np.random.default_rng(17)
        targets = generator.normal(0., .2, (11, 3, 5))
        targets[..., 0] += np.log1p(200.)
        targets[0, 0, 0] = -1.                 # Negative nominal power.
        targets[1, 1, 1] = 1000.               # Negative partner power.
        targets[2, 2, 0] = np.inf              # Overflow cannot become improvement.
        targets[3, 0, 4] = np.nan
        steps = np.abs(self.x) * .0033
        actual_powers = decode_targets_torch(torch.as_tensor(targets, device=self.device))
        actual_costs = full_costs_torch(actual_powers, steps)
        self.assertEqual(actual_costs.device.type, torch.device(self.device).type)
        reference_powers = decode_targets(targets)
        np.testing.assert_allclose(actual_powers.cpu(), reference_powers, rtol=2e-14, atol=2e-13)
        expected = full_costs(reference_powers, steps)
        np.testing.assert_array_equal(torch.isfinite(actual_costs).cpu(), np.isfinite(expected))
        np.testing.assert_allclose(actual_costs.cpu(), expected, rtol=2e-14, atol=1e-14)

    def test_sampling_stays_on_device_and_numpy_public_api_is_preserved(self):
        normals = np.random.default_rng(13).normal(size=(32, 5))
        predictor = self.predictor()
        actual = predictor.posterior_costs_torch(self.x, normals)
        expected = GPStencilPredictor(NumpyPosterior()).posterior_costs(self.x, normals)
        for name, value in actual.items():
            self.assertIsInstance(value, torch.Tensor)
            self.assertEqual(value.device.type, torch.device(self.device).type)
            self.assertFalse(value.requires_grad)
            np.testing.assert_allclose(value.cpu(), expected[name], rtol=5e-13, atol=5e-13)
        public = predictor.posterior_costs(self.x, normals)
        self.assertTrue(all(isinstance(value, np.ndarray) for value in public.values()))
        for name, value in public.items():
            np.testing.assert_allclose(value, expected[name], rtol=5e-13, atol=5e-13)

    def test_stability_guard_precedes_torch_inference(self):
        predictor = self.predictor()
        unstable = np.array([[-1000., 1000.]])
        result = predictor.posterior_costs_torch(unstable, np.zeros((8, 5)))
        self.assertEqual(predictor.model.calls, [])
        self.assertTrue(torch.isinf(result["cost_samples"]).all())
        mixed = predictor.predict_torch(np.vstack((self.x[:1], unstable)))
        np.testing.assert_array_equal(predictor.model.calls[0], self.x[:1])
        np.testing.assert_array_equal(mixed["eligible"].cpu(), [True, False])

    def test_ei_records_match_numpy_and_fixed_draws_survive_batching(self):
        expected_acquisition = StencilExpectedImprovement(GPStencilPredictor(NumpyPosterior()),
                                                         .03, samples=32, seed=203)
        expected = expected_acquisition(self.x)
        acquisition = self.acquisition()
        self.assertEqual(acquisition._device_normals.device.type, torch.device(self.device).type)
        np.testing.assert_allclose(acquisition(self.x), expected, rtol=5e-13, atol=1e-15)
        actual_record, expected_record = (acquisition.selected_record(self.x[0]),
                                          expected_acquisition.selected_record(self.x[0]))
        for name in actual_record:
            np.testing.assert_allclose(actual_record[name], expected_record[name],
                                       rtol=5e-13, atol=5e-13)
        split = self.acquisition()
        np.testing.assert_allclose(np.concatenate((split(self.x[:1]), split(self.x[1:]))),
                                   expected, rtol=5e-13, atol=1e-15)
        reordered = self.acquisition()
        np.testing.assert_allclose(reordered(self.x[::-1])[::-1], expected, rtol=5e-13, atol=1e-15)
        previous_calls = len(acquisition.predictor.model.calls)
        acquisition(self.x)
        self.assertEqual(len(acquisition.predictor.model.calls), previous_calls)

    def test_invalid_draws_still_count_in_tensor_ei_denominator(self):
        class PrescribedCosts:
            fraction, length_m = .0033, 3994.47

            def posterior_costs(_, inputs, base_normals):
                n = len(inputs)
                device = torch.device(self.device)
                return {"cost_samples": torch.tensor([[.1], [torch.inf], [.9], [torch.inf]],
                                                      dtype=torch.float64, device=device).expand(-1, n),
                        "mean": torch.zeros((n, 5), dtype=torch.float64, device=device),
                        "std": torch.ones((n, 5), dtype=torch.float64, device=device),
                        "powers": torch.ones((n, 5), dtype=torch.float64, device=device),
                        "cost_at_mean_targets": torch.ones(n, dtype=torch.float64, device=device)}

        acquisition = StencilExpectedImprovement(PrescribedCosts(), 1., samples=4)
        np.testing.assert_allclose(acquisition(self.x[:1]), [-.25], rtol=0, atol=1e-15)
        record = acquisition.selected_record(self.x[0])
        self.assertEqual(record["valid_sample_fraction"], .5)
        self.assertEqual(record["expected_improvement"], .25)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class CudaAcquisitionTests(DeviceAcquisitionTests):
    device = "cuda:3" if torch.cuda.device_count() > 3 else "cuda:0"


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class ActualGPIntegrationTests(unittest.TestCase):
    def test_actual_gp_cuda_posterior_and_ei_match_cpu(self):
        from archive.GP.stencil.model import GPStencilModel

        x = np.array([[-2500., 2700.], [-2800., 2900.], [-3100., 3100.],
                      [-3400., 3300.], [-3200., 2600.]])
        t = (x[:, 0] + 3000.) / 1000.
        targets = np.column_stack((np.log1p(200.) + .1 * t, .05 * t, .01 * t**2,
                                   .08 * t, -.01 * t))
        queries = np.array([[-2600., 2900.], [-2800., 3100.], [-3200., 3000.]])
        cpu = GPStencilModel(config={"n_restarts": 0, "maxiter": 2}, device="cpu")
        cuda = GPStencilModel(config=cpu.config, device=CudaAcquisitionTests.device)
        # The fixed kernel makes this a backend parity check rather than a test
        # of optimizer sensitivity to CPU/CUDA floating-point differences.
        cpu.fit(x, targets, refit=False)
        cuda.fit(x, targets, refit=False)
        self.assertTrue(all(gp.train_inputs[0].device.type == "cuda" for gp in cuda._posteriors))
        predictor = GPStencilPredictor(cuda)
        posterior = predictor.posterior_costs_torch(queries, np.zeros((8, 5)))
        self.assertTrue(all(value.device.type == "cuda" for value in posterior.values()))
        for actual, expected in zip(cuda.predict(queries), cpu.predict(queries)):
            np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-11)
        gpu_ei = StencilExpectedImprovement(predictor, .03, samples=32, seed=203)
        cpu_ei = StencilExpectedImprovement(GPStencilPredictor(cpu), .03, samples=32, seed=203)
        np.testing.assert_allclose(gpu_ei(queries), cpu_ei(queries), rtol=1e-9, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
