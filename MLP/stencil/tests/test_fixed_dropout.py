"""Fixed common-random-number dropout for candidate acquisition searches."""

import copy
import hashlib
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from MLP.stencil.evaluation import objective_costs
from MLP.stencil.model import build_stencil_predictor, decode_outputs
from MLP.stencil.uncertainty import FrozenDropoutSampler


def make_predictor(*, dropout_p=.1, hidden_sizes=None, reject_below=-4000.):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(87)
        settings = {'dropout_p': dropout_p}
        if hidden_sizes is not None:
            settings['hidden_sizes'] = hidden_sizes
        model = build_stencil_predictor(settings)
    model.input_mean.copy_(torch.tensor([-2700., 2800.], dtype=torch.float64))
    model.input_scale.fill_(500.)
    with torch.no_grad():
        model.nominal_head.bias.fill_(5.6)
    def deterministic(params, template):
        model.eval()
        with torch.inference_mode():
            log_power, response = decode_outputs(model(torch.as_tensor(params, dtype=torch.float64)))
            nominal = log_power.expm1()
            powers = torch.cat((nominal, nominal + response), dim=1).numpy()
        return [SimpleNamespace(powers=row, valid_flags=(params[index, 0] >= reject_below,) * 5)
                for index, row in enumerate(powers)]
    return SimpleNamespace(model=model, perturbation_fraction=.0033,
                           predict_stencil_batch=deterministic)


class FixedDropoutTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.threads)
        self.params = np.array([[-2650., 2780.], [-2800., 2900.],
                                [-2700., 2700.], [-2510., 2810.], [-3000., 3000.]])

    def test_draws_are_shared_repeatable_and_independent_of_order_and_chunking(self):
        predictor = make_predictor()
        sampler = FrozenDropoutSampler(predictor, n_samples=64, seed=123)
        result = sampler.sample(self.params, None)
        repeated = sampler.sample(self.params, None)
        np.testing.assert_array_equal(result.power_samples, repeated.power_samples)
        permutation = np.array([4, 0, 3, 1, 2])
        reordered = sampler.sample(self.params[permutation], None)
        chunks = [sampler.sample(chunk, None) for chunk in np.array_split(self.params, [1, 3])]
        for name in ('power_samples', 'delta_samples', 'cost_samples'):
            np.testing.assert_allclose(getattr(reordered, name), getattr(result, name)[:, permutation], rtol=2e-13, atol=2e-12)
            np.testing.assert_allclose(np.concatenate([getattr(chunk, name) for chunk in chunks], axis=1),
                                       getattr(result, name), rtol=2e-13, atol=2e-12)
        duplicates = sampler.sample(self.params[[1, 1]], None)
        np.testing.assert_array_equal(duplicates.power_samples[:, 0], duplicates.power_samples[:, 1])
        self.assertTrue((result.power_samples.std(axis=0) > 0).all())
        self.assertTrue(np.isfinite(result.cost_samples).all())
        self.assertEqual(result.n_samples, 64)
        self.assertEqual(result.seed, 123)
        self.assertEqual(result.dropout_p, .1)

    def test_mask_bank_hash_seed_and_inverted_scaling(self):
        predictor = make_predictor()
        sampler = FrozenDropoutSampler(predictor, n_samples=64, seed=123)
        same = FrozenDropoutSampler(predictor, n_samples=64, seed=123)
        different = FrozenDropoutSampler(predictor, n_samples=64, seed=124)
        self.assertEqual(sampler.mask_sha256, same.mask_sha256)
        self.assertNotEqual(sampler.mask_sha256, different.mask_sha256)
        digest = hashlib.sha256()
        for mask in sampler.masks:
            self.assertEqual(mask.shape, (64, 64))
            self.assertEqual(set(mask.unique().tolist()), {0., 1 / .9})
            digest.update(mask.numpy().astype('<f8', copy=False).tobytes(order='C'))
        self.assertEqual(sampler.mask_sha256, digest.hexdigest())
        expected = sampler.sample(self.params, None).power_samples.copy()
        sampler.masks[0].zero_()
        np.testing.assert_array_equal(sampler.sample(self.params, None).power_samples, expected)
        self.assertFalse(np.array_equal(different.sample(self.params, None).power_samples, expected))

    def test_draws_match_manual_trained_network_and_cost_is_computed_per_draw(self):
        predictor = make_predictor()
        sampler = FrozenDropoutSampler(predictor, n_samples=8, seed=420)
        model = predictor.model
        result = sampler.sample(self.params, None)
        expected = []
        with torch.inference_mode():
            for first_mask, second_mask in zip(*sampler.masks):
                hidden = (torch.tensor(self.params, dtype=torch.float64) - model.input_mean) / model.input_scale
                hidden = model.backbone[1](model.backbone[0](hidden)) * first_mask
                hidden = model.backbone[3](model.backbone[2](hidden)) * second_mask
                raw = torch.cat((torch.nn.functional.softplus(model.nominal_head(hidden)), model.response_head(hidden)), dim=1)
                nominal, response = decode_outputs(raw)
                nominal = nominal.expm1()
                expected.append(torch.cat((nominal, nominal + response), dim=1).numpy())
        np.testing.assert_allclose(result.power_samples, expected, rtol=2e-13, atol=2e-12)
        expected_cost = objective_costs(np.asarray(expected).reshape(-1, 5),
                                       np.tile(abs(self.params) * predictor.perturbation_fraction, (8, 1))).reshape(8, -1)
        np.testing.assert_allclose(result.cost_samples, expected_cost, rtol=1e-12, atol=1e-14)
        for index, record in enumerate(result.summary()['designs']):
            self.assertAlmostEqual(record['cost']['std'], result.cost_samples[:, index].std(ddof=1))

    def test_constructor_and_sampling_preserve_rng_modes_weights_gradients_and_normal_predictions(self):
        predictor = make_predictor()
        model = predictor.model
        expected = np.asarray([row.powers for row in predictor.predict_stencil_batch(self.params, None)])
        model.train(); model.backbone.eval(); model.hidden_dropout[0].eval()
        for parameter in model.parameters():
            parameter.grad = torch.full_like(parameter, .125)
        flags = [module.training for module in model.modules()]
        weights = copy.deepcopy(model.state_dict())
        gradients = [parameter.grad.clone() for parameter in model.parameters()]
        cpu, numpy_state, python_state = torch.get_rng_state().clone(), np.random.get_state(), random.getstate()
        sampler = FrozenDropoutSampler(predictor, seed=41)
        result = sampler.sample(self.params, None)
        self.assertEqual(flags, [module.training for module in model.modules()])
        torch.testing.assert_close(cpu, torch.get_rng_state(), rtol=0, atol=0)
        np.testing.assert_array_equal(numpy_state[1], np.random.get_state()[1])
        self.assertEqual(numpy_state[2:], np.random.get_state()[2:])
        self.assertEqual(python_state, random.getstate())
        for key, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, weights[key], rtol=0, atol=0)
        for parameter, gradient in zip(model.parameters(), gradients):
            torch.testing.assert_close(parameter.grad, gradient, rtol=0, atol=0)
        np.testing.assert_array_equal(result.deterministic_powers, expected)
        actual = np.asarray([row.powers for row in predictor.predict_stencil_batch(self.params, None)])
        np.testing.assert_array_equal(actual, expected)

    def test_exception_restores_training_flags_and_torch_rng(self):
        predictor = make_predictor()
        model = predictor.model
        model.train(); model.backbone[0].eval()
        flags = [module.training for module in model.modules()]
        cpu = torch.get_rng_state().clone()
        sampler = FrozenDropoutSampler(predictor)
        def fail(params, template):
            torch.rand(3)
            model.eval()
            raise RuntimeError('injected native guard failure')
        with patch.object(predictor, 'predict_stencil_batch', side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, 'injected'):
                sampler.sample(self.params, None)
        self.assertEqual(flags, [module.training for module in model.modules()])
        torch.testing.assert_close(cpu, torch.get_rng_state(), rtol=0, atol=0)

    def test_native_rejection_and_invalid_power_draws_remain_explicit(self):
        predictor = make_predictor(reject_below=-2750.)
        result = FrozenDropoutSampler(predictor, n_samples=8).sample(self.params, None)
        rejected = self.params[:, 0] < -2750.
        self.assertTrue(np.isinf(result.cost_samples[:, rejected]).all())
        self.assertTrue(np.isnan(result.power_samples[:, rejected]).all())
        self.assertTrue(np.isfinite(result.cost_samples[:, ~rejected]).all())
        with torch.no_grad():
            predictor.model.response_head.bias[0] = 1000.
        bad = FrozenDropoutSampler(predictor, n_samples=8).sample(self.params[:1], None)
        self.assertTrue((bad.power_samples < 0).any())
        self.assertTrue(np.isinf(bad.cost_samples).all())
        self.assertTrue(all(value is None for value in bad.summary()['designs'][0]['cost'].values()))
        self.assertEqual(bad.summary()['designs'][0]['invalid_cost_fraction'], 1.)

    def test_argument_and_architecture_validation_and_empty_request(self):
        predictor = make_predictor()
        for count in (0, 1, True, 2.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                FrozenDropoutSampler(predictor, n_samples=count)
        for seed in (-1, True, 2**63, 1.5):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                FrozenDropoutSampler(predictor, seed=seed)
        for incompatible in (make_predictor(dropout_p=0), make_predictor(hidden_sizes=[32, 32])):
            with self.assertRaisesRegex(ValueError, '64/64'):
                FrozenDropoutSampler(incompatible)
        float_model = make_predictor()
        float_model.model.float()
        with self.assertRaisesRegex(ValueError, 'CPU float64'):
            FrozenDropoutSampler(float_model)
        altered = make_predictor()
        altered.model.backbone[1] = torch.nn.Tanh()
        with self.assertRaisesRegex(ValueError, 'Linear/SiLU'):
            FrozenDropoutSampler(altered)
        sampler = FrozenDropoutSampler(predictor)
        for params in ([1., 2.], [[1., float('nan')]], [[1., 2., 3.]]):
            with self.subTest(params=params), self.assertRaises(ValueError):
                sampler.sample(params, None)
        result = sampler.sample(np.empty((0, 2)), None)
        self.assertEqual(result.power_samples.shape, (64, 0, 5))
        self.assertEqual(result.cost_samples.shape, (64, 0))


if __name__ == '__main__':
    unittest.main()
