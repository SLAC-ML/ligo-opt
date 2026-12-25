"""Backward compatibility, stochastic inference, physics and RNG isolation."""

import copy
import json
from pathlib import Path
import random
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from MLP.stencil.checkpoint import load_checkpoint, save_checkpoint
from MLP.stencil.model import build_stencil_predictor
from MLP.stencil.predictor import StencilPowerPredictor
from MLP.stencil.uncertainty import sample_stencil_uncertainty, save_uncertainty


def make_model(dropout_p=.1, device='cpu'):
    model = build_stencil_predictor({'dropout_p': dropout_p}).to(device)
    model.input_mean.copy_(torch.tensor([-2700., 2800.], dtype=torch.float64, device=device))
    model.input_scale.fill_(500.)
    with torch.no_grad():
        model.nominal_head.bias.fill_(5.6)
    return model


def fake_predictor(model, *, invalid=False):
    def deterministic(params, template):
        model.eval()
        return [SimpleNamespace(powers=(280., 280., 280., 280., 280.),
                                valid_flags=(False,) * 5 if invalid else (True,) * 5) for _ in params]
    return SimpleNamespace(model=model, perturbation_fraction=.0033,
                           predict_stencil_batch=deterministic)


class DropoutTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.threads)
        self.params = np.array([[-2650., 2780.], [-2800., 2900.]])

    def test_old_weight_names_and_deterministic_outputs_are_exact(self):
        old, new = make_model(0), make_model(.1)
        self.assertEqual(list(old.state_dict()), list(new.state_dict()))
        self.assertNotIn('dropout_p', old.config)
        self.assertEqual(new.config['dropout_p'], .1)
        self.assertEqual(sum(p.numel() for p in new.parameters()), 4677)
        new.load_state_dict(old.state_dict(), strict=True)
        x = torch.tensor(self.params, dtype=torch.float64)
        old.eval(); new.eval()
        torch.testing.assert_close(old(x), new(x), rtol=0, atol=0)
        new.train()
        self.assertFalse(torch.equal(new(x), new(x)))
        with tempfile.TemporaryDirectory() as directory:
            for model in (old, new):
                path = Path(directory) / f'p_{model.dropout_p}.pt'
                save_checkpoint(path, model, 'p_ITM_p2_i')
                restored, payload = load_checkpoint(path, device='cpu')
                self.assertEqual(restored.dropout_p, model.dropout_p)
                model.eval()
                torch.testing.assert_close(restored(x), model(x), rtol=0, atol=0)

    def test_validates_dropout_and_sampling_arguments(self):
        for value in (-.1, 1., float('nan'), True, '0.1'):
            with self.subTest(p=value), self.assertRaises(ValueError):
                build_stencil_predictor({'dropout_p': value})
        predictor = fake_predictor(make_model())
        for count in (0, 1, True, 2.5):
            with self.subTest(samples=count), self.assertRaises(ValueError):
                sample_stencil_uncertainty(predictor, self.params, None, n_samples=count)
        for seed in (-1, True, 2**63):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                sample_stencil_uncertainty(predictor, self.params, None, seed=seed)
        with self.assertRaisesRegex(ValueError, 'trained with positive'):
            sample_stencil_uncertainty(fake_predictor(make_model(0)), self.params, None)

    def test_seeded_samples_restore_modes_weights_and_all_cpu_randomness(self):
        model = make_model()
        model.train(); model.backbone.eval(); model.hidden_dropout[0].eval()
        flags = [m.training for m in model.modules()]
        weights = copy.deepcopy(model.state_dict())
        cpu, numpy_state, python_state = torch.random.get_rng_state().clone(), np.random.get_state(), random.getstate()
        predictor = fake_predictor(model)
        first = sample_stencil_uncertainty(predictor, self.params, None, n_samples=64, seed=123)
        second = sample_stencil_uncertainty(predictor, self.params, None, n_samples=64, seed=123)
        other = sample_stencil_uncertainty(predictor, self.params, None, n_samples=64, seed=124)
        np.testing.assert_array_equal(first.power_samples, second.power_samples)
        self.assertFalse(np.array_equal(first.power_samples, other.power_samples))
        self.assertTrue((first.power_samples.std(axis=0) > 0).all())
        self.assertEqual(first.power_samples.dtype, np.float64)
        self.assertEqual(flags, [m.training for m in model.modules()])
        torch.testing.assert_close(cpu, torch.random.get_rng_state(), rtol=0, atol=0)
        np.testing.assert_array_equal(numpy_state[1], np.random.get_state()[1])
        self.assertEqual(numpy_state[2:], np.random.get_state()[2:])
        self.assertEqual(python_state, random.getstate())
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, weights[name], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        np.testing.assert_allclose(np.asarray(first.summary()['designs'][0]['power_w']['std']),
                                   first.power_samples[:, 0].std(axis=0, ddof=1), rtol=1e-14, atol=0)

    def test_sampling_failure_restores_modes_and_rng(self):
        model = make_model()
        model.train(); model.hidden_dropout[0].eval()
        flags, state = [m.training for m in model.modules()], torch.get_rng_state().clone()
        real_forward = model.forward
        count = 0
        def fail_during_draw(inputs):
            nonlocal count
            count += 1
            value = real_forward(inputs)
            if count == 2:
                raise RuntimeError('injected sampling failure')
            return value
        with patch.object(model, 'forward', side_effect=fail_during_draw):
            with self.assertRaisesRegex(RuntimeError, 'injected'):
                sample_stencil_uncertainty(fake_predictor(model), self.params, None)
        self.assertEqual(flags, [m.training for m in model.modules()])
        torch.testing.assert_close(state, torch.get_rng_state(), rtol=0, atol=0)

    def test_next_training_update_is_identical_after_mc_diagnostics(self):
        model = make_model()
        control = copy.deepcopy(model)
        inputs = torch.tensor(self.params, dtype=torch.float64)
        initial_rng = torch.get_rng_state().clone()
        def step(network):
            network.train()
            optimizer = torch.optim.SGD(network.parameters(), lr=1e-4)
            optimizer.zero_grad()
            output = network(inputs)
            output.square().mean().backward()
            optimizer.step()
            return output.detach()
        expected = step(control)
        expected_rng = torch.get_rng_state().clone()
        torch.set_rng_state(initial_rng)
        sample_stencil_uncertainty(fake_predictor(model), self.params, None)
        actual = step(model)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, control.state_dict()[key], rtol=0, atol=0)

    def test_samplewise_decode_and_nonlinear_cost(self):
        model = make_model()
        outputs = [torch.tensor([[np.log1p(100.), 1., 0., 2., 0.]], dtype=torch.float64),
                   torch.tensor([[np.log1p(200.), 3., 0., 4., 0.]], dtype=torch.float64)]
        with patch.object(model, 'forward', side_effect=outputs):
            result = sample_stencil_uncertainty(fake_predictor(model), [[-1000., 2000.]], None, n_samples=2)
        np.testing.assert_allclose(result.power_samples[:, 0], [[100., 101., 99., 102., 98.], [200., 203., 197., 204., 196.]], atol=1e-12)
        expected = [.5/100 + .5*(2/3.3 + 4/6.6), .5/200 + .5*(6/3.3 + 8/6.6)]
        np.testing.assert_allclose(result.cost_samples[:, 0], expected, rtol=1e-12)
        stats = result.summary()['designs'][0]['cost']
        self.assertAlmostEqual(stats['mean'], np.mean(expected))
        self.assertAlmostEqual(stats['std'], np.std(expected, ddof=1))
        cost_of_mean_powers = .5/150 + .5*(4/3.3 + 6/6.6)
        self.assertNotAlmostEqual(stats['mean'], cost_of_mean_powers, places=6)

    def test_invalid_draws_remain_explicit_in_npz_and_strict_json(self):
        for invalid_draws in (1, 2):
            with self.subTest(invalid_draws=invalid_draws), tempfile.TemporaryDirectory() as directory:
                model = make_model()
                good = torch.tensor([[np.log1p(10.), 0., 0., 0., 0.]], dtype=torch.float64)
                bad = torch.tensor([[np.log1p(10.), 20., 0., 0., 0.]], dtype=torch.float64)
                with patch.object(model, 'forward', side_effect=[bad] * invalid_draws + [good] * (2-invalid_draws)):
                    result = sample_stencil_uncertainty(fake_predictor(model), [[-2700., 2800.]], None, n_samples=2)
                reference = save_uncertainty(Path(directory) / 'samples', result)
                summary = json.loads(Path(reference['summary_path']).read_text())
                record = summary['designs'][0]
                self.assertEqual(record['invalid_cost_samples'], invalid_draws)
                self.assertEqual(record['invalid_cost_fraction'], invalid_draws / 2)
                self.assertTrue(all(value is None for value in record['cost'].values()))
                with np.load(reference['samples_path'], allow_pickle=False) as raw:
                    self.assertEqual(int(np.isinf(raw['cost_samples']).sum()), invalid_draws)
                with self.assertRaises(FileExistsError):
                    save_uncertainty(Path(directory) / 'samples', result)

    def test_native_rejection_skips_network_sampling(self):
        model = make_model()
        with patch.object(model, 'forward', side_effect=AssertionError('Must not sample invalid geometry')):
            result = sample_stencil_uncertainty(fake_predictor(model, invalid=True), self.params, None)
        self.assertTrue(np.isinf(result.cost_samples).all())
        self.assertTrue(all(r['invalid_cost_fraction'] == 1 for r in result.summary()['designs']))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_sampling_restores_cpu_and_device_generators(self):
        model = make_model(device='cuda')
        cpu, gpu = torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone()
        sample_stencil_uncertainty(fake_predictor(model), self.params, None, n_samples=8)
        torch.testing.assert_close(cpu, torch.get_rng_state(), rtol=0, atol=0)
        torch.testing.assert_close(gpu, torch.cuda.get_rng_state(), rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
