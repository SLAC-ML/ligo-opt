"""Acquisition selection keeps the physical objective and original powers distinct."""

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from MLP.stencil.acquisition import StencilAcquisition
from MLP.stencil.checkpoint import save_checkpoint
from MLP.stencil.evaluation import objective_costs
from MLP.stencil.predictor import StencilPowerPredictor
from MLP.stencil.tests.test_dropout import make_model
from MLP.stencil.uncertainty import StencilUncertainty
from utils.power_results import reconstruct_cost


POINT_A = (-2700., 2800.)
POINT_B = (-2600., 2900.)
LOWER, UPPER = [-3100., 2400.], [-2300., 3200.]


def entry(nominal=100., draws=(.005, .005, .005, .005), *, flags=(True,) * 5, powers=None):
    return {'deterministic': np.full(5, nominal) if powers is None else np.array(powers, dtype=float),
            'draws': np.array(draws, dtype=float), 'flags': flags}


class ControlledSampler:
    """Hand-controlled draws with physical powers realizing each finite cost."""
    seed = 731
    mask_sha256 = hashlib.sha256(b'test-explicit-mask-bank').hexdigest()
    n_samples = 4

    def __init__(self, entries):
        self.entries = entries
        self.calls = []

    def sample(self, params, base_kat):
        params = np.array(params, dtype=float, copy=True)
        self.calls.append(params.copy())
        selected = [self.entries[tuple(row)] for row in params]
        costs = np.stack([row['draws'] for row in selected], axis=1)
        nominals = np.full(costs.shape, np.nan)
        np.divide(.5, costs, out=nominals, where=np.isfinite(costs) & (costs > 0))
        powers = np.repeat(nominals[:, :, None], 5, axis=2)
        return StencilUncertainty(params, np.stack([row['deterministic'] for row in selected]),
            np.array([row['flags'] for row in selected], dtype=bool), powers,
            np.zeros((*costs.shape, 4)), costs.copy(), self.seed, .1)


def controlled(*, kappa=.25, entries=None, **kwargs):
    entries = entries or {POINT_A: entry(), POINT_B: entry(80., (.001, .03, .001, .03))}
    sampler = ControlledSampler(entries)
    predictor = SimpleNamespace(detector='p_ITM_p2_i', model_path='producing_round0.pt', perturbation_fraction=.0033)
    acquisition = StencilAcquisition(predictor, None, kappa=kappa, lower=LOWER, upper=UPPER,
                                     seed=731, sampler=sampler, **kwargs)
    return acquisition, sampler


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.threads)

    def test_score_uses_dropout_off_cost_minus_sample_standard_deviation(self):
        acquisition, sampler = controlled(kappa=.25)
        points = np.array([POINT_A, POINT_B])
        scores = acquisition(points)
        expected_physical = np.array([.5 / 100., .5 / 80.])
        expected_std = np.array([0., np.std([.001, .03, .001, .03], ddof=1)])
        np.testing.assert_allclose(scores, expected_physical - .25 * expected_std, rtol=1e-14, atol=0)
        self.assertEqual(acquisition.mode, 'vectorization')
        self.assertEqual(acquisition.evaluation_count, 2)
        self.assertEqual(int(np.argmin(expected_physical)), 0)
        self.assertEqual(int(np.argmin(scores)), 1)
        winner = acquisition.verified_record(points[1], scores[1])
        np.testing.assert_array_equal(winner['params'], POINT_B)
        self.assertAlmostEqual(winner['nn_predicted_cost'], .00625)
        self.assertAlmostEqual(winner['mc_cost_mean'], np.mean([.001, .03, .001, .03]))
        self.assertNotEqual(winner['nn_predicted_cost'], winner['mc_cost_mean'])
        self.assertEqual(winner['power_record']['powers']['nominal'], 80.)
        self.assertEqual(reconstruct_cost(winner['power_record']), winner['nn_predicted_cost'])
        self.assertEqual(winner['mask_seed'], sampler.seed)
        self.assertEqual(winner['mask_sha256'], sampler.mask_sha256)
        self.assertEqual(len(sampler.calls), 1)
        np.testing.assert_array_equal(winner['samples'].nominal_rocs, [POINT_B])

    def test_zero_kappa_equals_original_physical_cost_for_valid_candidates(self):
        acquisition, _ = controlled(kappa=0)
        points = np.array([POINT_A, POINT_B])
        with (patch('utils.calc.calc_cost', side_effect=AssertionError('CSV cost logging forbidden')),
              patch('finesse.Model.run', side_effect=AssertionError('Optical simulation forbidden'))):
            scores = acquisition(points)
        expected = objective_costs(np.array([np.full(5, 100.), np.full(5, 80.)]), abs(points) * .0033)
        np.testing.assert_array_equal(scores, expected)
        np.testing.assert_array_equal(acquisition.best['params'], POINT_A)

    def test_original_winner_capture_survives_mutation_of_input_and_later_worse_calls(self):
        acquisition, _ = controlled()
        points = np.array([POINT_A, POINT_B])
        scores = acquisition(points)
        record = acquisition.verified_record(POINT_B, scores[1])
        original_samples = record['samples'].power_samples.copy()
        points[:] = 0
        acquisition([POINT_A])
        self.assertIs(acquisition.best, record)
        np.testing.assert_array_equal(record['params'], POINT_B)
        np.testing.assert_array_equal(record['samples'].power_samples, original_samples)

    def test_invalid_cost_draw_native_guard_and_deterministic_powers_are_rejected_even_without_bonus(self):
        variants = [entry(draws=(.005, np.inf, .005, .005)),
                    entry(draws=(.005, np.nan, .005, .005)),
                    entry(flags=(True, False, True, True, True)),
                    entry(powers=[100., -1., 100., 100., 100.]),
                    entry(powers=[0., 0., 0., 0., 0.])]
        for kappa in (0., .25):
            for invalid in variants:
                with self.subTest(kappa=kappa, invalid=invalid):
                    acquisition, _ = controlled(kappa=kappa, entries={POINT_A: invalid, POINT_B: entry()})
                    scores = acquisition([POINT_A, POINT_B])
                    self.assertTrue(np.isinf(scores[0]))
                    self.assertTrue(np.isfinite(scores[1]))
                    np.testing.assert_array_equal(acquisition.best['params'], POINT_B)

    def test_bounds_duplicates_nonfinite_candidates_skip_sampling_and_empty_request(self):
        acquisition, sampler = controlled(is_duplicate=lambda params: tuple(params) == POINT_A)
        scores = acquisition([POINT_A, POINT_B, [-3200., 2800.], [-2600., 3300.], [np.nan, 2800.]])
        self.assertTrue(np.isinf(scores[[0, 2, 3, 4]]).all())
        self.assertTrue(np.isfinite(scores[1]))
        np.testing.assert_array_equal(sampler.calls[0], [POINT_B])
        self.assertEqual(acquisition.evaluation_count, 1)
        self.assertEqual(acquisition(np.empty((0, 2))).shape, (0,))
        self.assertTrue(np.isinf(acquisition([POINT_A])).all())
        self.assertEqual(len(sampler.calls), 1)

    def test_invalid_configuration_and_candidate_shapes(self):
        for kappa in (-1., float('nan'), float('inf'), True, '.25'):
            with self.subTest(kappa=kappa), self.assertRaisesRegex(ValueError, 'kappa'):
                controlled(kappa=kappa)
        predictor = SimpleNamespace()
        for lower, upper in (([0.], [1., 2.]), ([0., 0.], [0., 1.]),
                             ([0., 0.], [-1., 1.]), ([0., np.nan], [1., 2.]),
                             ([0., 0.], [np.inf, 2.])):
            with self.subTest(lower=lower, upper=upper), self.assertRaisesRegex(ValueError, 'bounds'):
                StencilAcquisition(predictor, None, kappa=.25, lower=lower, upper=upper,
                                   seed=1, sampler=ControlledSampler({}))
        acquisition, _ = controlled()
        for params in ([1., 2.], [[1., 2., 3.]], [1.]):
            with self.subTest(params=params), self.assertRaisesRegex(ValueError, 'candidate ROCs'):
                acquisition(params)

    def test_verified_record_checks_association_and_saved_power_consistency(self):
        acquisition, _ = controlled()
        with self.assertRaisesRegex(RuntimeError, 'PSO winner'):
            acquisition.verified_record(POINT_A, 0)
        scores = acquisition([POINT_A, POINT_B])
        for params, score in ((POINT_A, scores[1]), (POINT_B, scores[1] + 1.)):
            with self.subTest(params=params), self.assertRaisesRegex(RuntimeError, 'PSO winner'):
                acquisition.verified_record(params, score)
        acquisition.best['power_record']['powers']['nominal'] = 81.
        with self.assertRaisesRegex(RuntimeError, 'physical powers'):
            acquisition.verified_record(POINT_B, scores[1])

    def test_save_selected_uses_captured_draws_no_reevaluation_and_refuses_overwrite(self):
        acquisition, sampler = controlled()
        scores = acquisition([POINT_A, POINT_B])
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / 'round1'
            with (patch.object(sampler, 'sample', side_effect=AssertionError('Winner must not be reevaluated')),
                  patch('finesse.Model.run', side_effect=AssertionError('Pre-Finesse recording only')),
                  patch('utils.calc.calc_cost', side_effect=AssertionError('CSV cost logging forbidden'))):
                reference = acquisition.save_selected(prefix, POINT_B, scores[1], metadata={'selection_round': 1})
            saved = json.loads(Path(reference['summary_path']).read_text())
            self.assertEqual(saved['n_samples'], 4)
            metadata = saved['metadata']
            self.assertEqual(metadata['evaluation_role'], 'original_online_before_finesse_and_feedback_update')
            self.assertEqual(metadata['mask_policy'], 'fixed_shared_hidden_masks_for_entire_pso_search')
            self.assertEqual(metadata['selection_round'], 1)
            self.assertEqual(metadata['nn_predicted_cost'], .00625)
            self.assertEqual(metadata['acquisition_score'], scores[1])
            self.assertEqual(metadata['mask_sha256'], sampler.mask_sha256)
            self.assertEqual(saved['raw_samples_sha256'], hashlib.sha256(Path(reference['samples_path']).read_bytes()).hexdigest())
            with np.load(reference['samples_path'], allow_pickle=False) as raw:
                np.testing.assert_array_equal(raw['nominal_rocs'], [POINT_B])
                np.testing.assert_array_equal(raw['deterministic_powers'], [[80.] * 5])
                np.testing.assert_array_equal(raw['cost_samples'][:, 0], [.001, .03, .001, .03])
            original = {path: path.read_bytes() for path in (prefix.with_suffix('.npz'), prefix.with_suffix('.json'))}
            with self.assertRaises(FileExistsError):
                acquisition.save_selected(prefix, POINT_B, scores[1])
            for path, content in original.items():
                self.assertEqual(path.read_bytes(), content)

    def test_real_fixed_sampler_native_guard_score_batch_and_repeat_smoke(self):
        from utils.finesse_base import gnn_base_kat
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'base.pt'
            save_checkpoint(path, make_model(), 'p_ITM_p2_i', training_metadata={
                'current_round': 0, 'stability_policy': 'all_five', 'cavity_length_m': 3994.47})
            predictor = StencilPowerPredictor(path, device='cpu')
            points = np.array([POINT_A, POINT_B, [-2750., 2850.]])
            with (patch('finesse.Model.run', side_effect=AssertionError('Optical solve forbidden')),
                  patch('utils.calc.calc_cost', side_effect=AssertionError('CSV cost logging forbidden'))):
                acquisition = StencilAcquisition(predictor, gnn_base_kat, kappa=.25,
                    lower=LOWER, upper=UPPER, seed=913, n_samples=64)
                state = torch.get_rng_state().clone()
                first = acquisition(points)
                repeated = acquisition(points)
                reordered = acquisition(points[::-1])
                chunks = np.concatenate([acquisition(points[:1]), acquisition(points[1:])])
                torch.testing.assert_close(state, torch.get_rng_state(), rtol=0, atol=0)
                np.testing.assert_array_equal(first, repeated)
                np.testing.assert_allclose(reordered[::-1], first, rtol=2e-12, atol=1e-14)
                np.testing.assert_allclose(chunks, first, rtol=2e-12, atol=1e-14)
                self.assertTrue(np.isfinite(first).all())
                captured = acquisition.verified_record(acquisition.best['params'], acquisition.best['acquisition_score'])
                self.assertTrue(captured['samples'].native_valid_flags.all())
                self.assertGreater(captured['mc_cost_std'], 0.)
                self.assertEqual(captured['n_samples'], 64)
                deterministic = predictor.predict_stencil_batch(points, gnn_base_kat)
            expected = objective_costs(np.array([row.powers for row in deterministic]), abs(points) * .0033)
            all_samples = acquisition.sampler.sample(points, gnn_base_kat)
            np.testing.assert_allclose(first, expected - .25 * all_samples.cost_samples.std(axis=0, ddof=1), rtol=2e-12, atol=1e-14)


if __name__ == '__main__':
    unittest.main()
