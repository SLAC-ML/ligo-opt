"""Behavioral tests for the isolated direct-cost regression experiment."""

import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch
from torch import nn

from archive.MLP.direct_cost.dataset import costs_from_powers, prepare_data, standardize_log_cost
from archive.MLP.direct_cost.evaluation import (
    interpolation_predictions, matching_grid_mask, ranking_metrics, regression_metrics,
)
from archive.MLP.direct_cost.model import DirectCostMLP
from archive.MLP.direct_cost.training import design_batches, fit_model, load_model, predict_costs
from analysis.direct_cost_mlp import DEFAULT_CONFIG, _completed_fit, load_config
from utils import calc


def synthetic_data():
    """Eighty training designs and an intentionally shifted holdout distribution."""
    train_t = np.linspace(-1., 1., 80)
    validation_t = np.linspace(-.93, .93, 15)
    train_inputs = np.column_stack((-2500. + 500. * train_t, 3000. + 400. * train_t**2))
    validation_inputs = np.column_stack((-2500. + 500. * validation_t,
                                         3000. + 400. * validation_t**2))
    train_cost = np.exp(-5. + .3 * train_t + .2 * train_t**2)
    validation_cost = np.exp(-4.8 + .3 * validation_t + .2 * validation_t**2)
    train_y, validation_y, mean, scale = standardize_log_cost(train_cost, validation_cost)
    return {
        'train_inputs': train_inputs, 'validation_inputs': validation_inputs,
        'train_cost': train_cost, 'validation_cost': validation_cost,
        'train_y': train_y, 'validation_y': validation_y,
        'input_mean': np.array([-2500., 3100.]), 'input_scale': np.array([500., 400.]),
        'target_mean': mean, 'target_scale': scale,
        'manifest': {}, 'train_records': [], 'validation_records': [],
    }


class DirectCostDataTests(unittest.TestCase):
    def test_saved_power_target_matches_full_objective_without_recording(self):
        powers = np.array([[100., 104., 98., 108., 96.],
                           [200., 200., 200., 200., 200.]])
        steps = np.array([[2., 2., 4., 4.], [3., 3., 5., 5.]])
        actual = costs_from_powers(powers, steps)
        np.testing.assert_allclose(actual, [3.005, .0025], rtol=0, atol=1e-15)
        names = [['p_ITM_p2_i']] * 3
        with patch.object(calc, 'RECORD_FULL_COST', False), patch.object(calc, 'COST_MODE', 'full'):
            for index in range(len(powers)):
                nominal, ip, im, ep, em = powers[index]
                reference = calc.calc_cost(
                    None, [[ip], [nominal], [im]], [[ep], [nominal], [em]],
                    names, names, [steps[index, 0], steps[index, 2]], 'p_ITM_p2_i',
                )
                self.assertAlmostEqual(actual[index], reference, places=14)

    def test_cost_helper_rejects_invalid_nominal_powers_and_steps(self):
        powers = np.array([[100., 104., 98., 108., 96.]])
        steps = np.array([[2., 2., 4., 4.]])
        for value in (0., -1., np.nan, np.inf):
            modified = powers.copy()
            modified[0, 0] = value
            with self.subTest(nominal=value), self.assertRaises(ValueError):
                costs_from_powers(modified, steps)
        for value in (-1., np.nan, np.inf):
            modified = powers.copy()
            modified[0, 2] = value
            with self.subTest(partner=value), self.assertRaises(ValueError):
                costs_from_powers(modified, steps)
        for value in (0., -1., np.nan, np.inf):
            modified = steps.copy()
            modified[0, 3] = value
            with self.subTest(step=value), self.assertRaises(ValueError):
                costs_from_powers(powers, modified)

    def test_log_normalization_uses_training_only_and_round_trips(self):
        train_cost = np.exp([-6., -4., -2.])
        validation_cost = np.exp([10., 12.])
        train_y, validation_y, mean, scale = standardize_log_cost(train_cost, validation_cost)
        self.assertAlmostEqual(mean, -4., places=14)
        self.assertAlmostEqual(scale, math.sqrt(8. / 3.), places=14)
        self.assertAlmostEqual(float(np.mean(train_y)), 0., places=14)
        np.testing.assert_allclose(np.exp(mean + scale * train_y), train_cost, rtol=1e-14)
        np.testing.assert_allclose(np.exp(mean + scale * validation_y), validation_cost, rtol=1e-14)
        _, _, same_mean, same_scale = standardize_log_cost(train_cost, np.exp([-20., -10.]))
        self.assertEqual((mean, scale), (same_mean, same_scale))

    def test_constant_training_cost_uses_unit_scale(self):
        train_y, validation_y, mean, scale = standardize_log_cost(np.full(4, .01), np.array([.1]))
        self.assertEqual(scale, 1.)
        np.testing.assert_array_equal(train_y, np.zeros(4))
        self.assertAlmostEqual(float(np.asarray(validation_y).reshape(-1)[0]), math.log(10.), places=14)

    def test_fixed_run4_cohorts_use_saved_initial_labels_without_evaluation_or_weights(self):
        with (patch.object(calc, '_record_full_cost', side_effect=AssertionError('Unexpected cost CSV write')),
              patch.object(nn.Module, 'load_state_dict', side_effect=AssertionError('Unexpected weight reuse')),
              patch.object(h5py, 'File', wraps=h5py.File) as opened):
            data = prepare_data()
        self.assertEqual(data['train_inputs'].shape, (80, 2))
        self.assertEqual(data['validation_inputs'].shape, (15, 2))
        self.assertEqual(len(data['train_cost']), 80)
        self.assertEqual(len(data['validation_cost']), 15)
        self.assertEqual(sum(row['source_kind'] == 'original_initial' for row in data['train_records']), 63)
        self.assertEqual(sum(row['source_kind'] == 'supplemental_initial' for row in data['train_records']), 17)
        self.assertTrue(all(row['source_kind'] == 'original_initial' for row in data['validation_records']))
        manifest = data['manifest']
        self.assertTrue(set(manifest['training_design_ids']).isdisjoint(manifest['validation_design_ids']))
        self.assertEqual(manifest['source_power_label_count'], 475)
        self.assertFalse(manifest['evaluation_labels_opened_during_preparation'])
        self.assertFalse(manifest['trained_weights_reused'])
        self.assertFalse(any('evaluation_25' in str(call.args[0]) for call in opened.call_args_list))
        self.assertAlmostEqual(data['target_mean'], float(np.log(data['train_cost']).mean()), places=14)
        self.assertAlmostEqual(data['target_scale'], float(np.log(data['train_cost']).std()), places=14)

    def test_run2_changes_batch_budget_and_paths_while_preserving_run1_data_contract(self):
        repo = Path(__file__).resolve().parents[4]
        first_config = load_config(repo / 'archive/MLP/direct_cost/configs/run1.json')
        second_config = load_config(repo / 'archive/MLP/direct_cost/configs/run2.json')
        expected_config = json.loads(json.dumps(first_config))
        expected_config['run_name'] = 'direct_cost_run2'
        expected_config['training']['updates_per_epoch'] = 1
        for key, value in expected_config['paths'].items():
            if key != 'grid':
                expected_config['paths'][key] = value.replace('run1', 'run2').replace('RUN1', 'RUN2')
        self.assertEqual(second_config, expected_config)
        self.assertEqual(DEFAULT_CONFIG.name, 'run2.json')
        first = prepare_data(first_config)
        second = prepare_data(second_config)
        for key in ('train_inputs', 'validation_inputs', 'train_cost', 'validation_cost',
                    'train_y', 'validation_y', 'input_mean', 'input_scale', 'target_mean', 'target_scale'):
            with self.subTest(array=key):
                np.testing.assert_array_equal(first[key], second[key])
        self.assertEqual(len(second['train_cost']), 80)
        self.assertEqual(len(second['validation_cost']), 15)
        self.assertEqual(first['manifest']['training_design_ids'], second['manifest']['training_design_ids'])
        self.assertEqual(first['manifest']['validation_design_ids'], second['manifest']['validation_design_ids'])
        original = json.loads((repo / first_config['paths']['data_dir'] / 'manifest.json').read_text())
        self.assertEqual(first['manifest'], original['source_manifest'])
        self.assertEqual(first['manifest']['optimizer_updates_per_epoch'], 13)
        self.assertEqual(second['manifest']['optimizer_updates_per_epoch'], 1)
        self.assertIn('run2', second['manifest']['experiment'])


class DirectCostModelTests(unittest.TestCase):
    def test_float64_backbone_linear_signed_head_and_positive_cost_decode(self):
        model = DirectCostMLP(np.zeros(2), np.ones(2), -4., 2.)
        linears = [layer for layer in model.modules() if isinstance(layer, nn.Linear)]
        self.assertEqual([(layer.in_features, layer.out_features) for layer in linears],
                         [(2, 64), (64, 64), (64, 1)])
        self.assertEqual(sum(isinstance(layer, nn.SiLU) for layer in model.modules()), 2)
        self.assertTrue(all(parameter.dtype == torch.float64 for parameter in model.parameters()))
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            linears[-1].bias.fill_(-1.25)
        inputs = torch.tensor([[-2000., 2500.], [-3000., 3500.]], dtype=torch.float64)
        output = model(inputs)
        self.assertEqual(tuple(output.shape), (2,))
        torch.testing.assert_close(output, torch.full((2,), -1.25, dtype=torch.float64), rtol=0, atol=0)
        np.testing.assert_allclose(predict_costs(model, inputs), np.full(2, math.exp(-6.5)), rtol=1e-14)

    def test_batches_match_thirteen_update_budget_without_dropping_designs(self):
        first = design_batches(80, 13, torch.Generator().manual_seed(9302))
        repeat = design_batches(80, 13, torch.Generator().manual_seed(9302))
        another = design_batches(80, 13, torch.Generator().manual_seed(9303))
        self.assertEqual(len(first), 13)
        self.assertEqual(sorted(torch.cat(first).tolist()), list(range(80)))
        self.assertEqual({len(batch) for batch in first}, {6, 7})
        torch.testing.assert_close(torch.cat(first), torch.cat(repeat), rtol=0, atol=0)
        self.assertFalse(torch.equal(torch.cat(first), torch.cat(another)))

    def test_full_batch_preserves_design_order_without_consuming_shuffle_randomness(self):
        generator = torch.Generator().manual_seed(9302)
        before = generator.get_state().clone()
        batches = design_batches(80, 1, generator)
        self.assertEqual(len(batches), 1)
        torch.testing.assert_close(batches[0], torch.arange(80), rtol=0, atol=0)
        torch.testing.assert_close(generator.get_state(), before, rtol=0, atol=0)


class DirectCostTrainingTests(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = synthetic_data()
        self.settings = {'epochs': 2, 'updates_per_epoch': 13,
                         'learning_rate': 1e-3, 'weight_decay': 1e-4,
                         'hidden_sizes': [8, 8], 'print_interval': 100}

    def test_validation_selected_checkpoint_round_trip_and_update_count(self):
        result = fit_model(self.data, self.settings, seed=9302, output_dir=self.root / 'main',
                           device='cpu', selection='validation', run_kind='main')
        loaded = load_model(result['checkpoint_path'], device='cpu')
        expected = predict_costs(result['model'], self.data['validation_inputs'])
        np.testing.assert_array_equal(predict_costs(loaded, self.data['validation_inputs']), expected)
        with torch.no_grad():
            predictions = loaded(torch.as_tensor(self.data['validation_inputs'], dtype=torch.float64))
            target = torch.as_tensor(self.data['validation_y'], dtype=torch.float64)
            score = torch.mean((predictions - target) ** 2).item()
        self.assertAlmostEqual(result['best_score'], score, places=14)
        self.assertEqual(len(result['history']), 2)
        self.assertAlmostEqual(result['best_score'],
                               min(row['validation_loss'] for row in result['history']), places=14)
        self.assertEqual(result['completed_optimizer_steps'], 26)
        payload = torch.load(result['checkpoint_path'], map_location='cpu', weights_only=False)
        self.assertEqual(payload['metadata']['optimizer_steps'], 13 * result['best_epoch'])
        self.assertEqual(payload['metadata']['selection'], 'validation')
        self.assertTrue(payload['metadata']['fresh_weights'])
        self.assertFalse(payload['metadata']['grid_used_for_selection'])

        resumed = _completed_fit(self.data, self.settings, 9302, self.root / 'main',
                                 'cpu', 'validation', 'main')
        np.testing.assert_array_equal(predict_costs(resumed['model'], self.data['validation_inputs']),
                                      expected)
        checkpoint = Path(result['checkpoint_path'])
        payload['metadata']['seed'] = 9303
        torch.save(payload, checkpoint)
        with self.assertRaisesRegex(ValueError, 'checkpoint changed'):
            _completed_fit(self.data, self.settings, 9302, self.root / 'main',
                           'cpu', 'validation', 'main')
        # A matching byte hash cannot turn another seed's checkpoint into this fit.
        metadata_path = self.root / 'main' / 'run.json'
        metadata = json.loads(metadata_path.read_text())
        metadata['checkpoint_sha256'] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        metadata_path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, 'checkpoint metadata'):
            _completed_fit(self.data, self.settings, 9302, self.root / 'main',
                           'cpu', 'validation', 'main')

    def test_capacity_probe_selected_score_is_training_error(self):
        settings = {**self.settings, 'weight_decay': 0.}
        result = fit_model(self.data, settings, seed=9302, output_dir=self.root / 'capacity',
                           device='cpu', selection='training', run_kind='capacity_probe')
        loaded = load_model(result['checkpoint_path'], device='cpu')
        with torch.no_grad():
            prediction = loaded(torch.as_tensor(self.data['train_inputs'], dtype=torch.float64))
            target = torch.as_tensor(self.data['train_y'], dtype=torch.float64)
            score = (prediction - target).square().mean().item()
        self.assertAlmostEqual(result['best_score'], score, places=14)
        self.assertAlmostEqual(result['best_score'],
                               min(row['training_loss'] for row in result['history']), places=14)
        self.assertEqual(result['settings']['weight_decay'], 0.)

    def test_training_selection_is_rejected_for_main_or_regularized_probe(self):
        for kind, settings in [('main', {**self.settings, 'weight_decay': 0.}),
                               ('capacity_probe', self.settings)]:
            with self.subTest(run_kind=kind), self.assertRaises(ValueError):
                fit_model(self.data, settings, seed=9302, output_dir=self.root / kind,
                          selection='training', run_kind=kind)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_full_batch_two_epochs_have_two_updates_and_validation_selected_reload(self):
        settings = {**self.settings, 'updates_per_epoch': 1}
        result = fit_model(self.data, settings, seed=9302, output_dir=self.root / 'full_batch',
                           device='cpu', selection='validation', run_kind='main')
        self.assertEqual(result['completed_optimizer_steps'], 2)
        self.assertEqual([row['optimizer_steps'] for row in result['history']], [1, 2])
        self.assertEqual(result['batching'], 'full_batch')
        self.assertEqual(result['designs_per_update'], 80)
        self.assertEqual(result['batch_design_counts'], [80])
        self.assertFalse(result['shuffle_training_designs'])
        self.assertEqual(result['best_score'], min(row['validation_loss'] for row in result['history']))
        payload = torch.load(result['checkpoint_path'], map_location='cpu', weights_only=False)
        self.assertEqual(payload['metadata']['batching'], 'full_batch')
        self.assertEqual(payload['metadata']['designs_per_update'], 80)
        self.assertEqual(payload['metadata']['batch_design_counts'], [80])
        self.assertFalse(payload['metadata']['shuffle_training_designs'])
        resumed = _completed_fit(self.data, settings, 9302, self.root / 'full_batch',
                                 'cpu', 'validation', 'main')
        np.testing.assert_array_equal(predict_costs(resumed['model'], self.data['validation_inputs']),
                                      predict_costs(result['model'], self.data['validation_inputs']))
        with torch.no_grad():
            prediction = resumed['model'](torch.as_tensor(self.data['validation_inputs'], dtype=torch.float64))
            target = torch.as_tensor(self.data['validation_y'], dtype=torch.float64)
            score = (prediction - target).square().mean().item()
        self.assertAlmostEqual(result['best_score'], score, places=14)

    def test_one_full_batch_epoch_matches_one_manual_adamw_step_on_all_eighty_designs(self):
        settings = {**self.settings, 'epochs': 1, 'updates_per_epoch': 1, 'hidden_sizes': [64, 64]}
        torch.manual_seed(9302)
        normalization = {name: self.data[name]
                         for name in ('input_mean', 'input_scale', 'target_mean', 'target_scale')}
        manual = DirectCostMLP(**normalization, hidden_sizes=settings['hidden_sizes'])
        optimizer = torch.optim.AdamW(manual.parameters(), lr=settings['learning_rate'],
                                      weight_decay=settings['weight_decay'])
        inputs = torch.as_tensor(self.data['train_inputs'], dtype=torch.float64)
        targets = torch.as_tensor(self.data['train_y'], dtype=torch.float64)
        optimizer.zero_grad(set_to_none=True)
        loss = (manual(inputs) - targets).square().mean()
        loss.backward()
        optimizer.step()
        result = fit_model(self.data, settings, seed=9302, output_dir=self.root / 'manual_comparison',
                           device='cpu', selection='validation', run_kind='main')
        self.assertEqual(result['completed_optimizer_steps'], 1)
        for name, expected in manual.state_dict().items():
            with self.subTest(parameter=name):
                torch.testing.assert_close(result['model'].state_dict()[name], expected, rtol=0, atol=0)


class DirectCostEvaluationTests(unittest.TestCase):
    def test_invalid_predictions_are_penalized_and_receive_no_top_k_credit(self):
        truth = np.array([1., 2., 3.])
        regression = regression_metrics(truth, np.array([1., np.nan, -1.]))
        self.assertEqual(regression['invalid_prediction_count'], 2)
        self.assertTrue(math.isinf(regression['mean_absolute_cost_error']))
        self.assertEqual(regression['finite_subset_mean_absolute_cost_error'], 0.)
        self.assertEqual(regression['spearman_pair_count'], 1)

        ranking = ranking_metrics(truth, np.array([np.nan, 0., 3.]),
                                  np.ones(3, dtype=bool), top_k=3)
        self.assertEqual(ranking['invalid_prediction_count'], 2)
        self.assertAlmostEqual(ranking['top_k_overlap_fraction'], 1. / 3.)
        self.assertEqual(ranking['predicted_top_k_valid_count'], 1)
        self.assertEqual(ranking['selected_minimum']['flat_grid_index'], 2)
        self.assertEqual(ranking['selected_minimum']['cached_true_cost_rank'], 3)
        self.assertEqual(ranking['selected_minimum']['relative_gap_above_cached_best'], 2.)

    def test_minimum_ties_use_flat_index_and_all_invalid_has_no_selected_design(self):
        truth = np.array([1., 2., 3.])
        mask = np.ones(3, dtype=bool)
        tied = ranking_metrics(truth, np.array([2., 1., 1.]), mask, top_k=2)
        self.assertEqual(tied['selected_minimum']['flat_grid_index'], 1)
        self.assertEqual(tied['top_k_overlap_fraction'], .5)
        invalid = ranking_metrics(truth, np.array([np.nan, 0., np.inf]), mask, top_k=3)
        self.assertEqual(invalid['top_k_overlap_fraction'], 0.)
        self.assertIsNone(invalid['selected_minimum'])

    def test_grid_matches_use_absolute_tolerance_and_distinguish_holdout(self):
        grid = np.array([[-2000. + 1e-9, 3000.], [-2000. + 1e-6, 3000.],
                         [-2500., 3500.]])
        train = matching_grid_mask(grid, np.array([[-2000., 3000.]]))
        validation = matching_grid_mask(grid, np.array([[-2500., 3500.]]))
        np.testing.assert_array_equal(train, [True, False, False])
        np.testing.assert_array_equal(validation, [False, False, True])
        np.testing.assert_array_equal(matching_grid_mask(grid, np.empty((0, 2))), [False] * 3)

    def test_log_interpolation_uses_training_labels_and_reports_nearest_hull_fallback(self):
        train = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
        data = {'train_inputs': train, 'train_cost': np.exp(train[:, 0] + 2. * train[:, 1]),
                'validation_inputs': np.array([[.5, .5], [2., 2.]]),
                'validation_cost': np.array([1e20, 1e-20])}
        grid = {'inputs': np.array([[.25, .25], [.8, .7], [2., 2.]]),
                'stable_mask': np.array([True, False, True])}
        predictions = interpolation_predictions(data, grid)
        linear = predictions['linear_log_cost']
        nearest = predictions['nearest_log_cost']
        np.testing.assert_allclose(linear['grid_prediction'], np.exp([.75, 2.2, 3.]), rtol=1e-14)
        np.testing.assert_allclose(linear['validation_prediction'], np.exp([1.5, 3.]), rtol=1e-14)
        self.assertEqual(linear['grid_prediction'][-1], nearest['grid_prediction'][-1])
        self.assertEqual(linear['coverage']['grid']['inside_training_convex_hull_count'], 2)
        self.assertEqual(linear['coverage']['grid']['nearest_fallback_count'], 1)
        self.assertEqual(linear['coverage']['stable_grid']['inside_training_convex_hull_count'], 1)
        self.assertEqual(linear['coverage']['stable_grid']['nearest_fallback_count'], 1)
        changed = interpolation_predictions({**data, 'validation_cost': np.array([1., 2.])}, grid)
        for baseline in ('linear_log_cost', 'nearest_log_cost'):
            np.testing.assert_array_equal(predictions[baseline]['grid_prediction'],
                                          changed[baseline]['grid_prediction'])


if __name__ == '__main__':
    unittest.main()
