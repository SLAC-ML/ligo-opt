"""Small synthetic integrations for grouped training and protected replay."""

import contextlib
import io
import math
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import h5py
import networkx as nx
import numpy as np
import torch

from MLP.stencil.checkpoint import load_checkpoint
from MLP.stencil.data import StencilDataset
from MLP.stencil.finetune import run_finetune
from MLP.stencil.losses import GroupedStencilLoss
from MLP.stencil.model import encode_deltas
from MLP.stencil.training import grouped_batches, train_base_power_predictor, _validation_metrics
from utils.training_groups import split_design_indices


DETECTOR = 'p_ITM_p2_i'
SEED = 9302


def write_designs(path, amplitudes, *, offset=0., singleton=False, zero_groups=()):
    size = 1 if singleton else 5
    with h5py.File(path, 'w') as handle:
        handle.attrs['design_group_size'] = size
        for group in reversed(range(len(amplitudes))):
            itm, etm = -1900. - offset - 30. * group, 2200. + offset + 40. * group
            si, se = abs(.0033 * itm), abs(.0033 * etm)
            geometry = ((itm, etm), (itm + si, etm), (itm - si, etm),
                        (itm, etm + se), (itm, etm - se))
            center, amplitude = 200. + group, amplitudes[group]
            powers = (center, center + amplitude, center - .5 * amplitude,
                      center + 2. * amplitude, center - amplitude)
            q_real, q_imag = -1000. + group, 400. + group
            if group in zero_groups:
                powers, q_real, q_imag = (0.,) * 5, 0., 0.
            for direction in reversed(range(size)):
                graph = nx.DiGraph()
                graph.add_node('ITM.p1.i', Rc=geometry[direction][0],
                               q_re=q_real, q_im=q_imag, pd=1.)
                graph.add_node('ETM.p1.i', Rc=geometry[direction][1], pd=1.)
                graph.add_node('ITM.p2.i', pd=powers[direction])
                handle.create_dataset(f'sim_{size * group + direction}', data=np.void(pickle.dumps(graph)))


class StencilTrainingTests(unittest.TestCase):
    def setUp(self):
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        self.cpu = patch.object(torch.cuda, 'is_available', return_value=False)
        self.cpu.start()
        self.addCleanup(self.cpu.stop)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.settings = {'n_epochs': 2, 'batch_size': 10, 'save_loss_interval': 1, 'print_interval': 100}

    def train(self, data_path, checkpoint_path=None, settings=None):
        checkpoint_path = self.root / 'base.pt' if checkpoint_path is None else checkpoint_path
        with contextlib.redirect_stdout(io.StringIO()):
            train_base_power_predictor(data_path, checkpoint_path, settings or self.settings,
                                       detector=DETECTOR, model_config={'hidden_sizes': [8, 8]}, seed=SEED)
        return load_checkpoint(checkpoint_path, device='cpu')

    def finetune(self, number, settings=None, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            prefix = run_finetune(self.root, self.root / 'base.pt', str(self.root / 'checkpoint_round{}'),
                                  current_round=number,
                                  hyperparams=self.settings if settings is None else settings, **kwargs)
        return load_checkpoint(prefix + '.pt', device='cpu')

    def test_base_scale_split_normalization_and_reload(self):
        train_rows, validation_rows = split_design_indices(30, seed=SEED, group_size=5)
        held_out = {row // 5 for row in validation_rows}
        # Holdout responses are intentionally much larger than training responses.
        path = self.root / 'base_30.h5'
        write_designs(path, [80. if group in held_out else 2. for group in range(6)])
        model, payload = self.train(path)
        metadata = payload['training_metadata']
        dataset = StencilDataset([path], detector=DETECTOR)
        groups = [row // 5 for row in train_rows[::5]]
        expected_scale = dataset.deltas[groups].square().mean().sqrt().item()
        self.assertAlmostEqual(metadata['delta_scale_w'], expected_scale, places=11)
        self.assertAlmostEqual(metadata['delta_scale_reference_w'], expected_scale, places=11)
        self.assertEqual(metadata['delta_scale_multiplier'], 1.)
        self.assertEqual(metadata['hyperparams']['delta_scale_multiplier'], 1.)
        self.assertEqual(metadata['train_indices'], train_rows)
        self.assertEqual(metadata['validation_indices'], validation_rows)
        self.assertEqual(metadata['training_row_count'], len(train_rows))
        self.assertEqual(metadata['training_group_count'], len(groups))
        self.assertEqual(metadata['optimizer_updates_per_epoch'], math.ceil(len(train_rows) / 10))
        self.assertEqual(metadata['optimizer_update_count'], 2 * math.ceil(len(train_rows) / 10))
        self.assertEqual(metadata['checkpoint_selection'], 'nominal_delta_loss')
        self.assertEqual(metadata['loss_config']['delta_weight'], 10.)
        torch.testing.assert_close(model.input_mean, dataset.x[groups].mean(dim=0), rtol=0, atol=0)
        self.assertTrue(all(parameter.dtype == torch.float64 for parameter in model.parameters()))
        with torch.no_grad():
            output = model(dataset.x[metadata['validation_group_indices']])
            loss = GroupedStencilLoss(metadata['loss_config'], metadata['delta_scale_w'])(
                output, dataset.y[metadata['validation_group_indices']],
                dataset.deltas[metadata['validation_group_indices']], dataset.delta_mask[metadata['validation_group_indices']],
            ).mean().item()
        self.assertAlmostEqual(metadata['best_selection_score'], loss, places=12)
        self.assertTrue(math.isfinite(metadata['best_power_metrics']['delta_zero_baseline_mae']))

    def test_scale_floor_and_failed_initial_groups_are_retained(self):
        path = self.root / 'base_30.h5'
        train_rows, _ = split_design_indices(30, seed=SEED, group_size=5)
        write_designs(path, [.01] * 6, zero_groups=(train_rows[0] // 5,))
        _, payload = self.train(path)
        metadata = payload['training_metadata']
        self.assertEqual(metadata['delta_scale_w'], 1.)
        self.assertEqual(metadata['delta_scale_reference_w'], 1.)
        self.assertEqual(metadata['delta_scale_multiplier'], 1.)
        self.assertEqual(metadata['training_row_count'], 20)
        self.assertEqual(metadata['training_group_count'], 4)

    def test_scale_multiplier_uses_training_reference_and_actual_selection_loss(self):
        train_rows, validation_rows = split_design_indices(30, seed=SEED, group_size=5)
        held_out = {row // 5 for row in validation_rows}
        path = self.root / 'base_30.h5'
        # Large held-out responses must not increase the fitted reference.
        write_designs(path, [80. if group in held_out else 2. for group in range(6)])
        model, payload = self.train(path, settings={**self.settings, 'delta_scale_multiplier': .1})
        metadata = payload['training_metadata']
        dataset = StencilDataset([path], detector=DETECTOR)
        training_groups = [row // 5 for row in train_rows[::5]]
        reference = max(1., dataset.deltas[training_groups].square().mean().sqrt().item())
        self.assertAlmostEqual(reference, 2.5, places=11)
        self.assertAlmostEqual(metadata['delta_scale_reference_w'], reference, places=11)
        self.assertEqual(metadata['delta_scale_multiplier'], .1)
        self.assertEqual(metadata['hyperparams']['delta_scale_multiplier'], .1)
        self.assertAlmostEqual(metadata['delta_scale_w'], .1 * reference, places=11)
        validation = metadata['validation_group_indices']
        with torch.no_grad():
            output = model(dataset.x[validation])
            arguments = (output, dataset.y[validation], dataset.deltas[validation], dataset.delta_mask[validation])
            effective = GroupedStencilLoss(metadata['loss_config'], metadata['delta_scale_w']).components(*arguments)
            unscaled = GroupedStencilLoss(metadata['loss_config'], reference)(*arguments).mean().item()
        actual_score = effective['total_loss'].mean().item()
        self.assertAlmostEqual(metadata['best_selection_score'], actual_score, places=12)
        self.assertAlmostEqual(metadata['best_validation_scores']['validation_delta_loss'],
                               effective['delta_loss'].mean().item(), places=12)
        self.assertGreater(abs(actual_score - unscaled), 1.)

    def test_scale_floor_is_applied_before_multiplier(self):
        path = self.root / 'base_30.h5'
        write_designs(path, [.01] * 6)
        _, payload = self.train(path, settings={**self.settings, 'delta_scale_multiplier': .1})
        metadata = payload['training_metadata']
        self.assertEqual(metadata['loss_config']['delta_scale_floor_w'], 1.)
        self.assertEqual(metadata['delta_scale_reference_w'], 1.)
        self.assertEqual(metadata['delta_scale_multiplier'], .1)
        self.assertEqual(metadata['delta_scale_w'], .1)

    def test_scaled_finetuning_inherits_frozen_effective_scale_without_reapplying(self):
        path = self.root / 'base_30.h5'
        write_designs(path, [1., 2., 3., 4., 5., 6.])
        base_model, payload = self.train(path, settings={**self.settings, 'delta_scale_multiplier': .1})
        base = payload['training_metadata']
        # These new labels would substantially change a refitted response RMS.
        write_designs(self.root / 'round1.h5', [50.], offset=2000.)
        write_designs(self.root / 'round2.h5', [100.], offset=4000.)
        for number in (1, 2):
            # Omit alpha deliberately: the saved contract must take precedence
            # over the training parameter's default value of one.
            model, payload = self.finetune(number)
            current = payload['training_metadata']
            self.assertEqual(current['delta_scale_reference_w'], base['delta_scale_reference_w'])
            self.assertEqual(current['delta_scale_multiplier'], .1)
            self.assertEqual(current['hyperparams']['delta_scale_multiplier'], .1)
            self.assertEqual(current['delta_scale_w'], base['delta_scale_w'])
            self.assertAlmostEqual(current['delta_scale_w'], .1 * base['delta_scale_reference_w'], places=12)
            torch.testing.assert_close(model.input_mean, base_model.input_mean, rtol=0, atol=0)
            torch.testing.assert_close(model.input_scale, base_model.input_scale, rtol=0, atol=0)
            original = StencilDataset([path], detector=DETECTOR)
            validation = current['validation_group_indices']
            with torch.no_grad():
                selected_loss = GroupedStencilLoss(current['loss_config'], current['delta_scale_w'])(
                    model(original.x[validation]), original.y[validation],
                    original.deltas[validation], original.delta_mask[validation],
                ).mean().item()
            self.assertAlmostEqual(current['best_selection_score'], selected_loss, places=12)

    def test_finetune_rejects_explicit_scale_multiplier_change_before_writing(self):
        path = self.root / 'base_30.h5'
        write_designs(path, [1., 2., 3., 4., 5., 6.])
        self.train(path, settings={**self.settings, 'delta_scale_multiplier': .1})
        write_designs(self.root / 'round1.h5', [50.], offset=2000.)
        with self.assertRaisesRegex(ValueError, 'multiplier|scale'):
            self.finetune(1, settings={**self.settings, 'delta_scale_multiplier': 1.})
        self.assertFalse((self.root / 'checkpoint_round1.pt').exists())
        self.assertFalse((self.root / 'checkpoint_round1.txt').exists())
        # Repeating the exact inherited contract is explicitly supported.
        _, payload = self.finetune(1, settings={**self.settings, 'delta_scale_multiplier': .1})
        self.assertEqual(payload['training_metadata']['delta_scale_multiplier'], .1)

    def test_legacy_checkpoint_without_multiplier_metadata_inherits_unit_multiplier(self):
        path = self.root / 'base_30.h5'
        write_designs(path, [1., 2., 3., 4., 5., 6.])
        _, payload = self.train(path)
        original_scale = payload['training_metadata']['delta_scale_w']
        # Older checkpoints record only the already effective delta_scale_w.
        payload['training_metadata'].pop('delta_scale_reference_w')
        payload['training_metadata'].pop('delta_scale_multiplier')
        payload['training_metadata']['hyperparams'].pop('delta_scale_multiplier')
        torch.save(payload, self.root / 'base.pt')
        write_designs(self.root / 'round1.h5', [50.], offset=2000.)
        _, current_payload = self.finetune(1)
        current = current_payload['training_metadata']
        self.assertEqual(current['delta_scale_multiplier'], 1.)
        self.assertEqual(current['hyperparams']['delta_scale_multiplier'], 1.)
        self.assertEqual(current['delta_scale_reference_w'], original_scale)
        self.assertEqual(current['delta_scale_w'], original_scale)

    def test_invalid_scale_multipliers_fail_before_writing(self):
        path = self.root / 'base_30.h5'
        write_designs(path, [1., 2., 3., 4., 5., 6.])
        for multiplier in (0., -.1, float('nan'), float('inf'), -float('inf'),
                           True, False, None, '.1', .1 + 0j, [.1]):
            with self.subTest(multiplier=multiplier), self.assertRaises(ValueError):
                self.train(path, settings={**self.settings, 'delta_scale_multiplier': multiplier})
        self.assertFalse((self.root / 'base.pt').exists())
        self.assertFalse((self.root / 'base.txt').exists())

    def test_two_round_replay_preserves_holdout_normalization_scale_and_singleton(self):
        path = self.root / 'base_30.h5'
        write_designs(path, [1., 2., 3., 4., 5., 6.])
        base_model, payload = self.train(path)
        base = payload['training_metadata']
        write_designs(self.root / 'round1.h5', [50.], offset=2000.)
        write_designs(self.root / 'round2.h5', [0.], offset=4000., singleton=True, zero_groups=(0,))
        write_designs(self.root / 'round3.h5', [100.], offset=8000.)  # future is ignored
        for number, added, newest in ((1, 5, 5), (2, 6, 1)):
            model, payload = self.finetune(number)
            current = payload['training_metadata']
            self.assertEqual(current['train_indices'], base['train_indices'])
            self.assertEqual(current['validation_indices'], base['validation_indices'])
            self.assertEqual(current['training_row_count'], base['training_row_count'] + added)
            self.assertEqual(current['training_group_count'], base['training_group_count'] + number)
            self.assertEqual(current['validation_row_count'], base['validation_row_count'])
            self.assertEqual(current['newest_round_weight'], 30. / newest)
            self.assertEqual(current['newest_round_count'], newest)
            self.assertEqual(current['delta_scale_w'], base['delta_scale_w'])
            self.assertEqual(current['loss_config'], base['loss_config'])
            self.assertEqual(current['replay_rounds'], list(range(1, number)))
            torch.testing.assert_close(model.input_mean, base_model.input_mean, rtol=0, atol=0)
            torch.testing.assert_close(model.input_scale, base_model.input_scale, rtol=0, atol=0)
            expected_rows = base['training_row_count'] + added
            self.assertEqual(current['optimizer_updates_per_epoch'], math.ceil(expected_rows / 10))

    def test_group_batching_matches_row_update_count_without_splitting_groups(self):
        generator = torch.Generator().manual_seed(SEED)
        sizes = torch.tensor([5] * 80)
        batches = grouped_batches(sizes, 32, generator)
        self.assertEqual(len(batches), 13)
        self.assertEqual(sorted(torch.cat(batches).tolist()), list(range(80)))
        mixed = grouped_batches(torch.tensor([5, 5, 1, 1]), 5, generator)
        self.assertEqual(len(mixed), 3)
        self.assertEqual(sorted(torch.cat(mixed).tolist()), list(range(4)))

    def test_full_cost_diagnostics_report_invalid_predictions_and_match_existing_sensitivity(self):
        predicted_nominal = torch.tensor([[201.], [200.], [1.]], dtype=torch.float64)
        predicted_deltas = torch.tensor([[2., 0., 0., 0.], [-300., 0., 0., 0.],
                                         [0., 0., 0., 0.]], dtype=torch.float64)
        outputs = torch.cat((predicted_nominal.log1p(), encode_deltas(predicted_deltas)), dim=1)
        data = {
            'y': torch.tensor([[200.], [200.], [0.]], dtype=torch.float64).log1p(),
            'deltas': torch.zeros((3, 4), dtype=torch.float64),
            'mask': torch.ones((3, 4), dtype=torch.bool),
            'steps': torch.tensor([[2., 4.]] * 3, dtype=torch.float64),
            'nominal_q_valid': torch.tensor([True, True, False]),
            'fixed_q_valid': torch.tensor([[True] * 4, [True] * 4, [False] * 4]),
        }
        metrics = _validation_metrics(outputs, data, GroupedStencilLoss())
        self.assertEqual(metrics['full_cost_true_valid_group_count'], 2)
        self.assertEqual(metrics['full_cost_sample_count'], 1)
        self.assertEqual(metrics['full_cost_invalid_prediction_count'], 1)
        self.assertEqual(metrics['reconstructed_negative_power_count'], 1)
        self.assertAlmostEqual(metrics['full_cost_mae'], abs(.5 / 201. + .5 * (2. / 2.) - .5 / 200.), places=12)
        self.assertAlmostEqual(metrics['perturbation_cost_mae'], (1. + 150. + 0.) / 3., places=12)

    def test_weighted_training_objective_matches_independent_group_calculation(self):
        import MLP.stencil.training as training
        path = self.root / 'base_30.h5'
        write_designs(path, [1., 2., 3., 4., 5., 6.])
        write_designs(self.root / 'round1.h5', [10.], offset=100.)
        original_builder = training.build_stencil_predictor

        def constant_builder(config):
            model = original_builder(config)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
            return model

        with patch.object(training, 'build_stencil_predictor', side_effect=constant_builder), \
                patch.object(torch.optim.AdamW, 'step', new=lambda *args, **kwargs: None):
            _, base_payload = self.train(path)
            model, payload = self.finetune(1)
        metadata = payload['training_metadata']
        base = StencilDataset([path], detector=DETECTOR)
        newest = StencilDataset([self.root / 'round1.h5'], detector=DETECTOR)
        indices = base_payload['training_metadata']['train_group_indices']
        x = torch.cat((base.x[indices], newest.x))
        targets = torch.cat((base.y[indices], newest.y))
        deltas = torch.cat((base.deltas[indices], newest.deltas))
        mask = torch.cat((base.delta_mask[indices], newest.delta_mask))
        weights = torch.tensor([1.] * len(indices) + [metadata['newest_round_weight']], dtype=torch.float64)
        with torch.no_grad():
            losses = GroupedStencilLoss(metadata['loss_config'], metadata['delta_scale_w'])(model(x), targets, deltas, mask)
            expected = (losses * weights).mean().item()
        self.assertAlmostEqual(metadata['history'][0]['training_loss'], expected, places=12)

    def test_singleton_objective_uses_one_row_of_nominal_supervision(self):
        import MLP.stencil.training as training
        path = self.root / 'base_30.h5'
        write_designs(path, [1., 2., 3., 4., 5., 6.])
        write_designs(self.root / 'round1.h5', [10.], offset=100.)
        write_designs(self.root / 'round2.h5', [0.], offset=200., singleton=True, zero_groups=(0,))
        original_builder = training.build_stencil_predictor

        def constant_builder(config):
            model = original_builder(config)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
            return model

        with patch.object(training, 'build_stencil_predictor', side_effect=constant_builder), \
                patch.object(torch.optim.AdamW, 'step', new=lambda *args, **kwargs: None):
            _, base_payload = self.train(path)
            self.finetune(1)
            model, payload = self.finetune(2)
        metadata = payload['training_metadata']
        base = StencilDataset([path], detector=DETECTOR)
        first = StencilDataset([self.root / 'round1.h5'], detector=DETECTOR)
        newest = StencilDataset([self.root / 'round2.h5'], detector=DETECTOR)
        indices = base_payload['training_metadata']['train_group_indices']
        parts = [(base, indices), (first, [0]), (newest, [0])]
        x = torch.cat([dataset.x[selected] for dataset, selected in parts])
        targets = torch.cat([dataset.y[selected] for dataset, selected in parts])
        deltas = torch.cat([dataset.deltas[selected] for dataset, selected in parts])
        mask = torch.cat([dataset.delta_mask[selected] for dataset, selected in parts])
        sizes = torch.cat([dataset.group_sizes[selected] for dataset, selected in parts]).double()
        weights = torch.tensor([1.] * (len(indices) + 1) + [metadata['newest_round_weight']], dtype=torch.float64)
        with torch.no_grad():
            components = GroupedStencilLoss(metadata['loss_config'], metadata['delta_scale_w']).components(
                model(x), targets, deltas, mask,
            )
            expected = (components['total_loss'] * sizes * weights).sum().item() / sizes.sum().item()
        self.assertEqual(components['delta_loss'][-1].item(), 0.)
        self.assertAlmostEqual(metadata['history'][0]['training_loss'], expected, places=12)

    def test_singleton_minibatch_gradients_are_unbiased_for_row_objective(self):
        import MLP.stencil.training as training
        path = self.root / 'base_10.h5'
        write_designs(path, [1., 2.])
        write_designs(self.root / 'round1.h5', [10.], offset=100.)
        write_designs(self.root / 'round2.h5', [0.], offset=200., singleton=True, zero_groups=(0,))
        self.train(path)
        # Freeze every update and collect the actual nominal-head gradients.
        gradients = []

        def record_step(optimizer, *args, **kwargs):
            if record_step.capture:
                gradients.append(record_step.parameter.grad.detach().clone())

        record_step.capture = False
        record_step.parameter = None
        original_fit = training._fit_model

        def recording_fit(model, *args, **kwargs):
            record_step.parameter = model.nominal_head.bias
            return original_fit(model, *args, **kwargs)

        # finetune.py imports _fit_model directly, so patch that binding too.
        with patch.object(torch.optim.AdamW, 'step', new=record_step), \
                patch('MLP.stencil.finetune._fit_model', side_effect=recording_fit):
            self.finetune(1)
            record_step.capture = True
            with contextlib.redirect_stdout(io.StringIO()):
                prefix = run_finetune(
                    self.root, self.root / 'base.pt', str(self.root / 'checkpoint_round{}'),
                    current_round=2, hyperparams={**self.settings, 'n_epochs': 1, 'batch_size': 5},
                )
        model, payload = load_checkpoint(prefix + '.pt', device='cpu')
        metadata = payload['training_metadata']
        base = StencilDataset([path], detector=DETECTOR)
        first = StencilDataset([self.root / 'round1.h5'], detector=DETECTOR)
        newest = StencilDataset([self.root / 'round2.h5'], detector=DETECTOR)
        parts = [(base, metadata['train_group_indices']), (first, [0]), (newest, [0])]
        x = torch.cat([dataset.x[selected] for dataset, selected in parts])
        targets = torch.cat([dataset.y[selected] for dataset, selected in parts])
        deltas = torch.cat([dataset.deltas[selected] for dataset, selected in parts])
        mask = torch.cat([dataset.delta_mask[selected] for dataset, selected in parts])
        sizes = torch.cat([dataset.group_sizes[selected] for dataset, selected in parts]).double()
        weights = torch.tensor([1., 1., metadata['newest_round_weight']], dtype=torch.float64)
        model.zero_grad()
        losses = GroupedStencilLoss(metadata['loss_config'], metadata['delta_scale_w'])(
            model(x), targets, deltas, mask,
        )
        (losses * sizes * weights).sum().div(sizes.sum()).backward()
        self.assertEqual(len(gradients), 3)  # eleven rows / row-budget five
        torch.testing.assert_close(torch.stack(gradients).mean(dim=0), model.nominal_head.bias.grad,
                                   rtol=1e-12, atol=1e-12)

    def test_provenance_and_overwrite_protection(self):
        path = self.root / 'base_30.h5'
        write_designs(path, [1., 2., 3., 4., 5., 6.])
        self.train(path)
        with self.assertRaises(FileExistsError):
            self.train(path)
        write_designs(self.root / 'round1.h5', [10.], offset=100.)
        write_designs(path, [2., 3., 4., 5., 6., 7.])
        with self.assertRaisesRegex(ValueError, 'changed after training'):
            self.finetune(1)

    def test_modified_historical_feedback_is_rejected(self):
        path = self.root / 'base_30.h5'
        write_designs(path, [1., 2., 3., 4., 5., 6.])
        self.train(path)
        write_designs(self.root / 'round1.h5', [10.], offset=100.)
        self.finetune(1)
        write_designs(self.root / 'round1.h5', [11.], offset=100.)
        write_designs(self.root / 'round2.h5', [20.], offset=200.)
        with self.assertRaisesRegex(ValueError, 'Historical feedback round 1 changed'):
            self.finetune(2)

    def test_modified_base_checkpoint_is_rejected_by_next_round(self):
        path = self.root / 'base_30.h5'
        write_designs(path, [1., 2., 3., 4., 5., 6.])
        self.train(path)
        write_designs(self.root / 'round1.h5', [10.], offset=100.)
        self.finetune(1)
        write_designs(self.root / 'round2.h5', [20.], offset=200.)
        # A valid but different checkpoint file must not quietly change lineage.
        checkpoint = self.root / 'base.pt'
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        payload['training_metadata']['unrelated_change'] = True
        torch.save(payload, checkpoint)
        with self.assertRaisesRegex(ValueError, 'different or modified base checkpoint'):
            self.finetune(2)

    def test_invalid_training_settings_fail_before_writing(self):
        path = self.root / 'base_30.h5'
        write_designs(path, [1., 2., 3., 4., 5., 6.])
        for overrides in ({'batch_size': 4}, {'checkpoint_selection': 'all_row_power_loss'},
                          {'unknown_setting': True}, {'loss': {'supervision': 'row_power'}}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.train(path, settings={**self.settings, **overrides})
        self.assertFalse((self.root / 'base.pt').exists())


if __name__ == '__main__':
    unittest.main()
