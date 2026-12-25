"""Synthetic checks for stable-only training without a second experiment change."""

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
from MLP.stencil.model import build_stencil_predictor
from MLP.stencil.training import (
    grouped_batches, preflight_stencil_training, train_base_power_predictor,
)
from utils.training_groups import split_design_indices


SEED = 9302
DETECTOR = 'p_ITM_p2_i'
CONFIG = {'hidden_sizes': [8, 8]}


def write_stencils(path, geometries, zero_groups=()):
    """Complete saved stencils; zero labels intentionally independent of geometry."""
    with h5py.File(path, 'w') as handle:
        handle.attrs['design_group_size'] = 5
        handle.attrs['roc_perturbation_fraction'] = .0033
        for index, (itm, etm) in enumerate(geometries):
            di, de = abs(itm * .0033), abs(etm * .0033)
            coordinates = ((itm, etm), (itm + di, etm), (itm - di, etm),
                           (itm, etm + de), (itm, etm - de))
            center = 200. + index
            powers = (center, center + .4, center - .2, center + .8, center - .4)
            q = (-1000., 400.)
            if index in zero_groups:
                powers, q = (0.,) * 5, (0., 0.)
            for direction, geometry in enumerate(coordinates):
                graph = nx.DiGraph()
                graph.add_node('ITM.p1.i', Rc=geometry[0], q_re=q[0], q_im=q[1], pd=1.)
                graph.add_node('ETM.p1.i', Rc=geometry[1], pd=1.)
                graph.add_node('ITM.p2.i', pd=powers[direction])
                handle.create_dataset(f'sim_{index * 5 + direction}', data=np.void(pickle.dumps(graph)))


class StableTrainingTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        self.cpu = patch.object(torch.cuda, 'is_available', return_value=False)
        self.cpu.start()
        self.addCleanup(self.cpu.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / 'base_50.h5'
        self.reference = self.root / 'reference.pt'
        self.base = self.root / 'base.pt'
        self.settings = {
            'n_epochs': 2, 'batch_size': 10, 'save_loss_interval': 1,
            'print_interval': 100, 'delta_scale_multiplier': .1,
        }
        train, validation = split_design_indices(50, seed=SEED, group_size=5)
        self.train_groups = train[::5]
        self.train_groups = [index // 5 for index in self.train_groups]
        self.validation_groups = [index // 5 for index in validation[::5]]
        self.excluded_train = self.train_groups[:2]
        self.excluded_validation = self.validation_groups[:1]
        geometries = [(-2600. - 20 * index, 2600. + 20 * index) for index in range(10)]
        geometries[self.excluded_train[0]] = (-1500., 2000.)  # unstable nominal
        geometries[self.excluded_train[1]] = (-2000., 2000.)  # stable nominal, unstable partner
        geometries[self.excluded_validation[0]] = (-1500., 2000.)
        self.zero_group = self.train_groups[2]
        write_stencils(self.data, geometries, zero_groups=(self.zero_group,))
        self._train(self.reference, self.settings)
        self.stable_settings = {
            **self.settings, 'stability_policy': 'all_five',
            'reference_checkpoint': str(self.reference), 'cavity_length_m': 3994.47,
        }

    def _train(self, checkpoint, settings, model_config=CONFIG):
        with contextlib.redirect_stdout(io.StringIO()):
            train_base_power_predictor(self.data, checkpoint, settings,
                                       detector=DETECTOR, model_config=model_config, seed=SEED)
        return load_checkpoint(checkpoint, device='cpu')

    def _fine(self, number, settings=None):
        with contextlib.redirect_stdout(io.StringIO()):
            prefix = run_finetune(
                self.root, self.base, str(self.root / 'round{}_model'), current_round=number,
                hyperparams=self.settings if settings is None else settings,
            )
        return load_checkpoint(prefix + '.pt', device='cpu')

    def test_preflight_filters_whole_groups_without_refitting_preprocessing(self):
        before = torch.random.get_rng_state().clone()
        summary = preflight_stencil_training(self.data, self.stable_settings,
                                             detector=DETECTOR, model_config=CONFIG, seed=SEED)
        torch.testing.assert_close(torch.random.get_rng_state(), before, rtol=0, atol=0)
        _, reference = load_checkpoint(self.reference, device='cpu')
        source = reference['training_metadata']
        self.assertEqual(summary['training_group_count'], 6)
        self.assertEqual(summary['validation_group_count'], 1)
        self.assertEqual(summary['training_row_count'], 30)
        self.assertEqual(summary['validation_row_count'], 5)
        self.assertEqual(summary['reference_training_row_count'], 40)
        self.assertEqual(summary['optimizer_updates_per_epoch'], 4)
        self.assertEqual(summary['excluded_train_group_indices'], self.excluded_train)
        self.assertIn(self.zero_group, summary['eligible_train_group_indices'])
        self.assertEqual(summary['delta_scale_w'], source['delta_scale_w'])
        self.assertEqual(summary['delta_scale_reference_w'], source['delta_scale_reference_w'])
        self.assertEqual(summary['input_mean'], reference['state_dict']['input_mean'].tolist())
        self.assertEqual(summary['input_scale'], reference['state_dict']['input_scale'].tolist())
        self.assertFalse(self.base.exists())

    def test_checkpoint_score_uses_only_eligible_validation_and_keeps_updates(self):
        model, payload = self._train(self.base, self.stable_settings)
        metadata = payload['training_metadata']
        dataset = StencilDataset([self.data], detector=DETECTOR)
        indices = metadata['eligible_validation_group_indices']
        with torch.no_grad():
            actual = GroupedStencilLoss(metadata['loss_config'], metadata['delta_scale_w'])(
                model(dataset.x[indices]), dataset.y[indices], dataset.deltas[indices],
                dataset.delta_mask[indices],
            ).mean().item()
        self.assertAlmostEqual(metadata['best_selection_score'], actual, places=12)
        self.assertEqual(metadata['validation_row_count'], 5)
        self.assertEqual(metadata['training_row_count'], 30)
        self.assertEqual(metadata['optimizer_update_count'], 8)
        self.assertEqual(metadata['train_group_indices'], self.train_groups)
        self.assertEqual(metadata['validation_group_indices'], self.validation_groups)
        self.assertTrue(metadata['reference_checkpoint_sha256'])

    def test_reference_never_supplies_learned_weights(self):
        import MLP.stencil.training as training
        torch.manual_seed(SEED)
        expected = build_stencil_predictor(CONFIG)
        reference_model, _ = load_checkpoint(self.reference, device='cpu')
        captured = {}

        def inspect(model, *args, **kwargs):
            captured.update({name: value.detach().clone() for name, value in model.named_parameters()})
            dataset = StencilDataset([self.data], detector=DETECTOR)
            eligible_training = [index for index in self.train_groups if index not in self.excluded_train]
            eligible_validation = [index for index in self.validation_groups
                                   if index not in self.excluded_validation]
            torch.testing.assert_close(args[0]['x'], dataset.x[eligible_training], rtol=0, atol=0)
            torch.testing.assert_close(args[2]['x'], dataset.x[eligible_validation], rtol=0, atol=0)
            self.assertEqual(kwargs['reference_row_count'], 40)
            return self.base

        with patch.object(training, '_fit_model', side_effect=inspect):
            self._train_without_load()
        for name, parameter in expected.named_parameters():
            torch.testing.assert_close(captured[name], parameter, rtol=0, atol=0)
        self.assertTrue(any(not torch.equal(captured[name], parameter)
                            for name, parameter in reference_model.named_parameters()))

    def _train_without_load(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return train_base_power_predictor(self.data, self.base, self.stable_settings,
                                              detector=DETECTOR, model_config=CONFIG, seed=SEED)

    def test_feedback_filtering_preserves_holdout_weight_scale_and_reference_budget(self):
        base_model, base_payload = self._train(self.base, self.stable_settings)
        write_stencils(self.root / 'round1.h5', [(-2700., 2700.), (-1500., 2000.)])
        write_stencils(self.root / 'round2.h5', [(-2750., 2750.)])
        for number, reference_rows, actual_rows in ((1, 50, 35), (2, 55, 40)):
            model, payload = self._fine(number)
            metadata = payload['training_metadata']
            self.assertEqual(metadata['training_row_count'], actual_rows)
            self.assertEqual(metadata['reference_training_row_count'], reference_rows)
            self.assertEqual(metadata['optimizer_updates_per_epoch'], math.ceil(reference_rows / 10))
            self.assertEqual(metadata['delta_scale_w'], base_payload['training_metadata']['delta_scale_w'])
            self.assertEqual(metadata['round_eligible_data_counts']['1'], 5)
            self.assertEqual(metadata['round_stability_eligibility']['1']['stability_mask'], [True, False])
            self.assertEqual(metadata['newest_round_weight'], 50. / (10 if number == 1 else 5))
            self.assertEqual(metadata['validation_row_count'], 5)
            torch.testing.assert_close(model.input_mean, base_model.input_mean, rtol=0, atol=0)
            torch.testing.assert_close(model.input_scale, base_model.input_scale, rtol=0, atol=0)

    def test_conflicting_finetune_policy_reference_length_or_multiplier_fails(self):
        self._train(self.base, self.stable_settings)
        write_stencils(self.root / 'round1.h5', [(-2700., 2700.)])
        for override in ({'stability_policy': 'legacy'}, {'cavity_length_m': 3900.},
                         {'reference_checkpoint': None}, {'delta_scale_multiplier': 1.}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                self._fine(1, {**self.settings, **override})
        self.assertFalse((self.root / 'round1_model.pt').exists())

    def test_reference_source_mutation_is_rejected_by_base_and_finetuning(self):
        self._train(self.base, self.stable_settings)
        write_stencils(self.root / 'round1.h5', [(-2700., 2700.)])
        payload = torch.load(self.reference, weights_only=True, map_location='cpu')
        payload['training_metadata']['split_seed'] += 1
        torch.save(payload, self.reference)
        with self.assertRaisesRegex(ValueError, 'Reference'):
            self._fine(1)
        with self.assertRaisesRegex(ValueError, 'split_seed'):
            preflight_stencil_training(self.data, self.stable_settings,
                                       detector=DETECTOR, model_config=CONFIG, seed=SEED)

    def test_changed_eligibility_metadata_is_rejected(self):
        self._train(self.base, self.stable_settings)
        payload = torch.load(self.base, weights_only=True, map_location='cpu')
        payload['training_metadata']['base_stability_mask'][0] ^= True
        torch.save(payload, self.base)
        write_stencils(self.root / 'round1.h5', [(-2700., 2700.)])
        with self.assertRaisesRegex(ValueError, 'eligibility'):
            self._fine(1)

    def test_reference_data_or_model_contract_mismatch_is_rejected(self):
        for field, value in (('base_data_sha256', 'wrong'), ('delta_scale_multiplier', 1.)):
            with self.subTest(field=field):
                payload = torch.load(self.reference, weights_only=True, map_location='cpu')
                original = payload['training_metadata'][field]
                payload['training_metadata'][field] = value
                torch.save(payload, self.reference)
                with self.assertRaises(ValueError):
                    preflight_stencil_training(self.data, self.stable_settings,
                                               detector=DETECTOR, model_config=CONFIG, seed=SEED)
                payload['training_metadata'][field] = original
                torch.save(payload, self.reference)
        narrower = preflight_stencil_training(
            self.data, self.stable_settings, detector=DETECTOR,
            model_config={'hidden_sizes': [9]}, seed=SEED,
        )
        reference = torch.load(self.reference, weights_only=True, map_location='cpu')
        self.assertEqual(narrower['input_mean'], reference['state_dict']['input_mean'].tolist())
        self.assertEqual(narrower['input_scale'], reference['state_dict']['input_scale'].tolist())
        self.assertEqual(narrower['delta_scale_w'], reference['training_metadata']['delta_scale_w'])

    def test_insufficient_eligible_groups_has_explicit_error(self):
        with self.assertRaisesRegex(ValueError, 'Too few eligible'):
            grouped_batches(torch.tensor([5] * 2), 5, torch.Generator(), reference_row_count=15)
        with self.assertRaisesRegex(ValueError, 'no eligible'):
            preflight_stencil_training(self.data, {**self.stable_settings, 'cavity_length_m': 1e6},
                                       detector=DETECTOR, model_config=CONFIG, seed=SEED)

    def test_changed_hidden_width_survives_base_checkpoint_and_finetuning(self):
        model, payload = self._train(self.base, self.stable_settings,
                                     model_config={'hidden_sizes': [32, 32], 'feature_mode': 'rocs_v1'})
        self.assertEqual(model.config['hidden_sizes'], [32, 32])
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1317)
        write_stencils(self.root / 'round1.h5', [(-2700., 2700.)])
        updated, result = self._fine(1)
        self.assertEqual(updated.config['hidden_sizes'], [32, 32])
        self.assertEqual(updated.feature_mode, 'rocs_v1')
        for name in ('input_mean', 'input_scale'):
            torch.testing.assert_close(updated.state_dict()[name], model.state_dict()[name], rtol=0, atol=0)
        self.assertEqual(result['training_metadata']['delta_scale_w'], payload['training_metadata']['delta_scale_w'])

    def test_dropout_is_trained_saved_and_retained_during_finetuning(self):
        model, payload = self._train(self.base, self.stable_settings,
                                     model_config={'hidden_sizes': [64, 64], 'dropout_p': .1})
        self.assertEqual(model.dropout_p, .1)
        self.assertTrue(all(not module.training for module in model.hidden_dropout))
        write_stencils(self.root / 'round1.h5', [(-2700., 2700.)])
        updated, result = self._fine(1)
        self.assertEqual(updated.config['dropout_p'], .1)
        self.assertEqual(len(updated.hidden_dropout), 2)
        self.assertEqual(result['training_metadata']['delta_scale_w'], payload['training_metadata']['delta_scale_w'])
        for name in ('input_mean', 'input_scale'):
            torch.testing.assert_close(updated.state_dict()[name], model.state_dict()[name], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
