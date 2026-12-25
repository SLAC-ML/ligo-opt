"""Training extensions preserve the original selection and preprocessing contract."""

import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import torch

from MLP.stencil.checkpoint import load_checkpoint
from MLP.stencil.data import StencilDataset
from MLP.stencil.finetune import run_finetune
from MLP.stencil.losses import GroupedStencilLoss
from MLP.stencil.model import build_stencil_predictor
from MLP.stencil.training import (
    _file_sha256, preflight_stencil_training, train_base_power_predictor,
)
from utils.training_groups import split_design_indices
from test_stable_training import CONFIG, DETECTOR, SEED, write_stencils


class SupplementalTrainingTests(unittest.TestCase):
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
        self.extra = self.root / 'initial_extra_train_10.h5'
        self.manifest_path = self.root / 'manifest.json'
        self.reference = self.root / 'reference.pt'
        self.base = self.root / 'base.pt'
        self.settings = {
            'n_epochs': 2, 'batch_size': 10, 'save_loss_interval': 1,
            'print_interval': 100, 'delta_scale_multiplier': .1,
        }
        rows, validation = split_design_indices(50, seed=SEED, group_size=5)
        self.train_indices = [index // 5 for index in rows[::5]]
        self.validation_indices = [index // 5 for index in validation[::5]]
        geometries = [(-2600. - 20 * index, 2600. + 20 * index) for index in range(10)]
        for index in self.train_indices[:2] + self.validation_indices[:1]:
            geometries[index] = (-1500., 2000.)
        write_stencils(self.data, geometries)
        self._train(self.reference, self.settings)
        self.extra_geometries = [(-3100., 2800.), (-3300., 2900.)]
        write_stencils(self.extra, self.extra_geometries, zero_groups=(1,))
        self.manifest = {'designs': [
            {'role': 'training', 'itm_roc_m': i, 'etm_roc_m': e}
            for i, e in self.extra_geometries
        ] + [{'role': 'evaluation', 'itm_roc_m': -3500., 'etm_roc_m': 3000.}]}
        self.manifest_path.write_text(json.dumps(self.manifest))
        with h5py.File(self.extra, 'a') as handle:
            handle.attrs['supplementation_role'] = 'training'
            handle.attrs['replenishment_manifest_path'] = str(self.manifest_path)
            handle.attrs['replenishment_manifest_sha256'] = _file_sha256(self.manifest_path)
            handle.attrs['original_base_data_sha256'] = _file_sha256(self.data)
        # Geometry/role validation below is real; the independent manifest
        # module tests own its source-manifest schema and sampling checks.
        self.manifest_validation = patch(
            'MLP.stencil.replenishment.validate_manifest', return_value=self.manifest,
        )
        self.manifest_validation.start()
        self.addCleanup(self.manifest_validation.stop)
        self.stable = {
            **self.settings, 'stability_policy': 'all_five',
            'reference_checkpoint': str(self.reference),
            'supplemental_training_data': str(self.extra),
        }

    def _train(self, checkpoint, params):
        with contextlib.redirect_stdout(io.StringIO()):
            train_base_power_predictor(self.data, checkpoint, params, detector=DETECTOR,
                                       model_config=CONFIG, seed=SEED)
        return load_checkpoint(checkpoint, device='cpu')

    def _preflight(self, params=None):
        return preflight_stencil_training(self.data, self.stable if params is None else params,
                                         detector=DETECTOR, model_config=CONFIG, seed=SEED)

    def _fine(self, number, params=None):
        with contextlib.redirect_stdout(io.StringIO()):
            path = run_finetune(self.root, self.base, str(self.root / 'round{}_model'),
                                current_round=number,
                                hyperparams=self.settings if params is None else params)
        return load_checkpoint(path + '.pt', device='cpu')

    def test_extension_fills_training_only_without_refitting_preprocessing(self):
        state = torch.random.get_rng_state().clone()
        out = self._preflight()
        torch.testing.assert_close(state, torch.random.get_rng_state(), rtol=0, atol=0)
        _, reference = load_checkpoint(self.reference, device='cpu')
        self.assertEqual(out['eligible_base_train_group_count'], 6)
        self.assertEqual(out['training_group_count'], 8)
        self.assertEqual(out['training_row_count'], 40)
        self.assertEqual(out['validation_group_count'], 1)
        self.assertEqual(out['supplemental_training_group_count'], 2)
        self.assertEqual(out['reference_training_row_count'], 40)
        self.assertEqual(out['optimizer_updates_per_epoch'], 4)
        self.assertEqual(out['input_mean'], reference['state_dict']['input_mean'].tolist())
        self.assertEqual(out['input_scale'], reference['state_dict']['input_scale'].tolist())
        self.assertEqual(out['delta_scale_w'], reference['training_metadata']['delta_scale_w'])
        self.assertEqual(out['supplemental_training_sha256'], _file_sha256(self.extra))

    def test_fit_receives_extension_but_not_test_and_still_starts_fresh(self):
        import MLP.stencil.training as training
        torch.manual_seed(SEED)
        fresh = build_stencil_predictor(CONFIG)
        original = StencilDataset([self.data], detector=DETECTOR)
        extra = StencilDataset([self.extra], detector=DETECTOR)
        eligible = self._preflight()['eligible_train_group_indices']
        eligible_validation = self._preflight()['eligible_validation_group_indices']

        def inspect(model, train, weights, validation, *args, **kwargs):
            torch.testing.assert_close(train['x'], torch.cat((original.x[eligible], extra.x)), rtol=0, atol=0)
            torch.testing.assert_close(validation['x'], original.x[eligible_validation], rtol=0, atol=0)
            self.assertTrue(torch.equal(weights, torch.ones(8, dtype=torch.float64)))
            self.assertEqual(kwargs['reference_row_count'], 40)
            for (_, actual), (_, expected) in zip(model.named_parameters(), fresh.named_parameters()):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            return self.base

        with patch.object(training, '_fit_model', side_effect=inspect) as fit:
            training.train_base_power_predictor(self.data, self.base, self.stable,
                                                detector=DETECTOR, model_config=CONFIG, seed=SEED)
        self.assertEqual(fit.call_count, 1)
        self.assertFalse(self.base.exists())

    def test_checkpoint_selection_uses_original_eligible_holdout_only(self):
        model, payload = self._train(self.base, self.stable)
        metadata = payload['training_metadata']
        original = StencilDataset([self.data], detector=DETECTOR)
        validation = metadata['eligible_validation_group_indices']
        with torch.no_grad():
            criterion = GroupedStencilLoss(metadata['loss_config'], metadata['delta_scale_w'])
            score = criterion(model(original.x[validation]), original.y[validation],
                              original.deltas[validation], original.delta_mask[validation]).mean().item()
        self.assertAlmostEqual(metadata['best_selection_score'], score, places=12)
        self.assertEqual(metadata['base_data_count'], 50)
        self.assertEqual(metadata['training_group_count'], 8)
        self.assertEqual(metadata['validation_group_count'], 1)
        self.assertEqual(metadata['train_group_indices'], self.train_indices)
        self.assertEqual(metadata['validation_group_indices'], self.validation_indices)

    def test_two_round_replay_keeps_extension_weight_one_and_original_budgets(self):
        model, base = self._train(self.base, self.stable)
        write_stencils(self.root / 'round1.h5', [(-3700., 3100.)])
        write_stencils(self.root / 'round2.h5', [(-3600., 3200.)])
        for number in (1, 2):
            current, payload = self._fine(number)
            metadata = payload['training_metadata']
            self.assertEqual(metadata['training_group_count'], 8 + number)
            self.assertEqual(metadata['validation_group_count'], 1)
            self.assertEqual(metadata['reference_training_row_count'], 40 + number * 5)
            self.assertEqual(metadata['newest_round_weight'], 10.)
            self.assertEqual(metadata['optimizer_updates_per_epoch'], math.ceil((40 + number * 5) / 10))
            self.assertEqual(metadata['supplemental_training_sha256'], _file_sha256(self.extra))
            self.assertEqual(metadata['supplemental_training_group_count'], 2)
            self.assertEqual(metadata['delta_scale_w'], base['training_metadata']['delta_scale_w'])
            torch.testing.assert_close(current.input_mean, model.input_mean, rtol=0, atol=0)

    def test_supplemental_or_manifest_mutation_rejected_before_fitting(self):
        self._train(self.base, self.stable)
        write_stencils(self.root / 'round1.h5', [(-3700., 3100.)])
        with h5py.File(self.extra, 'a') as handle:
            handle.attrs['unrelated_mutation'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'Supplemental training provenance'):
            self._fine(1)
        self.assertFalse((self.root / 'round1_model.pt').exists())
        self.manifest_path.write_text(self.manifest_path.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'manifest'):
            self._preflight()

    def test_explicit_path_change_cannot_disable_extension_during_finetune(self):
        self._train(self.base, self.stable)
        write_stencils(self.root / 'round1.h5', [(-3700., 3100.)])
        with self.assertRaisesRegex(ValueError, 'supplemental_training_data'):
            self._fine(1, {'supplemental_training_data': None})

    def test_reserved_evaluation_role_is_rejected_before_dataset_loading(self):
        with h5py.File(self.extra, 'a') as handle:
            handle.attrs['supplementation_role'] = 'evaluation'
        with self.assertRaisesRegex(ValueError, 'evaluation labels'):
            self._preflight()

    def test_geometry_overlap_or_manifest_role_mismatch_is_rejected(self):
        for coordinates in ([(-2600., 2600.), (-3300., 2900.)],
                            [(-3500., 3000.), (-3300., 2900.)]):
            with self.subTest(coordinates=coordinates):
                write_stencils(self.extra, coordinates)
                self.manifest['designs'][:2] = [
                    {'role': 'training', 'itm_roc_m': i, 'etm_roc_m': e} for i, e in coordinates
                ]
                with h5py.File(self.extra, 'a') as handle:
                    handle.attrs['supplementation_role'] = 'training'
                    handle.attrs['replenishment_manifest_path'] = str(self.manifest_path)
                    handle.attrs['replenishment_manifest_sha256'] = _file_sha256(self.manifest_path)
                    handle.attrs['original_base_data_sha256'] = _file_sha256(self.data)
                with self.assertRaisesRegex(ValueError, 'overlaps'):
                    self._preflight()


if __name__ == '__main__':
    unittest.main()
