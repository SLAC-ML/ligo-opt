"""Run8 contracts separate Finesse incumbents from NN acquisition scores."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from MLP.stencil.acquisition_run import (
    ACQUISITION_SETTINGS, MODEL_CONFIG, LocalSearchState, build_plan,
    kappa_for_round, prepare_base_checkpoint, validate_driver, validate_sources,
)
from MLP.stencil.checkpoint import save_checkpoint
from MLP.stencil.data import StencilDataset
from MLP.stencil.evaluation import objective_costs
from MLP.stencil.features import sha256
from MLP.stencil.model import build_stencil_predictor
from MLP.stencil.tests.test_stable_training import write_stencils
from MLP.stencil.width_run import BASE_TRAINING, FINETUNE_TRAINING, RUN_CONTROLS


def make_source(root):
    source_data = root / 'old_data'
    source_data.mkdir()
    base = source_data / 'base_15.h5'
    extra = source_data / 'initial_extra_train_5.h5'
    write_stencils(base, [(-3000., 3000.), (-2850., 2850.), (-2700., 2700.)])
    write_stencils(extra, [(-3100., 3100.)])
    path = root / 'source_base.pt'
    metadata = {
        'current_round': 0, 'base_data_filename': base.name,
        'base_data_sha256': sha256(base),
        'train_group_indices': [0, 2], 'validation_group_indices': [1],
        'eligible_train_group_indices': [0, 2], 'eligible_validation_group_indices': [1],
        'excluded_train_group_indices': [], 'excluded_validation_group_indices': [],
        'supplemental_training_data': str(extra), 'supplemental_training_sha256': sha256(extra),
        'supplemental_training_group_count': 1,
        'supplemental_training_group_ids': [f'{extra}:design_0'],
        'hyperparams': {'supplemental_training_data': str(extra)},
        'reference_checkpoint': 'frozen_run2_reference',
        'reference_checkpoint_sha256': 'frozen_hash',
        'supplemental_manifest_path': 'frozen_run4_manifest',
        'delta_scale_w': .892519708813148,
    }
    save_checkpoint(path, build_stencil_predictor(MODEL_CONFIG), RUN_CONTROLS['DETECTOR'],
                    training_metadata=metadata)
    return path, base, extra


class AcquisitionRunTests(unittest.TestCase):
    def test_kappa_schedule_has_ten_exploration_and_thirty_improvement_rounds(self):
        values = [kappa_for_round(n) for n in range(1, 41)]
        self.assertEqual(values[:8], [0., 0., 0., .25] * 2)
        self.assertEqual(values.count(.25), 10)
        self.assertEqual(values.count(0.), 30)
        for bad in (0, 41, True, 1.0, '1'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                kappa_for_round(bad)

    def test_base_clone_preserves_every_tensor_and_relocates_local_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, base, extra = make_source(root)
            source_hash = sha256(source)
            target_data = root / 'run8_data'
            target_data.mkdir()
            shutil.copy2(base, target_data / base.name)
            shutil.copy2(extra, target_data / extra.name)
            destination = root / 'run8_models/base.pt'
            cpu_rng = torch.get_rng_state().clone()
            self.assertEqual(prepare_base_checkpoint(source, destination, target_data), str(destination))
            self.assertEqual(sha256(source), source_hash)
            torch.testing.assert_close(cpu_rng, torch.get_rng_state(), rtol=0, atol=0)
            before = torch.load(source, map_location='cpu', weights_only=True)
            after = torch.load(destination, map_location='cpu', weights_only=True)
            self.assertEqual(before['model_config'], after['model_config'])
            for name, value in before['state_dict'].items():
                torch.testing.assert_close(value, after['state_dict'][name], rtol=0, atol=0)
            metadata = after['training_metadata']
            self.assertEqual(metadata['current_round'], 0)
            self.assertEqual(metadata['supplemental_training_data'], str(target_data / extra.name))
            self.assertEqual(metadata['hyperparams']['supplemental_training_data'], str(target_data / extra.name))
            self.assertEqual(metadata['supplemental_training_group_ids'], [f'{target_data / extra.name}:design_0'])
            self.assertEqual(metadata['eligible_train_group_ids'],
                             [f'{target_data / base.name}:design_0', f'{target_data / base.name}:design_2'])
            self.assertEqual(metadata['reference_checkpoint'], 'frozen_run2_reference')
            self.assertEqual(metadata['supplemental_manifest_path'], 'frozen_run4_manifest')
            self.assertEqual(metadata['run8_base_initialization']['source_checkpoint_sha256'], source_hash)
            with self.assertRaises(FileExistsError):
                prepare_base_checkpoint(source, destination, target_data)

    def test_base_clone_rejects_changed_data_or_feedback_before_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, base, extra = make_source(root)
            destination = root / 'run8_models/base.pt'
            target_data = root / 'run8_data'
            target_data.mkdir()
            shutil.copy2(base, target_data / base.name)
            (target_data / extra.name).write_bytes(b'wrong data')
            with self.assertRaisesRegex(ValueError, 'local data'):
                prepare_base_checkpoint(source, destination, target_data)
            self.assertFalse(destination.parent.exists())
            payload = torch.load(source, map_location='cpu', weights_only=True)
            payload['training_metadata']['current_round'] = 40
            torch.save(payload, source)
            with self.assertRaisesRegex(ValueError, 'base checkpoint without feedback'):
                prepare_base_checkpoint(source, destination, target_data)
            self.assertFalse(destination.parent.exists())

    def test_initial_incumbent_uses_only_eligible_training_and_supplemental_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, base, extra = make_source(root)
            # The validation design is absent from visited coordinates as well as
            # incumbent candidates; neither evaluation nor old feedback is read.
            (base.parent / 'evaluation_25.h5').write_bytes(b'do not read')
            (base.parent / 'round1.h5').write_bytes(b'do not read')
            state = LocalSearchState.from_initial_data(base.parent, source)
            expected_params = np.array([[-3000., 3000.], [-2700., 2700.], [-3100., 3100.]])
            np.testing.assert_array_equal(state.evaluated_params, expected_params)
            initial, supplemental = StencilDataset(base), StencilDataset(extra)
            expected_costs = objective_costs(
                torch.stack([initial.row_powers[0], initial.row_powers[2], supplemental.row_powers[0]]).numpy(),
                torch.stack([initial.step_sizes[0], initial.step_sizes[2], supplemental.step_sizes[0]]).numpy())
            best = int(np.argmin(expected_costs))
            np.testing.assert_array_equal(state.params, expected_params[best])
            self.assertEqual(state.finesse_reference_cost, expected_costs[best])
            self.assertFalse(state.is_duplicate([-2850., 2850.]))
            self.assertEqual(state.selection_round, 0)

    def test_initial_incumbent_rejects_validation_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            source, base, _ = make_source(Path(directory))
            payload = torch.load(source, map_location='cpu', weights_only=True)
            payload['training_metadata']['eligible_train_group_indices'] = [0, 1]
            torch.save(payload, source)
            with self.assertRaisesRegex(ValueError, 'excluding validation'):
                LocalSearchState.from_initial_data(base.parent, source)

    def test_only_better_finesse_cost_moves_center_but_all_feedback_is_excluded(self):
        state = LocalSearchState([-2700., 2800.], .2, [[-2700., 2800.]])
        lower, upper = state.bounds()
        np.testing.assert_array_equal(lower, [-2970., 2550.])
        np.testing.assert_array_equal(upper, [-2430., 3050.])
        self.assertFalse(state.update_finesse([-2690., 2810.], .3, 1))
        self.assertTrue(state.is_duplicate([-2690., 2810.]))
        np.testing.assert_array_equal(state.params, [-2700., 2800.])
        self.assertTrue(state.update_finesse([-2600., 2900.], .1, 2))
        self.assertEqual(state.incumbent['finesse_reference_cost'], .1)
        self.assertEqual(state.incumbent['source'], 'run8_finesse_feedback')
        self.assertEqual(state.incumbent['selection_round'], 2)
        np.testing.assert_array_equal(state.bounds()[0], [-2870., 2650.])
        self.assertFalse(state.update_finesse([-2500., 3000.], np.inf, 3))
        self.assertIsNone(state.history[-1]['finesse_reference_cost'])
        self.assertTrue(state.is_duplicate([-2500., 3000.]))
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            state.update_finesse([-2500., 3000.], .001, 4)
        self.assertEqual(state.finesse_reference_cost, .1)

    def test_bounds_clip_to_global_limits_and_duplicates_use_absolute_meter_tolerance(self):
        state = LocalSearchState([-1500., 4200.], .1, [[-1500., 4200.]])
        np.testing.assert_array_equal(state.bounds()[1], [-1434., 4245.])
        np.testing.assert_array_equal(state.duplicate_mask([[-1499.95, 4199.95], [-1499.8, 4200.]]),
                                      [True, False])
        with self.assertRaisesRegex(ValueError, 'global'):
            state.update_finesse([-1000., 4200.], .001, 1)

    def test_state_round_trip_keeps_duplicate_exclusions_and_history(self):
        state = LocalSearchState([-2700., 2800.], .2, [[-2700., 2800.]])
        state.update_finesse([-2690., 2810.], .1)
        state.update_finesse([-2680., 2820.], np.inf)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'round2.json'
            state.save(path)
            self.assertEqual(LocalSearchState.load(path).to_dict(), state.to_dict())
            with self.assertRaises(FileExistsError):
                state.save(path)
            self.assertIsNone(json.loads(path.read_text())['history'][-1]['finesse_reference_cost'])

    def test_driver_checks_frozen_settings_and_physical_cost(self):
        root = Path('/scratch/example')
        extra = root / 'MLP/stencil/data/run8/initial_extra_train_85.h5'
        common = {'reference_checkpoint': str(root / 'MLP/stencil/models/run2/base_500_stencil.pt'),
                  'supplemental_training_data': str(extra)}
        driver = {**deepcopy(RUN_CONTROLS),
                  'SURROGATE_TYPE': 'MLP', 'MLP_VARIANT': 'stencil', 'RUN_NUMBER': 8,
                  'STENCIL_ACQUISITION_ENABLED': True, 'STENCIL_WIDTH_ENABLED': False,
                  'STENCIL_DROPOUT_ENABLED': False, 'STENCIL_BEAM_ENABLED': False,
                  'STENCIL_REPLENISHMENT_ENABLED': False,
                  'STENCIL_ACQUISITION_SETTINGS': deepcopy(ACQUISITION_SETTINGS),
                  'REPO_ROOT': root, 'SUPPLEMENTAL_TRAINING_PATH': extra,
                  'INITIAL_DATA_REUSE_SOURCE': 'MLP/stencil/data/run4/base_500.h5',
                  'STENCIL_REPLENISHMENT_MANIFEST': root / 'MLP/stencil/experiments/run4/manifest.json',
                  '_active_training_settings': lambda: ({**BASE_TRAINING, **common},
                                                       {**FINETUNE_TRAINING, **common}, MODEL_CONFIG),
                  'perturbation': SimpleNamespace(roc_perturbation_percent=.0033),
                  'PSOoptimizer': SimpleNamespace(EVALUATION_MODE='perturbed'),
                  'calc': SimpleNamespace(COST_MODE='full', FULL_POWER_WEIGHT=.5, FULL_PERTURBATION_WEIGHT=.5)}
        validate_driver(driver)
        driver['STENCIL_ACQUISITION_SETTINGS']['samples'] = 2
        with self.assertRaisesRegex(ValueError, 'acquisition settings'):
            validate_driver(driver)
        driver['STENCIL_ACQUISITION_SETTINGS'] = deepcopy(ACQUISITION_SETTINGS)
        driver['calc'].COST_MODE = 'power'
        with self.assertRaisesRegex(ValueError, 'physical objective'):
            validate_driver(driver)

    def test_source_validation_rejects_prepared_manifest_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'MLP/stencil/experiments/run8/manifest.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({'prepared': True}))
            with patch('MLP.stencil.acquisition_run.build_plan', return_value={'prepared': True}):
                self.assertEqual(validate_sources(root), {'prepared': True})
            with patch('MLP.stencil.acquisition_run.build_plan', return_value={'prepared': False}):
                with self.assertRaisesRegex(ValueError, 'prepared manifest'):
                    validate_sources(root)


if __name__ == '__main__':
    unittest.main()
