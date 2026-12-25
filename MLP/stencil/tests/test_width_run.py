"""Run6 dispatch, immutable reuse, and narrower preprocessing compatibility."""

import copy
import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

from MLP.stencil.model import DEFAULT_MODEL_CONFIG, build_stencil_predictor
from MLP.stencil.training import _reference_contract_matches
from MLP.stencil.width_run import RUN_CONTROLS, validate_driver, validate_sources
from MLP.tests.test_run_selection import RUN_SOURCE, load_driver, write_initial_source


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class WidthRunTests(unittest.TestCase):
    def test_run6_selects_two_input_32_model_and_preserves_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            loaded = load_driver(Path(directory), 'MLP', variant='stencil', run_number=6)
        driver = loaded.__dict__
        driver.update(RUN_CONTROLS)
        driver['INITIAL_DATA_REUSE_SOURCE'] = 'MLP/stencil/data/run4/base_500.h5'
        validate_driver(driver)
        config = driver['_active_training_settings']()[2]
        self.assertEqual(config['input_size'], 2)
        self.assertEqual(config['hidden_sizes'], [32, 32])
        self.assertEqual(config['feature_mode'], 'rocs_v1')
        self.assertEqual(sum(p.numel() for p in build_stencil_predictor(config).parameters()), 1317)
        self.assertEqual(DEFAULT_MODEL_CONFIG['hidden_sizes'], [64, 64])
        self.assertFalse(driver['STENCIL_BEAM_ENABLED'])
        self.assertEqual(driver['FINETUNE_WEIGHT'], 100)
        self.assertEqual(len(driver['_reserved_evaluation_models']()), 10)
        self.assertFalse(any('run5_' in name for name in driver['_reserved_evaluation_models']()))
        for field, changed in [('FINETUNE_WEIGHT', None), ('PSO_SEED', 5), ('INITIAL_DATA_SEED', 4)]:
            with self.subTest(field=field), patch.dict(driver, {field: changed}):
                with self.assertRaisesRegex(ValueError, field):
                    validate_driver(driver)

    def test_width_changes_allow_reference_preprocessing_but_semantic_changes_fail(self):
        model = build_stencil_predictor({'hidden_sizes': [32, 32]})
        reference = {'model_config': dict(DEFAULT_MODEL_CONFIG)}
        self.assertTrue(_reference_contract_matches(model, reference))
        for field, changed in [('input_size', 4), ('output_size', 6),
                               ('dtype', 'float32'), ('perturbation_fraction', .004)]:
            altered = copy.deepcopy(reference)
            altered['model_config'][field] = changed
            with self.subTest(field=field):
                self.assertFalse(_reference_contract_matches(model, altered))

    def test_prepared_manifest_is_required_and_rejects_source_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'MLP/stencil/experiments/run6/manifest.json'
            path.parent.mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                validate_sources(root)
            path.write_text(json.dumps({'source_files': {'training': 'pinned'}}))
            with patch('MLP.stencil.width_run.build_plan', return_value={'source_files': {'training': 'changed'}}):
                with self.assertRaisesRegex(ValueError, 'prepared manifest'):
                    validate_sources(root)

    def test_launch_reuses_training_labels_and_defers_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, _ = write_initial_source(root)
            driver = load_driver(root, 'MLP', variant='stencil', run_number=6, reuse_source=str(source))
            old = root / 'MLP/stencil/data/run4'
            old.mkdir(parents=True)
            hashes = {}
            for name in ('initial_extra_train_85.h5', 'initial_extra_train_85_samples.csv'):
                path = old / name
                path.write_bytes(b'existing-training-labels')
                hashes[str(path)] = digest(path)
            with (patch('MLP.stencil.width_run.validate_driver'),
                  patch('MLP.stencil.width_run.validate_sources', return_value={'source_files': hashes}),
                  patch('MLP.stencil.training.preflight_stencil_training', return_value={
                      'training_group_count': 80, 'validation_group_count': 15, 'optimizer_updates_per_epoch': 13}),
                  patch('MLP.stencil.training.train_base_power_predictor') as train,
                  patch.object(driver, 'generate_initial_data') as generate,
                  patch('MLP.stencil.replenishment.simulate_training_extension') as extend,
                  patch('MLP.stencil.replenishment.simulate_reserved_test') as evaluate,
                  patch.object(driver, 'write_run_metadata') as metadata):
                driver._prepare_new_run()
                with self.assertRaises(FileExistsError):
                    driver._prepare_new_run()
            generate.assert_not_called()
            extend.assert_not_called()
            evaluate.assert_not_called()
            train.assert_called_once()
            self.assertEqual(train.call_args.kwargs['model_config']['hidden_sizes'], [32, 32])
            self.assertEqual(driver.SUPPLEMENTAL_TRAINING_PATH.read_bytes(), b'existing-training-labels')
            self.assertEqual(metadata.call_args.kwargs['settings']['stencil']['input_names'], ['ITM_Rc', 'ETM_Rc'])
            self.assertFalse(driver.RESERVED_TEST_PATH.exists())

    def test_source_failure_creates_no_run_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, _ = write_initial_source(root)
            driver = load_driver(root, 'MLP', variant='stencil', run_number=6, reuse_source=str(source))
            with (patch('MLP.stencil.width_run.validate_driver'),
                  patch('MLP.stencil.width_run.validate_sources', side_effect=ValueError('source changed'))):
                with self.assertRaisesRegex(ValueError, 'source changed'):
                    driver._prepare_new_run()
            self.assertFalse(driver.DATA_DIR.exists())
            self.assertFalse(driver.MODEL_DIR.exists())

    def test_postrun_reuses_evaluation_labels_and_excludes_run5(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            driver = load_driver(root, 'MLP', variant='stencil', run_number=6)
            with self.assertRaisesRegex(RuntimeError, 'Save the completed'):
                driver._finish_reserved_evaluation()
            driver.DATA_DIR.mkdir(parents=True)
            (driver.DATA_DIR / 'final_result.pkl').write_bytes(b'completed')
            paths = driver._reserved_evaluation_models()
            for path in paths.values():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'model')
            expected = {label: digest(path) for label, path in paths.items() if 'run6_' not in label}
            (driver.DATA_DIR / 'metadata.json').write_text(json.dumps({
                'settings': {'stencil': {'replenishment': {'comparison_checkpoint_sha256': expected}}}}))
            old = root / 'MLP/stencil/data/run4'
            old.mkdir(parents=True)
            hashes = {}
            for name in ('evaluation_25.h5', 'evaluation_25_samples.csv'):
                path = old / name
                path.write_bytes(b'existing-evaluation-labels')
                hashes[str(path)] = digest(path)
            with (patch('MLP.stencil.replenishment.validate_manifest'),
                  patch('MLP.stencil.width_run.validate_sources', return_value={'source_files': hashes}),
                  patch('MLP.stencil.replenishment.simulate_reserved_test') as simulate,
                  patch('MLP.stencil.evaluation.evaluate_reserved_test') as evaluate):
                driver._finish_reserved_evaluation()
            simulate.assert_not_called()
            evaluate.assert_called_once()
            self.assertEqual(len(evaluate.call_args.args[1]), 10)
            self.assertFalse(any('run5_' in name for name in evaluate.call_args.args[1]))
            self.assertEqual(driver.RESERVED_TEST_PATH.read_bytes(), b'existing-evaluation-labels')


if __name__ == '__main__':
    unittest.main()
