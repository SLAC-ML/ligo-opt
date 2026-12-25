"""Run7 lifecycle keeps PSO deterministic and records uncertainty before labels."""

from contextlib import nullcontext
import ast
import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from MLP.stencil.checkpoint import save_checkpoint
from MLP.stencil.dropout_diagnostics import coverage_metrics
from MLP.stencil.dropout_run import MC_SETTINGS, record_selected_uncertainty, validate_driver
from MLP.stencil.evaluation import objective_costs
from MLP.stencil.predictor import StencilPowerPredictor
from MLP.tests.test_run_selection import RUN_SOURCE, load_driver, write_initial_source
from MLP.stencil.tests.test_dropout import make_model


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DropoutRunTests(unittest.TestCase):
    def test_run7_configuration_and_historical_default_are_isolated(self):
        tree = ast.parse(RUN_SOURCE.read_text())
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'RUN_NUMBER' for t in node.targets):
                node.value = ast.Constant(7)
        loaded = {'__file__': str(RUN_SOURCE), '__name__': 'dropout_unit_check'}
        exec(compile(ast.fix_missing_locations(tree), str(RUN_SOURCE), 'exec'), loaded)
        driver = loaded['_active_training_settings'].__globals__
        validate_driver(driver)
        config = driver['_active_training_settings']()[2]
        self.assertEqual(config['hidden_sizes'], [64, 64])
        self.assertEqual(config['input_size'], 2)
        self.assertEqual(config['dropout_p'], .1)
        self.assertEqual(driver['FINETUNE_WEIGHT'], 100)
        self.assertEqual(driver['STENCIL_MC_SETTINGS']['online_samples'], 64)
        self.assertEqual(driver['STENCIL_MC_SETTINGS']['diagnostic_samples'], 256)
        self.assertEqual(len(driver['_reserved_evaluation_models']()), 12)
        self.assertFalse(any('run5_' in name for name in driver['_reserved_evaluation_models']()))
        with patch.dict(driver, {'STENCIL_MC_SETTINGS': {**MC_SETTINGS, 'online_samples': 2}}):
            with self.assertRaisesRegex(ValueError, 'uncertainty settings'):
                validate_driver(driver)

    def test_launch_copies_exact_training_extension_without_generating_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, _ = write_initial_source(root)
            driver = load_driver(root, 'MLP', variant='stencil', run_number=7, reuse_source=str(source))
            old = root / 'MLP/stencil/data/run4'
            old.mkdir(parents=True)
            hashes = {}
            for name in ('initial_extra_train_85.h5', 'initial_extra_train_85_samples.csv'):
                path = old / name
                path.write_bytes(b'existing-labels')
                hashes[str(path)] = digest(path)
            with (patch('MLP.stencil.dropout_run.validate_driver'),
                  patch('MLP.stencil.dropout_run.validate_sources', return_value={'source_files': hashes}),
                  patch('MLP.stencil.training.preflight_stencil_training', return_value={
                      'training_group_count': 80, 'validation_group_count': 15, 'optimizer_updates_per_epoch': 13}),
                  patch('MLP.stencil.training.train_base_power_predictor') as train,
                  patch.object(driver, 'generate_initial_data') as generate,
                  patch('MLP.stencil.replenishment.simulate_training_extension') as extend,
                  patch('MLP.stencil.replenishment.simulate_reserved_test') as evaluation,
                  patch.object(driver, 'write_run_metadata') as metadata):
                driver._prepare_new_run()
                with self.assertRaises(FileExistsError):
                    driver._prepare_new_run()
            generate.assert_not_called(); extend.assert_not_called(); evaluation.assert_not_called()
            train.assert_called_once()
            self.assertEqual(train.call_args.kwargs['model_config']['dropout_p'], .1)
            saved = metadata.call_args.kwargs
            self.assertEqual(saved['settings']['stencil']['uncertainty'], MC_SETTINGS)
            self.assertEqual(saved['paths']['online_uncertainty_directory'], driver.DATA_DIR / 'uncertainty')
            self.assertEqual(driver.SUPPLEMENTAL_TRAINING_PATH.read_bytes(), b'existing-labels')
            self.assertFalse(driver.RESERVED_TEST_PATH.exists())

    def test_source_failure_stops_before_production_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, _ = write_initial_source(root)
            driver = load_driver(root, 'MLP', variant='stencil', run_number=7, reuse_source=str(source))
            with (patch('MLP.stencil.dropout_run.validate_driver'),
                  patch('MLP.stencil.dropout_run.validate_sources', side_effect=ValueError('source changed'))):
                with self.assertRaisesRegex(ValueError, 'source changed'):
                    driver._prepare_new_run()
            self.assertFalse(driver.DATA_DIR.exists())
            self.assertFalse(driver.MODEL_DIR.exists())

    def test_selected_uncertainty_precedes_finesse_and_write_failure_stops_it(self):
        for failure in (False, True):
            with self.subTest(write_failure=failure), tempfile.TemporaryDirectory() as directory:
                driver = load_driver(Path(directory), 'MLP', variant='stencil', run_number=7)
                events = []
                finesse_cost = Mock(side_effect=lambda params: events.append('finesse') or .2)
                record = {'cost': .1, 'powers': {'nominal': 280.}}
                finesse_recorder = Mock(); finesse_recorder.verified_record.return_value = record
                recorder = Mock(); recorder.verified_record.return_value = record
                swarm = Mock(gbest_x=np.array([-2700., 2800.]), gbest_y=np.array([.1]))
                def uncertainty(*args):
                    events.append('uncertainty')
                    if failure:
                        raise OSError('artifact write failed')
                    return {'summary_path': 'round1.json'}
                with (patch.object(driver, 'main_wrapper_PSO', side_effect=[finesse_cost, Mock()]),
                      patch.object(driver, 'PowerEvaluationRecorder', side_effect=[finesse_recorder, recorder]),
                      patch.object(driver, 'SteppablePSO', return_value=swarm),
                      patch.object(driver, 'tqdm', side_effect=lambda values, **kwargs: nullcontext([])),
                      patch('MLP.stencil.dropout_run.record_selected_uncertainty', side_effect=uncertainty) as log):
                    if failure:
                        with self.assertRaisesRegex(OSError, 'artifact write failed'):
                            driver._full_gnn_loop(1, driver.DETECTOR, -4000., -1000., 1700., 4300., model_path=driver.BASE_CHECKPOINT_PATH)
                        finesse_cost.assert_not_called()
                    else:
                        result = driver._full_gnn_loop(1, driver.DETECTOR, -4000., -1000., 1700., 4300., model_path=driver.BASE_CHECKPOINT_PATH)
                        self.assertEqual(events, ['uncertainty', 'finesse'])
                        self.assertEqual(result[3]['uncertainty']['summary_path'], 'round1.json')
                        self.assertEqual(log.call_args.args[-1], 1)

    def test_online_artifact_uses_producing_checkpoint_and_preserves_rng(self):
        from utils.finesse_base import gnn_base_kat
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = make_model()
            path = root / 'base.pt'
            save_checkpoint(path, model, 'p_ITM_p2_i', training_metadata={
                'current_round': 0, 'stability_policy': 'all_five', 'cavity_length_m': 3994.47})
            predictor = StencilPowerPredictor(path, device='cpu')
            rocs = np.array([[-2700., 2800.]])
            prediction = predictor.predict_stencil_batch(rocs, gnn_base_kat)[0]
            record = {'powers': dict(zip(('nominal', 'ITM_plus', 'ITM_minus', 'ETM_plus', 'ETM_minus'), prediction.powers)),
                      'cost': float(objective_costs(np.asarray([prediction.powers]), abs(rocs)*.0033)[0])}
            state = torch.get_rng_state().clone()
            with (patch('finesse.Model.run', side_effect=AssertionError('Power solve forbidden')),
                  patch('utils.calc.calc_cost', side_effect=AssertionError('Cost logging forbidden'))):
                reference = record_selected_uncertainty(path, rocs[0], record, root / 'uncertainty', 1)
            torch.testing.assert_close(state, torch.get_rng_state(), rtol=0, atol=0)
            saved = json.loads(Path(reference['summary_path']).read_text())
            self.assertEqual(saved['n_samples'], 64)
            self.assertEqual(saved['seed'], 271829)
            self.assertEqual(saved['metadata']['checkpoint_round'], 0)
            self.assertEqual(saved['metadata']['selection_round'], 1)
            with np.load(reference['samples_path'], allow_pickle=False) as raw:
                self.assertEqual(raw['power_samples'].shape, (64, 1, 5))
            with self.assertRaisesRegex(ValueError, 'checkpoint that selected'):
                record_selected_uncertainty(path, rocs[0], record, root / 'bad', 2)
            with self.assertRaisesRegex(ValueError, 'PSO cost'):
                record_selected_uncertainty(path, rocs[0], {**record, 'cost': record['cost']+1}, root / 'bad', 1)
            self.assertFalse((root / 'bad').exists())

    def test_interval_coverage_exposes_unavailable_draws_and_counts_them_as_misses(self):
        samples = np.array([[1., 1., np.inf], [2., 2., 3.], [3., 3., 4.]])
        metrics = coverage_metrics(np.array([2., 2., 2.]), samples)
        self.assertEqual(metrics['finite_truth_count'], 3)
        self.assertEqual(metrics['available_interval_count'], 2)
        self.assertEqual(metrics['unavailable_interval_count'], 1)
        self.assertEqual(metrics['covered_count'], 2)
        self.assertAlmostEqual(metrics['coverage_including_unavailable_as_miss'], 2/3)
        self.assertEqual(metrics['coverage_on_available_intervals'], 1.)

    def test_postrun_diagnostics_are_separate_from_saved_optimization(self):
        with tempfile.TemporaryDirectory() as directory:
            driver = load_driver(Path(directory), 'MLP', variant='stencil', run_number=7)
            with patch('MLP.stencil.dropout_diagnostics.run_diagnostics', return_value='report.html') as diagnostics:
                self.assertEqual(driver._finish_uncertainty_diagnostics(), 'report.html')
            diagnostics.assert_called_once_with(driver.DATA_DIR)


if __name__ == '__main__':
    unittest.main()
