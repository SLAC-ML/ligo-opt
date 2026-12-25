"""Exercise real driver routing while replacing expensive experiment work."""

from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import ast

from MLP.tests.test_run_selection import RUN_SOURCE, load_driver, write_initial_source


class StencilRunTests(unittest.TestCase):
    def test_run4_keeps_all_five_stable_domain_only_for_stencil(self):
        tree = ast.parse(RUN_SOURCE.read_text(), filename=str(RUN_SOURCE))
        constants = {
            target.id: statement.value
            for statement in tree.body if isinstance(statement, ast.Assign)
            for target in statement.targets if isinstance(target, ast.Name)
        }
        self.assertEqual(ast.literal_eval(constants['RUN_NUMBER']), 8)
        self.assertEqual(ast.literal_eval(constants['MLP_VARIANT']), 'stencil')
        with tempfile.TemporaryDirectory() as directory:
            driver = load_driver(Path(directory), 'MLP', variant='stencil', run_number=3)
        base, finetune, _ = driver._active_training_settings()
        self.assertIs(base, driver.STENCIL_BASE_TRAINING_PARAMS)
        self.assertIs(finetune, driver.STENCIL_FINETUNE_PARAMS)
        for stencil, pointwise in ((base, driver.MLP_BASE_TRAINING_PARAMS),
                                    (finetune, driver.MLP_FINETUNE_PARAMS)):
            self.assertEqual(stencil['delta_scale_multiplier'], 0.1)
            self.assertEqual(stencil['stability_policy'], 'all_five')
            self.assertEqual(stencil['cavity_length_m'], 3994.47)
            self.assertEqual(Path(stencil['reference_checkpoint']),
                             Path(directory) / 'MLP/stencil/models/run2/base_500_stencil.pt')
            self.assertEqual({key: value for key, value in stencil.items()
                              if key not in {'delta_scale_multiplier', 'stability_policy',
                                             'cavity_length_m', 'reference_checkpoint'}}, pointwise)
            self.assertEqual(stencil['loss']['delta_weight'], 10.0)
            self.assertEqual(stencil['loss']['delta_scale_floor_w'], 1.0)
        for settings in (driver.MLP_LOSS_CONFIG, driver.MLP_BASE_TRAINING_PARAMS,
                         driver.MLP_FINETUNE_PARAMS, driver.GNN_BASE_TRAINING_PARAMS,
                         driver.GNN_FINETUNE_PARAMS):
            self.assertNotIn('delta_scale_multiplier', settings)
            self.assertNotIn('stability_policy', settings)

    def test_fresh_run_copies_labels_and_dispatches_to_stencil(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, manifest = write_initial_source(root)
            driver = load_driver(root, 'MLP', variant='stencil', run_number=3,
                                 reuse_source=str(source))
            self.assertEqual(driver.DATA_DIR, root / 'MLP/stencil/data/run3')
            self.assertEqual(driver.MODEL_DIR, root / 'MLP/stencil/models/run3')
            self.assertEqual(driver.BASE_CHECKPOINT_PATH.name, 'base_15_stencil.pt')
            with (
                patch.object(driver, 'generate_initial_data') as generate,
                patch.object(driver, 'write_run_metadata') as metadata,
                patch('MLP.stencil.training.train_base_power_predictor') as stencil,
                patch('MLP.stencil.training.preflight_stencil_training',
                      return_value={'eligible_train_groups': 2}, create=True) as preflight,
                patch('MLP.training.train_base_power_predictor') as pointwise,
            ):
                driver._prepare_new_run()
            generate.assert_not_called()
            pointwise.assert_not_called()
            stencil.assert_called_once()
            self.assertEqual(stencil.call_args.kwargs['hyperparams'],
                             driver.STENCIL_BASE_TRAINING_PARAMS)
            self.assertEqual(stencil.call_args.kwargs['hyperparams']['delta_scale_multiplier'], 0.1)
            preflight.assert_called_once_with(
                dataset_path=source.resolve(), hyperparams=driver.STENCIL_BASE_TRAINING_PARAMS,
                detector=driver.DETECTOR, model_config=driver._active_training_settings()[2],
                seed=driver.INITIAL_DATA_SEED,
            )
            self.assertEqual(driver.BASE_DATA_PATH.read_bytes(), source.read_bytes())
            self.assertEqual(driver.BASE_DATA_PATH.with_name('initial_samples.csv').read_bytes(),
                             manifest.read_bytes())
            settings = metadata.call_args.kwargs['settings']
            self.assertEqual(settings['surrogate_variant'], 'stencil')
            self.assertEqual(settings['stencil']['dtype'], 'float64')
            self.assertEqual(settings['stencil']['input_names'], ['ITM_Rc', 'ETM_Rc'])
            self.assertEqual(settings['stencil']['stability_policy'], 'all_five')
            self.assertEqual(settings['stencil']['eligibility_preflight'],
                             {'eligible_train_groups': 2})
            self.assertEqual(settings['objective']['stability_policy'], 'all_five')
            self.assertEqual(settings['pso']['round_seeds'], [1730, 1731])
            self.assertEqual(settings['training']['base']['loss']['delta_weight'], 10.)
            for stage in ('base', 'finetune'):
                self.assertEqual(settings['training'][stage]['delta_scale_multiplier'], 0.1)
                self.assertNotIn('delta_scale_multiplier', settings['training'][stage]['loss'])
            with self.assertRaises(FileExistsError):
                driver._prepare_new_run()

    def test_reference_preflight_failure_creates_no_run_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, _ = write_initial_source(root)
            driver = load_driver(root, 'MLP', variant='stencil', run_number=3,
                                 reuse_source=str(source))
            with (
                patch('MLP.stencil.training.preflight_stencil_training',
                      side_effect=ValueError('reference source hash mismatch'), create=True),
                patch.object(driver, 'write_run_metadata') as metadata,
                patch('MLP.stencil.training.train_base_power_predictor') as train,
                self.assertRaisesRegex(ValueError, 'reference source hash mismatch'),
            ):
                driver._prepare_new_run()
            metadata.assert_not_called()
            train.assert_not_called()
            self.assertFalse(driver.DATA_DIR.exists())
            self.assertFalse(driver.MODEL_DIR.exists())

    def test_inconsistent_stage_policy_fails_before_output_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, _ = write_initial_source(root)
            driver = load_driver(root, 'MLP', variant='stencil', run_number=3,
                                 reuse_source=str(source))
            driver.STENCIL_FINETUNE_PARAMS = {
                **driver.STENCIL_FINETUNE_PARAMS, 'stability_policy': 'legacy',
            }
            with self.assertRaisesRegex(ValueError, 'matching base and fine-tuning stability_policy'):
                driver._prepare_new_run()
            self.assertFalse(driver.DATA_DIR.exists())
            self.assertFalse(driver.MODEL_DIR.exists())

    def test_search_forwards_stencil_only_to_surrogate(self):
        with tempfile.TemporaryDirectory() as directory:
            driver = load_driver(Path(directory), 'MLP', variant='stencil', run_number=3)
            finesse_cost = Mock(return_value=3.)
            predicted_cost = Mock()
            swarm = Mock(gbest_x=[-1934., 2245.], gbest_y=2.)
            recorder = Mock()
            recorder.verified_record.return_value = {'powers': {'nominal': 1.}}
            with (
                patch.object(driver, 'main_wrapper_PSO', side_effect=[finesse_cost, predicted_cost]) as wrappers,
                patch.object(driver, 'SteppablePSO', return_value=swarm),
                patch.object(driver, 'PowerEvaluationRecorder', return_value=recorder),
                patch.object(driver, 'tqdm', side_effect=lambda values, **kwargs: nullcontext([])),
            ):
                driver._full_gnn_loop(1, driver.DETECTOR, -4000., -1000., 1700., 4300.,
                                      model_path=driver.BASE_CHECKPOINT_PATH)
            self.assertNotIn('surrogate_variant', wrappers.call_args_list[0].kwargs)
            self.assertEqual(wrappers.call_args_list[1].kwargs['surrogate_variant'], 'stencil')
            for call in wrappers.call_args_list:
                self.assertEqual(call.kwargs['stability_policy'], 'all_five')
                self.assertEqual(call.kwargs['cavity_length_m'], 3994.47)
            finesse_cost.assert_called_once_with(swarm.gbest_x)

    def test_search_with_no_finite_winner_does_not_start_finesse(self):
        for best in (float('inf'), float('nan')):
            with self.subTest(best=best), tempfile.TemporaryDirectory() as directory:
                driver = load_driver(Path(directory), 'MLP', variant='stencil', run_number=3)
                finesse_cost, predicted_cost, recorder = Mock(), Mock(), Mock()
                swarm = Mock(gbest_x=[-1934., 2245.], gbest_y=best)
                with (
                    patch.object(driver, 'main_wrapper_PSO',
                                 side_effect=[finesse_cost, predicted_cost]),
                    patch.object(driver, 'SteppablePSO', return_value=swarm),
                    patch.object(driver, 'PowerEvaluationRecorder', return_value=recorder),
                    patch.object(driver, 'tqdm', side_effect=lambda values, **kwargs: nullcontext([])),
                    self.assertRaisesRegex(RuntimeError, 'no finite-cost candidate'),
                ):
                    driver._full_gnn_loop(1, driver.DETECTOR, -4000., -1000., 1700., 4300.,
                                          model_path=driver.BASE_CHECKPOINT_PATH)
                finesse_cost.assert_not_called()
                recorder.verified_record.assert_not_called()

    def test_main_chains_stencil_checkpoints_and_labels_results(self):
        with tempfile.TemporaryDirectory() as directory:
            driver = load_driver(Path(directory), 'MLP', variant='stencil', run_number=3)
            driver.MODEL_DIR.mkdir(parents=True)

            def search(number, *args, model_path, **kwargs):
                record = {'powers': {'nominal': float(number)}, 'model_path': str(model_path)}
                return [-1934., 2245.], .1, .2, record, record

            def finetune(**kwargs):
                prefix = driver.CHECKPOINT_TEMPLATE.format(kwargs['current_round'])
                Path(prefix + '.pt').touch()
                return prefix

            with (
                patch.object(driver, '_prepare_new_run'),
                patch.object(driver, '_full_gnn_loop', side_effect=search) as searches,
                patch('MLP.stencil.finetune.run_finetune', side_effect=finetune) as tune,
                patch('MLP.finetune.run_finetune') as scalar_tune,
                patch.object(driver, 'tqdm', side_effect=lambda values, **kwargs: nullcontext(values)),
            ):
                result = driver.main()
            scalar_tune.assert_not_called()
            self.assertEqual(tune.call_count, 2)
            for call in tune.call_args_list:
                self.assertEqual(call.kwargs['hyperparams'], driver.STENCIL_FINETUNE_PARAMS)
                self.assertEqual(call.kwargs['hyperparams']['delta_scale_multiplier'], 0.1)
            self.assertEqual(searches.call_args_list[0].kwargs['model_path'], driver.BASE_CHECKPOINT_PATH)
            self.assertEqual(searches.call_args_list[1].kwargs['model_path'],
                             Path(driver.CHECKPOINT_TEMPLATE.format(1) + '.pt'))
            self.assertEqual(result['surrogate_variant'], 'stencil')
            for name in ('costs', 'powers', 'evaluations'):
                self.assertIs(result[name + '_stencil'], result[name + '_surrogate'])
                self.assertIs(result[name + '_mlp'], result[name + '_surrogate'])

    def test_unknown_variant_fails_before_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            driver = load_driver(Path(directory), 'MLP', variant='unknown')
            with self.assertRaisesRegex(ValueError, 'MLP_VARIANT'):
                driver._prepare_new_run()
            self.assertFalse(driver.DATA_DIR.exists())
            self.assertFalse(driver.MODEL_DIR.exists())

    @staticmethod
    def _run4_fixture(root):
        source, _ = write_initial_source(root)
        driver = load_driver(root, 'MLP', variant='stencil', run_number=4,
                             reuse_source=str(source))
        driver.STENCIL_REPLENISHMENT_MANIFEST.parent.mkdir(parents=True)
        driver.STENCIL_REPLENISHMENT_MANIFEST.write_text('{}\n')
        for label, path in driver._reserved_evaluation_models().items():
            if not label.startswith('stencil_run4_'):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(label.encode())
        manifest = {'training_design_count': 17, 'evaluation_design_count': 5,
                    'base_data_path': str(source), 'sampling_seed': 10402}
        return driver, manifest

    def test_run4_generates_only_training_labels_before_fitting(self):
        with tempfile.TemporaryDirectory() as directory:
            driver, manifest = self._run4_fixture(Path(directory))
            events = []

            def preflight(**kwargs):
                extra = kwargs['hyperparams'].get('supplemental_training_data')
                events.append('preflight80' if extra else 'preflight63')
                if extra:
                    self.assertTrue(Path(extra).is_file())
                return {'training_group_count': 80 if extra else 63,
                        'validation_group_count': 15, 'optimizer_updates_per_epoch': 13}

            def simulate(path, output):
                events.append('training_labels')
                Path(output).write_bytes(b'synthetic-extra-training')
                return Path(output)

            with (
                patch('MLP.stencil.replenishment.validate_manifest', return_value=manifest),
                patch('MLP.stencil.replenishment.simulate_training_extension', side_effect=simulate) as generate,
                patch('MLP.stencil.replenishment.simulate_reserved_test') as test_labels,
                patch('MLP.stencil.training.preflight_stencil_training', side_effect=preflight),
                patch('MLP.stencil.training.train_base_power_predictor',
                      side_effect=lambda **kwargs: events.append('fit')) as train,
                patch.object(driver, 'write_run_metadata') as metadata,
                patch.object(driver, 'generate_initial_data') as old_generation,
            ):
                driver._prepare_new_run()
            self.assertEqual(events, ['preflight63', 'training_labels', 'preflight80', 'fit'])
            self.assertEqual(driver.FINETUNE_WEIGHT, 100)
            self.assertEqual(driver.STENCIL_BASE_TRAINING_PARAMS['supplemental_training_data'],
                             str(driver.SUPPLEMENTAL_TRAINING_PATH))
            self.assertEqual(driver.STENCIL_FINETUNE_PARAMS['supplemental_training_data'],
                             str(driver.SUPPLEMENTAL_TRAINING_PATH))
            generate.assert_called_once_with(driver.STENCIL_REPLENISHMENT_MANIFEST,
                                             driver.SUPPLEMENTAL_TRAINING_PATH)
            test_labels.assert_not_called()
            old_generation.assert_not_called()
            train.assert_called_once()
            self.assertFalse(driver.RESERVED_TEST_PATH.exists())
            saved = metadata.call_args.kwargs
            self.assertEqual(saved['settings']['stencil']['eligibility_preflight']['training_group_count'], 80)
            self.assertEqual(saved['paths']['reserved_evaluation_data'], driver.RESERVED_TEST_PATH)
            self.assertEqual(saved['settings']['training']['finetune_weight_mode'], 'explicit')

    def test_run4_manifest_failure_creates_no_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            driver, _ = self._run4_fixture(Path(directory))
            with (
                patch('MLP.stencil.replenishment.validate_manifest',
                      side_effect=ValueError('manifest geometry changed')),
                patch('MLP.stencil.replenishment.simulate_training_extension') as generate,
                self.assertRaisesRegex(ValueError, 'manifest geometry changed'),
            ):
                driver._prepare_new_run()
            generate.assert_not_called()
            self.assertFalse(driver.DATA_DIR.exists())
            self.assertFalse(driver.MODEL_DIR.exists())

    def test_run4_reserved_labels_wait_for_saved_result_and_selected_models(self):
        with tempfile.TemporaryDirectory() as directory:
            driver, manifest = self._run4_fixture(Path(directory))
            events = []
            with (
                patch('MLP.stencil.replenishment.validate_manifest', return_value=manifest),
                patch('MLP.stencil.replenishment.simulate_reserved_test') as test_labels,
                patch('MLP.stencil.evaluation.evaluate_reserved_test') as evaluate,
                self.assertRaisesRegex(RuntimeError, 'Save the completed'),
            ):
                driver._finish_reserved_evaluation()
            test_labels.assert_not_called()
            evaluate.assert_not_called()
            driver.DATA_DIR.mkdir(parents=True)
            (driver.DATA_DIR / 'final_result.pkl').write_bytes(b'saved-completed-result')
            with (
                patch('MLP.stencil.replenishment.validate_manifest', return_value=manifest),
                patch('MLP.stencil.replenishment.simulate_reserved_test') as test_labels,
                patch('MLP.stencil.evaluation.evaluate_reserved_test') as evaluate,
                self.assertRaisesRegex(FileNotFoundError, 'all selected comparison checkpoints'),
            ):
                driver._finish_reserved_evaluation()
            test_labels.assert_not_called()
            evaluate.assert_not_called()
            for path in driver._reserved_evaluation_models().values():
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    path.write_bytes(b'selected-checkpoint')
            hashes = {label: driver._sha256_file(path)
                      for label, path in driver._reserved_evaluation_models().items()
                      if not label.startswith('stencil_run4_')}
            (driver.DATA_DIR / 'metadata.json').write_text(json.dumps({
                'settings': {'stencil': {'replenishment': {'comparison_checkpoint_sha256': hashes}}},
            }))
            with (
                patch('MLP.stencil.replenishment.validate_manifest', return_value=manifest),
                patch('MLP.stencil.replenishment.simulate_reserved_test',
                      side_effect=lambda *args: events.append('test_labels')),
                patch('MLP.stencil.evaluation.evaluate_reserved_test',
                      side_effect=lambda *args, **kwargs: events.append('evaluate')) as evaluate,
            ):
                driver._finish_reserved_evaluation()
            self.assertEqual(events, ['test_labels', 'evaluate'])
            evaluate.assert_called_once_with(
                driver.RESERVED_TEST_PATH, driver._reserved_evaluation_models(),
                driver.RESERVED_EVALUATION_DIR, manifest_path=driver.STENCIL_REPLENISHMENT_MANIFEST,
            )
            historical = driver._reserved_evaluation_models()['stencil_run1_base']
            historical.write_bytes(b'changed-historical-model')
            with (
                patch('MLP.stencil.replenishment.validate_manifest', return_value=manifest),
                patch('MLP.stencil.replenishment.simulate_reserved_test') as test_labels,
                patch('MLP.stencil.evaluation.evaluate_reserved_test') as evaluate,
                self.assertRaisesRegex(RuntimeError, 'historical comparison checkpoint changed'),
            ):
                driver._finish_reserved_evaluation()
            test_labels.assert_not_called()
            evaluate.assert_not_called()


if __name__ == '__main__':
    unittest.main()
