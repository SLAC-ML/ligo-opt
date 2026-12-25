"""Run8 startup, acquisition-before-Finesse, feedback and reporting lifecycle."""

from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from MLP.stencil.acquisition_run import ACQUISITION_SETTINGS, LocalSearchState, validate_driver
from MLP.stencil.checkpoint import save_checkpoint
from MLP.stencil.tests.test_dropout import make_model
from MLP.tests.test_run_selection import RUN_SOURCE, load_driver, write_initial_source
from utils.power_results import reconstruct_cost


DETECTOR = 'p_ITM_p2_i'
CANDIDATES = np.array([[-2650., 2780.], [-2600., 2850.]])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TwoCandidatePSO:
    """Exercise real acquisition inference without running an actual swarm."""

    def __init__(self, func, **kwargs):
        scores = func(CANDIDATES)
        best = int(np.argmin(scores))
        self.gbest_x = CANDIDATES[best].copy()
        self.gbest_y = np.array([scores[best]])

    def update_pbest(self):
        pass

    def update_gbest(self):
        pass

    def step(self):
        raise AssertionError('No actual PSO iterations are authorized by this test')


def toy_driver(root, *, checkpoint_round=3):
    driver = load_driver(root, 'MLP', variant='stencil', run_number=8)
    driver.TOTAL_ROUNDS, driver.DETECTOR = 40, DETECTOR
    driver.MODEL_DIR.mkdir(parents=True)
    path = driver.MODEL_DIR / f'toy_round{checkpoint_round}.pt'
    save_checkpoint(path, make_model(), DETECTOR, training_metadata={
        'current_round': checkpoint_round, 'stability_policy': 'all_five', 'cavity_length_m': 3994.47})
    state = LocalSearchState([-2700., 2800.], .002, [[-2700., 2800.]])
    return driver, path, state


def reference_factory(driver, events, *, nominal=500.):
    """Produce reference powers through the production recorder, without Finesse."""
    def factory(base_kat, port, **kwargs):
        events.append('finesse_factory')
        recorder = kwargs['evaluation_recorder']
        prefix = driver.DATA_DIR / 'acquisition' / 'round4_selected'
        # Recording must finish before even constructing the Finesse objective.
        assert prefix.with_suffix('.json').is_file()
        assert prefix.with_suffix('.npz').is_file()
        sidecar = json.loads(prefix.with_suffix('.json').read_text())
        assert sidecar['metadata']['evaluation_role'] == 'original_online_before_finesse_and_feedback_update'
        def objective(params):
            events.append('finesse_reference')
            cost = .5 / nominal
            powers = [[nominal]] * 3
            names = [[port]] * 3
            recorder.capture(params, cost, powers, powers, names, names,
                             tuple(abs(np.asarray(params)) * .0033), port, None, 'perturbed')
            return cost
        return objective
    return factory


class AcquisitionDriverTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def test_active_run8_settings_pass_validator_and_reserve_fourteen_models(self):
        loaded = runpy.run_path(str(RUN_SOURCE), run_name='acquisition_driver_settings_test')
        driver = loaded['_active_training_settings'].__globals__
        validate_driver(driver)
        base, finetune, config = driver['_active_training_settings']()
        self.assertEqual(config['input_size'], 2)
        self.assertEqual(config['hidden_sizes'], [64, 64])
        self.assertEqual(config['dropout_p'], .1)
        self.assertEqual(finetune['n_epochs'], 20)
        self.assertEqual(driver['FINETUNE_WEIGHT'], 100)
        self.assertEqual(driver['STENCIL_ACQUISITION_SETTINGS'], ACQUISITION_SETTINGS)
        models = driver['_reserved_evaluation_models']()
        self.assertEqual(len(models), 14)
        self.assertFalse(any('run5_' in label for label in models))
        self.assertIn('stencil_run7_final', models)
        self.assertIn('stencil_run8_final', models)
        with patch.dict(driver, {'STENCIL_ACQUISITION_SETTINGS': {**ACQUISITION_SETTINGS, 'samples': 2}}):
            with self.assertRaisesRegex(ValueError, 'acquisition settings'):
                validate_driver(driver)

    def test_startup_copies_labels_and_clones_run7_base_without_training_or_new_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, _ = write_initial_source(root)
            driver = load_driver(root, 'MLP', variant='stencil', run_number=8, reuse_source=str(source))
            old = root / 'MLP/stencil/data/run4'
            old.mkdir(parents=True)
            hashes = {}
            for name in ('initial_extra_train_85.h5', 'initial_extra_train_85_samples.csv'):
                path = old / name
                path.write_bytes(b'frozen-existing-reference-labels')
                hashes[str(path)] = digest(path)
            with (patch('MLP.stencil.acquisition_run.validate_driver'),
                  patch('MLP.stencil.acquisition_run.validate_sources', return_value={'source_files': hashes}),
                  patch('MLP.stencil.training.preflight_stencil_training', return_value={
                      'training_group_count': 80, 'validation_group_count': 15, 'optimizer_updates_per_epoch': 13}),
                  patch('MLP.stencil.acquisition_run.prepare_base_checkpoint') as clone,
                  patch('MLP.stencil.training.train_base_power_predictor') as train,
                  patch.object(driver, 'train_base_power_predictor') as train_gnn,
                  patch.object(driver, 'generate_initial_data') as generate,
                  patch('MLP.stencil.replenishment.simulate_training_extension') as extension,
                  patch('MLP.stencil.replenishment.simulate_reserved_test') as evaluation,
                  patch.object(driver, 'write_run_metadata') as metadata):
                driver._prepare_new_run()
            clone.assert_called_once_with(root / 'MLP/stencil/models/run7/base_500_stencil.pt',
                                          driver.BASE_CHECKPOINT_PATH, driver.DATA_DIR)
            train.assert_not_called(); train_gnn.assert_not_called()
            generate.assert_not_called(); extension.assert_not_called(); evaluation.assert_not_called()
            self.assertEqual(driver.BASE_DATA_PATH.read_bytes(), source.read_bytes())
            self.assertEqual(driver.SUPPLEMENTAL_TRAINING_PATH.read_bytes(), b'frozen-existing-reference-labels')
            self.assertFalse(driver.RESERVED_TEST_PATH.exists())
            self.assertEqual(metadata.call_args.kwargs['settings']['stencil']['acquisition'], ACQUISITION_SETTINGS)
            self.assertEqual(metadata.call_args.kwargs['paths']['acquisition_directory'], driver.DATA_DIR / 'acquisition')
            with self.assertRaises(FileExistsError):
                driver._prepare_new_run()

    def test_invalid_sources_stop_before_any_production_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, _ = write_initial_source(root)
            driver = load_driver(root, 'MLP', variant='stencil', run_number=8, reuse_source=str(source))
            with (patch('MLP.stencil.acquisition_run.validate_driver'),
                  patch('MLP.stencil.acquisition_run.validate_sources', side_effect=ValueError('frozen source changed')),
                  patch('MLP.stencil.acquisition_run.prepare_base_checkpoint') as clone):
                with self.assertRaisesRegex(ValueError, 'frozen source changed'):
                    driver._prepare_new_run()
            clone.assert_not_called()
            self.assertFalse(driver.DATA_DIR.exists())
            self.assertFalse(driver.MODEL_DIR.exists())

    def test_real_acquisition_records_before_finesse_and_updates_only_reference_incumbent(self):
        with tempfile.TemporaryDirectory() as directory:
            driver, checkpoint, state = toy_driver(Path(directory))
            events = []
            numpy_state, torch_state = np.random.get_state(), torch.get_rng_state().clone()
            with (patch.object(driver, 'SteppablePSO', TwoCandidatePSO),
                  patch.object(driver, 'tqdm', side_effect=lambda *args, **kwargs: nullcontext([])),
                  patch.object(driver, 'main_wrapper_PSO', side_effect=reference_factory(driver, events)),
                  patch('finesse.Model.run', side_effect=AssertionError('No optical simulation')),
                  patch('utils.calc.calc_cost', side_effect=AssertionError('No production CSV logging'))):
                result = driver._full_gnn_loop(4, DETECTOR, -4134., -1434., 1745., 4245.,
                    model_path=checkpoint, finetune_data_path=driver.DATA_DIR / 'round4.h5', search_state=state)
            params, nn_cost, reference_cost, surrogate, reference = result
            self.assertEqual(events, ['finesse_factory', 'finesse_reference'])
            self.assertEqual(reference_cost, .001)
            self.assertEqual(state.finesse_reference_cost, .001)
            np.testing.assert_array_equal(state.params, params)
            self.assertEqual(state.selection_round, 4)
            self.assertEqual(state.source, 'run8_finesse_feedback')
            self.assertEqual(reconstruct_cost(surrogate), nn_cost)
            self.assertEqual(reconstruct_cost(reference), reference_cost)
            acquisition = surrogate['acquisition']
            self.assertEqual(acquisition['kappa'], .25)
            self.assertGreater(acquisition['mc_cost_std'], 0.)
            self.assertAlmostEqual(acquisition['acquisition_score'], nn_cost - .25 * acquisition['mc_cost_std'])
            self.assertEqual(acquisition['checkpoint_round'], 3)
            self.assertEqual(acquisition['checkpoint_sha256'], digest(checkpoint))
            self.assertEqual(acquisition['mask_seed'], 271832)
            self.assertEqual(acquisition['incumbent_before']['finesse_reference_cost'], .002)
            self.assertEqual(acquisition['incumbent_after']['finesse_reference_cost'], .001)
            self.assertEqual(surrogate['uncertainty'], acquisition['selected_uncertainty'])
            np.testing.assert_array_equal(numpy_state[1], np.random.get_state()[1])
            self.assertEqual(numpy_state[2:], np.random.get_state()[2:])
            torch.testing.assert_close(torch_state, torch.get_rng_state(), rtol=0, atol=0)

    def test_sidecar_write_failure_prevents_finesse_objective_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            driver, checkpoint, state = toy_driver(Path(directory))
            with (patch.object(driver, 'SteppablePSO', TwoCandidatePSO),
                  patch.object(driver, 'tqdm', side_effect=lambda *args, **kwargs: nullcontext([])),
                  patch('MLP.stencil.acquisition.StencilAcquisition.save_selected', side_effect=OSError('sidecar write failed')),
                  patch.object(driver, 'main_wrapper_PSO') as finesse):
                with self.assertRaisesRegex(OSError, 'sidecar write failed'):
                    driver._full_acquisition_loop(4, DETECTOR, checkpoint, driver.DATA_DIR / 'round4.h5', state)
            finesse.assert_not_called()
            self.assertEqual(state.finesse_reference_cost, .002)
            self.assertEqual(len(state.history), 0)

    def test_wrong_round_or_detector_checkpoint_stops_before_search_and_finesse(self):
        for wrong in ('round', 'detector'):
            with self.subTest(wrong=wrong), tempfile.TemporaryDirectory() as directory:
                driver, checkpoint, state = toy_driver(Path(directory), checkpoint_round=2 if wrong == 'round' else 3)
                with (patch.object(driver, 'SteppablePSO') as swarm,
                      patch.object(driver, 'main_wrapper_PSO') as finesse):
                    with self.assertRaisesRegex(ValueError, 'preceding round|detector differs'):
                        driver._full_acquisition_loop(4, DETECTOR if wrong == 'round' else 'p_ETM_p1_i',
                                                     checkpoint, driver.DATA_DIR / 'round4.h5', state)
                swarm.assert_not_called(); finesse.assert_not_called()
                self.assertFalse((driver.DATA_DIR / 'acquisition').exists())

    def test_two_round_main_finetunes_after_worse_reference_and_chains_checkpoint_and_state(self):
        with tempfile.TemporaryDirectory() as directory:
            driver = load_driver(Path(directory), 'MLP', variant='stencil', run_number=8)
            state = LocalSearchState([-2700., 2800.], .01, [[-2700., 2800.]])
            events, producing_paths = [], []
            def prepare():
                driver.DATA_DIR.mkdir(parents=True)
                driver.MODEL_DIR.mkdir(parents=True)
                driver.BASE_CHECKPOINT_PATH.write_bytes(b'base-checkpoint')
            def select(loop_num, port, *bounds, model_path, finetune_data_path, search_state):
                events.append(f'search{loop_num}')
                producing_paths.append(model_path)
                self.assertIs(search_state, state)
                self.assertEqual(finetune_data_path, driver.DATA_DIR / f'round{loop_num}.h5')
                params = CANDIDATES[loop_num - 1]
                nn_cost = [.001, .1][loop_num - 1]
                reference_cost = [.02, .005][loop_num - 1]
                before = state.incumbent
                state.update_finesse(params, reference_cost, round_number=loop_num)
                details = {'round': loop_num, 'nn_predicted_cost': nn_cost,
                           'finesse_reference_cost': reference_cost, 'incumbent_before': before,
                           'incumbent_after': state.incumbent,
                           'best_finesse_reference_cost': state.finesse_reference_cost}
                powers = {'nominal': 100. + loop_num}
                return params, nn_cost, reference_cost, {'powers': powers, 'acquisition': details}, {'powers': powers.copy()}
            def finetune(**kwargs):
                round_number = kwargs['current_round']
                events.append(f'finetune{round_number}')
                self.assertEqual(kwargs['finetune_weight'], 100)
                self.assertEqual(kwargs['hyperparams']['n_epochs'], 20)
                path = Path(driver.CHECKPOINT_TEMPLATE.format(round_number))
                path.with_suffix('.pt').write_bytes(f'fine-tuned-{round_number}'.encode())
                return str(path)
            with (patch.object(driver, '_prepare_new_run', side_effect=prepare),
                  patch('MLP.stencil.acquisition_run.LocalSearchState.from_initial_data', return_value=state),
                  patch.object(driver, '_full_gnn_loop', side_effect=select),
                  patch('MLP.stencil.finetune.run_finetune', side_effect=finetune) as fitting,
                  patch.object(driver, 'tqdm', side_effect=lambda values, **kwargs: nullcontext(values))):
                result = driver.main()
            self.assertEqual(events, ['search1', 'finetune1', 'search2', 'finetune2'])
            self.assertEqual(fitting.call_count, 2)
            self.assertEqual(producing_paths, [driver.BASE_CHECKPOINT_PATH,
                Path(driver.CHECKPOINT_TEMPLATE.format(1) + '.pt')])
            self.assertEqual(result['costs_surrogate'], [.001, .1])
            self.assertEqual(result['costs_finesse'], [.02, .005])
            self.assertEqual(result['best_finesse_reference_design']['finesse_reference_cost'], .005)
            np.testing.assert_array_equal(result['best_finesse_reference_design']['params'], CANDIDATES[1])
            initial = json.loads((driver.DATA_DIR / 'acquisition/initial_state.json').read_text())
            first = json.loads((driver.DATA_DIR / 'acquisition/round1.json').read_text())
            second = json.loads((driver.DATA_DIR / 'acquisition/round2.json').read_text())
            self.assertEqual(initial['finesse_reference_cost'], .01)
            self.assertEqual(first['incumbent_after']['finesse_reference_cost'], .01)
            self.assertEqual(second['incumbent_after']['finesse_reference_cost'], .005)
            self.assertEqual(first['finetuned_checkpoint_sha256'], digest(Path(first['finetuned_checkpoint'])))
            self.assertEqual(second['finetuned_checkpoint_sha256'], digest(Path(second['finetuned_checkpoint'])))
            final_state = LocalSearchState.load(driver.DATA_DIR / 'acquisition_state.json')
            self.assertFalse(final_state.history[0]['improved'])
            self.assertTrue(final_state.history[1]['improved'])
            self.assertEqual(len(final_state.history), 2)
            self.assertEqual(result['acquisitions'], [first, second])
            self.assertEqual(result['costs_stencil'], result['costs_surrogate'])

    def test_postrun_report_hook_uses_completed_run8_data_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            driver = load_driver(Path(directory), 'MLP', variant='stencil', run_number=8)
            with patch('analysis.surrogate_diagnostics.build_stencil_run8_report.run_report', return_value='run8.html') as report:
                self.assertEqual(driver._finish_uncertainty_diagnostics(), 'run8.html')
            report.assert_called_once_with(driver.DATA_DIR)


if __name__ == '__main__':
    unittest.main()
