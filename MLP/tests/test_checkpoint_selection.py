"""Check checkpoint selection independently of training updates and PSO."""

import contextlib
import io
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import MLP.training as training
from MLP.checkpoint import load_checkpoint, save_checkpoint
from MLP.data import PowerDataset
from MLP.finetune import run_finetune
from MLP.tests.test_delta_training import DETECTOR, MODEL_CONFIG, SEED, write_designs


POWER_SELECTION = 'all_row_power_loss'
DELTA_SELECTION = 'nominal_delta_loss'


def smooth_l1(error, beta=1.):
    """Scalar reference formula, independent of the training loss helpers."""
    magnitude = abs(error)
    return .5 * error * error / beta if magnitude < beta else magnitude - .5 * beta


def reference_scores(predicted, target, config, scale):
    """Compute five-row scores directly from powers, including center emphasis."""
    def power_loss(prediction, label):
        error = math.log1p(prediction) - math.log1p(label)
        result = smooth_l1(error)
        if config['mode'] == 'center_focused':
            band = math.exp(-.5 * ((label - config['center_power']) / config['center_width']) ** 2)
            beta = math.log1p(config['center_error_scale'] / (1. + config['center_power']))
            result += config['center_weight'] * band * smooth_l1(error, beta)
        return result

    nominal = power_loss(predicted[0], target[0])
    delta = sum(smooth_l1(((prediction - predicted[0]) - (label - target[0])) / scale)
                for prediction, label in zip(predicted[1:], target[1:])) / 4.
    return {
        'validation_power_loss': sum(power_loss(prediction, label)
                                     for prediction, label in zip(predicted, target)) / 5.,
        'validation_nominal_loss': nominal,
        'validation_delta_loss': delta,
        'validation_nominal_delta_loss': nominal + config['delta_weight'] * delta,
    }


class LookupPower(torch.nn.Module):
    """An editable power table gives three precisely controlled candidate epochs."""

    def __init__(self, powers):
        super().__init__()
        self.log_power = torch.nn.Parameter(torch.tensor(powers, dtype=torch.float64).log1p())

    def forward(self, inputs):
        return self.log_power[inputs[:, 0].long()].unsqueeze(1)


class CheckpointSelectionTests(unittest.TestCase):
    def setUp(self):
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        cpu = patch.object(torch.cuda, 'is_available', return_value=False)
        cpu.start()
        self.addCleanup(cpu.stop)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def controlled_training(self, selection=None, batch_size=2):
        """Use identical optimizer trajectories under the two selection rules."""
        target = [100., 110., 90., 120., 80.]
        candidates = [
            [100., 111., 91., 121., 81.],  # Best individual powers, imperfect differences.
            [110., 120., 100., 130., 90.],  # Correct differences, modest nominal error.
            [120., 130., 110., 140., 100.],  # Later weights must not replace epoch two.
        ]
        overrides = {
            'n_epochs': 3, 'batch_size': batch_size, 'save_loss_interval': 1,
            'print_interval': 100,
            'loss': {
                'supervision': 'nominal_delta', 'delta_weight': 2.5,
                'center_power': 100., 'center_width': .01,
                'center_error_scale': .1, 'center_weight': 2.,
            },
        }
        if selection is not None:
            overrides['checkpoint_selection'] = selection
        params = training._training_params(overrides)
        model = LookupPower(target)
        inputs = torch.zeros((5, 4), dtype=torch.float64)
        inputs[:, 0] = torch.arange(5)
        targets = torch.tensor(target, dtype=torch.float64).log1p().unsqueeze(1)
        nominal = torch.zeros(5, dtype=torch.long)
        sizes = torch.full((5,), 5, dtype=torch.long)
        steps_per_epoch = math.ceil(5 / batch_size)
        gradients, saved = [], {}

        def optimizer_step(optimizer, *args, **kwargs):
            gradients.append(model.log_power.grad.detach().clone())
            if len(gradients) % steps_per_epoch == 0:
                epoch = len(gradients) // steps_per_epoch - 1
                with torch.no_grad():
                    model.log_power.copy_(torch.tensor(candidates[epoch], dtype=torch.float64).log1p())

        def capture_checkpoint(path, saved_model, detector, training_metadata=None):
            saved['state'] = {key: value.detach().clone() for key, value in saved_model.state_dict().items()}
            saved['metadata'] = training_metadata

        path = self.root / f'controlled_{selection}_{batch_size}.pt'
        with patch.object(torch.optim.AdamW, 'step', new=optimizer_step), \
                patch.object(training, 'save_checkpoint', side_effect=capture_checkpoint), \
                contextlib.redirect_stdout(io.StringIO()):
            training._fit_model(
                model, inputs, targets, torch.ones(5), inputs, targets,
                path, DETECTOR, params, {'validation_mode': 'held_out_designs'}, seed=SEED,
                train_nominal_indices=nominal, train_group_sizes=sizes,
                validation_nominal_indices=nominal, validation_group_sizes=sizes,
                delta_scale_w=2.,
            )
        expected = [reference_scores(powers, target, params['loss'], 2.) for powers in candidates]
        return saved, gradients, expected, candidates

    def test_each_rule_selects_its_score_without_changing_training_or_saved_weights(self):
        power, power_gradients, expected, candidates = self.controlled_training(POWER_SELECTION)
        delta, delta_gradients, _, _ = self.controlled_training(DELTA_SELECTION)
        self.assertEqual(len(power_gradients), 9)
        for first, second in zip(power_gradients, delta_gradients):
            torch.testing.assert_close(first, second, rtol=0, atol=0)

        for saved, selection, expected_epoch, score_key in (
                (power, POWER_SELECTION, 1, 'validation_power_loss'),
                (delta, DELTA_SELECTION, 2, 'validation_nominal_delta_loss')):
            with self.subTest(selection=selection):
                metadata = saved['metadata']
                self.assertEqual(metadata['checkpoint_selection'], selection)
                self.assertEqual(metadata['best_epoch'], expected_epoch)
                torch.testing.assert_close(
                    saved['state']['log_power'],
                    torch.tensor(candidates[expected_epoch - 1], dtype=torch.float64).log1p(),
                    rtol=0, atol=0,
                )
                self.assertAlmostEqual(metadata['best_selection_score'], expected[expected_epoch - 1][score_key], places=12)
                self.assertAlmostEqual(metadata['best_validation_loss'],
                                       expected[expected_epoch - 1]['validation_power_loss'], places=12)
                for rule, epoch, key in ((POWER_SELECTION, 1, 'validation_power_loss'),
                                         (DELTA_SELECTION, 2, 'validation_nominal_delta_loss')):
                    self.assertEqual(metadata['selection_rule_minima'][rule]['epoch'], epoch)
                    self.assertAlmostEqual(metadata['selection_rule_minima'][rule]['score'],
                                           expected[epoch - 1][key], places=12)
                for row, reference in zip(metadata['history'], expected):
                    self.assertAlmostEqual(row['selection_score'], reference[score_key], places=12)
                    self.assertAlmostEqual(row['validation_loss'], reference['validation_power_loss'], places=12)
                    for key, value in reference.items():
                        self.assertAlmostEqual(row[key], value, places=12)

        for first, second in zip(power['metadata']['history'], delta['metadata']['history']):
            self.assertEqual(first['training_loss'], second['training_loss'])
            self.assertEqual(first['training_nominal_loss'], second['training_nominal_loss'])
            self.assertEqual(first['training_delta_loss'], second['training_delta_loss'])

    def test_validation_reconstructs_nominal_references_across_batch_boundaries(self):
        split, _, _, _ = self.controlled_training(DELTA_SELECTION, batch_size=2)
        complete, _, _, _ = self.controlled_training(DELTA_SELECTION, batch_size=5)
        for split_row, complete_row in zip(split['metadata']['history'], complete['metadata']['history']):
            for key in ('validation_power_loss', 'validation_nominal_loss', 'validation_delta_loss',
                        'validation_nominal_delta_loss', 'selection_score'):
                self.assertAlmostEqual(split_row[key], complete_row[key], places=12)
        self.assertEqual(split['metadata']['best_epoch'], complete['metadata']['best_epoch'])

    def test_default_retains_power_selection_and_rejects_incompatible_settings(self):
        saved, _, expected, _ = self.controlled_training()
        self.assertEqual(saved['metadata']['checkpoint_selection'], POWER_SELECTION)
        self.assertEqual(saved['metadata']['best_epoch'], 1)
        self.assertAlmostEqual(saved['metadata']['best_selection_score'],
                               expected[0]['validation_power_loss'], places=12)
        with self.assertRaises(ValueError):
            training._training_params({'checkpoint_selection': 'unknown'})
        with self.assertRaises(ValueError):
            training._training_params({'checkpoint_selection': DELTA_SELECTION,
                                       'loss': {'supervision': 'row_power'}})

    def test_finetune_inherits_selector_and_keeps_scale_split_and_normalization(self):
        data_path = self.root / 'base_30.h5'
        _, validation = training.split_pair_indices(30, seed=SEED, group_size=5)
        # Failed Finesse designs (zero powers and q) must remain in the fixed
        # validation set, just as they did under run4's selection rule.
        write_designs(data_path, [1., 2., 3., 4., 5., 6.],
                      zero_groups=(validation[0] // 5,))
        for number in (1, 2, 3):
            write_designs(self.root / f'round{number}.h5', [100. * number],
                          nominal_power=1000. * number, offset=100. * number)
        base_path = self.root / 'base.pt'
        settings = {
            'n_epochs': 1, 'batch_size': 3, 'save_loss_interval': 1,
            'checkpoint_selection': DELTA_SELECTION,
            'loss': {'supervision': 'nominal_delta', 'delta_weight': 1.25},
        }
        with contextlib.redirect_stdout(io.StringIO()):
            training.train_base_power_predictor(
                data_path, base_path, hyperparams=settings,
                detector=DETECTOR, model_config=MODEL_CONFIG, seed=SEED,
            )
        base_model, base_payload = load_checkpoint(base_path, device='cpu')
        base = base_payload['training_metadata']
        dataset = PowerDataset(data_path, DETECTOR)
        self.assertEqual(int((dataset.y[base['validation_indices']] == 0).sum()), 5)
        for number, expected_selector in ((1, DELTA_SELECTION), (2, POWER_SELECTION), (3, POWER_SELECTION)):
            overrides = {'n_epochs': 1, 'batch_size': 3, 'save_loss_interval': 1}
            if number == 2:
                overrides['checkpoint_selection'] = POWER_SELECTION
            with contextlib.redirect_stdout(io.StringIO()):
                prefix = run_finetune(
                    self.root, base_path, str(self.root / 'selected_round{}'),
                    current_round=number, hyperparams=overrides,
                )
            model, payload = load_checkpoint(prefix + '.pt', device='cpu')
            metadata = payload['training_metadata']
            self.assertEqual(metadata['checkpoint_selection'], expected_selector)
            self.assertEqual(metadata['hyperparams']['checkpoint_selection'], expected_selector)
            self.assertEqual(metadata['delta_scale_w'], base['delta_scale_w'])
            self.assertEqual(metadata['loss_config'], base['loss_config'])
            self.assertEqual(metadata['train_indices'], base['train_indices'])
            self.assertEqual(metadata['validation_indices'], base['validation_indices'])
            self.assertEqual(metadata['validation_row_count'], len(base['validation_indices']))
            self.assertEqual(metadata['training_row_count'], len(base['train_indices']) + 5 * number)
            torch.testing.assert_close(model.input_mean, base_model.input_mean, rtol=0, atol=0)
            torch.testing.assert_close(model.input_scale, base_model.input_scale, rtol=0, atol=0)
            selected = metadata['validation_indices']
            with torch.no_grad():
                criterion = training.PowerPredictionLoss(metadata['loss_config'])
                predictions = torch.cat([model(dataset.x[selected[start:start + 3]])
                                         for start in range(0, len(selected), 3)])
                power_score = criterion(predictions, dataset.y[selected]).mean().item()
            self.assertAlmostEqual(metadata['best_validation_loss'], power_score, places=10)
            row = metadata['history'][0]
            score_key = ('validation_nominal_delta_loss'
                         if expected_selector == DELTA_SELECTION else 'validation_power_loss')
            self.assertEqual(metadata['best_selection_score'], row[score_key])
            predicted_power = predictions.double().expm1().flatten().tolist()
            target_power = dataset.y[selected].expm1().flatten().tolist()
            group_scores = [reference_scores(predicted_power[start:start + 5],
                                             target_power[start:start + 5],
                                             metadata['loss_config'], metadata['delta_scale_w'])
                            for start in range(0, len(selected), 5)]
            joint_score = sum(scores['validation_nominal_delta_loss'] for scores in group_scores) / len(group_scores)
            self.assertTrue(math.isclose(row['validation_nominal_delta_loss'], joint_score,
                                         rel_tol=1e-12, abs_tol=1e-10))

        # A run4-era checkpoint lacks the new selector: standalone fine-tuning
        # must preserve the historical power-only selection default.
        legacy_metadata = dict(base)
        legacy_metadata.pop('checkpoint_selection')
        legacy_metadata['hyperparams'] = dict(legacy_metadata['hyperparams'])
        legacy_metadata['hyperparams'].pop('checkpoint_selection')
        legacy_path = self.root / 'legacy.pt'
        save_checkpoint(legacy_path, base_model, DETECTOR, legacy_metadata)
        with contextlib.redirect_stdout(io.StringIO()):
            prefix = run_finetune(
                self.root, legacy_path, str(self.root / 'legacy_round{}'), current_round=1,
                hyperparams={'n_epochs': 1, 'batch_size': 3},
            )
        _, payload = load_checkpoint(prefix + '.pt', device='cpu')
        self.assertEqual(payload['training_metadata']['checkpoint_selection'], POWER_SELECTION)


if __name__ == '__main__':
    unittest.main()
