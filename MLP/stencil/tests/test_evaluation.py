"""Reserved evaluation cannot alter fitting, selection, or power logs."""

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from MLP.stencil.checkpoint import save_checkpoint
from MLP.stencil.evaluation import (
    _assert_unseen, _checkpoint_data_paths, evaluate_reserved_test, objective_costs, summarize_predictions,
)
from MLP.stencil.model import build_stencil_predictor
from MLP.stencil.tests.test_stable_training import write_stencils


DETECTOR = 'p_ITM_p2_i'


class ReservedEvaluationTests(unittest.TestCase):
    def test_full_cost_uses_watt_differences_and_distinct_mirror_steps(self):
        powers = np.array([[200., 199., 198., 197., 196.]])
        cost = objective_costs(powers, [[2., 4.]])[0]
        self.assertAlmostEqual(cost, .5 / 200 + .5 * (1 / 2 + 2 / 2 + 3 / 4 + 4 / 4))
        np.testing.assert_allclose(objective_costs(np.repeat([[200.]], 5, axis=1), [[2., 4.]]), [.5 / 200])

    def test_negative_power_is_counted_and_rejected_by_objective(self):
        truth = [[10., 9., 9., 9., 9.]]
        predicted = [[10., -1., 9., 9., 9.]]
        metrics, _, costs = summarize_predictions(truth, predicted, [[1., 1.]], [True])
        self.assertEqual(metrics['negative_reconstructed_power_count'], 1)
        self.assertEqual(metrics['predicted_invalid_cost_on_true_finite_count'], 1)
        self.assertEqual(metrics['power_metric_design_count'], 1)
        self.assertTrue(np.isposinf(costs[0]))
        self.assertIsNone(metrics['full_cost_mae'])

    def test_trace_rejection_never_scores_zero_placeholders_as_predictions(self):
        truth = np.zeros((1, 5))
        metrics, _, _ = summarize_predictions(truth, truth, [[1., 1.]], [False])
        self.assertEqual(metrics['native_trace_rejected_design_count'], 1)
        self.assertEqual(metrics['power_metric_design_count'], 0)
        self.assertIsNone(metrics['power_mae_w'])
        self.assertIsNone(metrics['delta_mae_w'])

    def test_zero_response_baseline_uses_identical_accepted_true_labels(self):
        truth = [[10., 9., 8., 7., 6.]]
        metrics, _, _ = summarize_predictions(truth, [[10.] * 5], [[1., 1.]], [True])
        self.assertEqual(metrics['delta_mae_w'], 2.5)
        self.assertEqual(metrics['zero_response_delta_mae_w'], 2.5)
        self.assertEqual(metrics['delta_to_zero_response_ratio'], 1.)
        self.assertEqual(metrics['correct_response_sign_count'], 0)

    def test_reserved_geometry_overlap_is_detected_before_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'base.h5'
            write_stencils(path, [(-2600., 2700.)])
            with self.assertRaisesRegex(ValueError, 'overlaps'):
                _assert_unseen([[-2600., 2700.]], [path], DETECTOR, .0033)

    def test_end_to_end_comparison_reads_frozen_models_and_keeps_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            test_path = root / 'evaluation_25.h5'
            geometries = [(-2600. - 10 * i, 2700. + 10 * i) for i in range(5)]
            write_stencils(test_path, geometries)
            manifest = root / 'manifest.json'
            manifest.write_text('{}\n')
            checkpoint = root / 'models/run4/base.pt'
            base = root / 'data/run4/base_5.h5'
            base.parent.mkdir(parents=True)
            write_stencils(base, [(-3000., 2800.)])
            save_checkpoint(checkpoint, build_stencil_predictor({'hidden_sizes': [8, 8]}), DETECTOR,
                            {'base_data_filename': base.name, 'current_round': 0})
            before = {p: p.read_bytes() for p in (test_path, manifest, checkpoint, base)}
            predictor = SimpleNamespace(
                detector=DETECTOR, perturbation_fraction=.0033,
                predict_stencil_batch=lambda params, kat: [SimpleNamespace(
                    powers=(200. + i, 200.4 + i, 199.8 + i, 200.8 + i, 199.6 + i),
                    valid_flags=(True,) * 5) for i in range(len(params))],
            )
            with (patch('MLP.stencil.replenishment.validate_manifest', return_value={'designs': []}),
                  patch('MLP.stencil.replenishment.validate_generated_dataset', return_value={'valid': True}),
                  patch('MLP.stencil.evaluation.StencilPowerPredictor', return_value=predictor)):
                result = evaluate_reserved_test(test_path, {'run4_base': checkpoint}, root / 'evaluation', manifest_path=manifest)
            summary = json.loads(result.read_text())
            self.assertEqual(summary['design_count'], 5)
            self.assertEqual(summary['power_label_count'], 25)
            self.assertAlmostEqual(summary['metrics'][0]['power_mae_w'], 0., places=12)
            self.assertEqual(summary['metrics'][0]['predicted_invalid_cost_on_true_finite_count'], 0)
            self.assertTrue(summary['source_artifacts_unchanged'])
            for path, content in before.items():
                self.assertEqual(path.read_bytes(), content)
            with self.assertRaises(FileExistsError):
                evaluate_reserved_test(test_path, {'run4_base': checkpoint}, root / 'evaluation', manifest_path=manifest)

    def test_changed_historical_labels_are_rejected_from_saved_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / 'data/run1/base_5.h5'
            base.parent.mkdir(parents=True)
            write_stencils(base, [(-2600., 2700.)])
            with self.assertRaisesRegex(ValueError, 'provenance changed'):
                _checkpoint_data_paths(root / 'models/run1/base.pt', {
                    'base_data_filename': base.name, 'current_round': 0,
                    'base_data_sha256': '0' * 64,
                })


if __name__ == '__main__':
    unittest.main()
