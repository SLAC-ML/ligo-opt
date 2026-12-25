"""End-to-end post-run diagnostic/report smoke check on temporary toy labels."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from MLP.stencil.checkpoint import save_checkpoint
from MLP.stencil.dropout_diagnostics import run_diagnostics
from MLP.stencil.dropout_run import MC_SETTINGS, record_selected_uncertainty
from MLP.stencil.evaluation import objective_costs
from MLP.stencil.features import sha256
from MLP.stencil.predictor import StencilPowerPredictor
from MLP.stencil.tests.test_dropout import make_model
from MLP.stencil.tests.test_stable_training import write_stencils


class DropoutDiagnosticsTests(unittest.TestCase):
    def test_postrun_draws_calibration_maps_and_standalone_html_without_power_solves(self):
        from utils.finesse_base import gnn_base_kat
        from utils import calc
        prior_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, prior_threads)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, models = root / 'data', root / 'models'
            data.mkdir(); models.mkdir()
            with self.assertRaisesRegex(ValueError, 'completed run'):
                run_diagnostics(data)
            write_stencils(data / 'base_500.h5', [(-2600.-20*i, 2600.+20*i) for i in range(5)])
            write_stencils(data / 'initial_extra_train_85.h5', [(-2800., 3000.), (-2900., 3100.)])
            write_stencils(data / 'evaluation_25.h5', [(-3000., 3200.)])
            base_path = models / 'base_500_stencil.pt'
            template = str(models / 'stencil_predictor_finetuned_round{}.pt')
            model = make_model()
            for number in range(41):
                save_checkpoint(base_path if number == 0 else template.format(number), model, 'p_ITM_p2_i', training_metadata={
                    'current_round': number, 'stability_policy': 'all_five', 'cavity_length_m': 3994.47,
                    'eligible_train_group_indices': [0, 1, 2], 'eligible_validation_group_indices': [3, 4],
                })
            predictor = StencilPowerPredictor(base_path, device='cpu')
            rocs = np.array([[-2700., 2800.]])
            deterministic = predictor.predict_stencil_batch(rocs, gnn_base_kat)[0]
            record = {'powers': dict(zip(('nominal', 'ITM_plus', 'ITM_minus', 'ETM_plus', 'ETM_minus'), deterministic.powers)),
                      'cost': float(objective_costs(np.asarray([deterministic.powers]), abs(rocs)*.0033)[0])}
            with patch('finesse.Model.run', side_effect=AssertionError('No new Finesse labels')):
                for number in range(1, 41):
                    producing = base_path if number == 1 else Path(template.format(number-1))
                    record_selected_uncertainty(producing, rocs[0], record, data / 'uncertainty', number)
            (data / 'final_result.pkl').write_bytes(b'temporary test completion marker')
            (data / 'evaluation').mkdir()
            (data / 'evaluation/summary.json').write_text('{}')
            (data / 'metadata.json').write_text(json.dumps({
                'settings': {'stencil': {'uncertainty': MC_SETTINGS}},
                'files': {'base_checkpoint': str(base_path), 'finetune_checkpoint_template': template},
            }))
            grid = root / 'grid.npz'
            np.savez(grid, ITM_ROC_List=np.array([-2800., -2600.]), ETM_ROC_List=np.array([2800., 3000.]),
                     cost_grid=np.array([[.0025, .0026], [.0027, .0028]]), completed_grid=np.ones((2, 2), dtype=bool),
                     pd_name='p_ITM_p2_i', cost_settings=json.dumps({
                         'cost_mode': 'full', 'full_power_weight': .5, 'full_perturbation_weight': .5,
                         'roc_perturbation_percent': .0033}))
            plan = {'diagnostic_grid': {'path': str(grid), 'sha256': sha256(grid), 'true_labels': 'total_cost_only'}}
            with (patch('MLP.stencil.dropout_diagnostics.validate_sources', return_value=plan),
                  patch('finesse.Model.run', side_effect=AssertionError('Power solve forbidden')),
                  patch.object(calc, 'calc_cost', side_effect=AssertionError('Production cost logging forbidden'))):
                report = run_diagnostics(data)
            self.assertTrue(report.is_file())
            text = report.read_text()
            self.assertIn('data:image/png;base64,', text)
            self.assertIn('data:application/json;base64,', text)
            self.assertIn('256 draws', text)
            summary = json.loads((report.parent / 'summary.json').read_text())
            self.assertTrue(summary['historical_sources_unchanged'])
            self.assertEqual(summary['cached_grid_design_count'], 4)
            self.assertEqual(summary['cohort_design_counts'], {'initial_training': 5, 'validation': 2, 'examined_evaluation': 1})
            self.assertEqual(len(summary['metrics']), 8)
            self.assertTrue(all(row['n_samples'] == 256 for row in summary['metrics']))
            with self.assertRaises(FileExistsError):
                with patch('MLP.stencil.dropout_diagnostics.validate_sources', return_value=plan):
                    run_diagnostics(data)


if __name__ == '__main__':
    unittest.main()
