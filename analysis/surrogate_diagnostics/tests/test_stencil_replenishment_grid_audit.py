"""Check the run4 extension compares all eight frozen models fairly."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from analysis.surrogate_diagnostics import stencil_replenishment_grid_audit as audit


class ReplenishmentGridAuditTests(unittest.TestCase):
    def test_all_eight_checkpoints_share_domain_and_cache_stays_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / 'cached.npz'
            settings = {'cost_mode': 'full', 'full_power_weight': .5,
                        'full_perturbation_weight': .5, 'roc_perturbation_percent': .0033}
            np.savez(cache, ITM_ROC_List=[-1500., -2700.], ETM_ROC_List=[2000., 2700.],
                     cost_grid=[[np.inf, .004], [.003, .0025]], completed_grid=np.ones((2, 2), bool),
                     pd_name='p_ITM_p2_i', cost_settings=json.dumps(settings))
            before = cache.read_bytes()
            objective = {'cost_mode': 'full', 'power_weight': .5, 'perturbation_weight': .5,
                         'roc_perturbation_fraction': .0033, 'detector': 'p_ITM_p2_i'}

            def run(path):
                number = int(str(path).split('run')[-1])
                return {'label': f'stencil_run{number}', 'metadata_path': root / f'meta{number}.json',
                        'result_path': root / f'result{number}.pkl', 'metadata': {
                            'settings': {'objective': objective, 'experiment': {'planned_rounds': 40}},
                            'files': {'base_checkpoint': str(root / f'models/run{number}/base.pt'),
                                      'finetune_checkpoint_template': str(root / f'models/run{number}/round{{}}.pt')}}}

            calls = []

            class Predictor:
                detector, perturbation_fraction, stability_policy = 'p_ITM_p2_i', .0033, 'all_five'

                def __init__(self, path, device):
                    self.path = path

                def predict_stencil_batch(self, params, base_kat):
                    calls.append((str(self.path), np.asarray(params).copy()))
                    return [SimpleNamespace(powers=[200., 199.99, 199.99, 199.99, 199.99],
                                            valid_flags=[True] * 5) for _ in params]

            def fingerprints(paths):
                return {str(path): hashlib.sha256(str(path).encode()).hexdigest() for path in paths}

            with (patch.object(audit, 'read_run', side_effect=run),
                  patch.object(audit, 'online_reference', return_value={'verified_online_cost': .003,
                                                                       'itm_roc': -2700., 'etm_roc': 2700.}),
                  patch.object(audit, 'fingerprints', side_effect=fingerprints),
                  patch.object(audit, 'native_checks', return_value=[{'cost_agrees': True}]),
                  patch.object(audit, 'plot_results'),
                  patch('MLP.stencil.predictor.StencilPowerPredictor', Predictor),
                  contextlib.redirect_stdout(io.StringIO())):
                audit.main(['--cache', str(cache), '--output', str(root / 'audit')])
            summary = json.loads((root / 'audit/summary.json').read_text())
            self.assertEqual(len(summary['models']), 8)
            self.assertIn('stencil_run4_final', summary['models'])
            self.assertEqual(len(calls), 8)
            for _, params in calls[1:]:
                np.testing.assert_array_equal(params, calls[0][1])
            self.assertEqual(summary['comparison_domain']['all_models_jointly_finite_cost_count'], len(calls[0][1]))
            self.assertEqual(cache.read_bytes(), before)
            best = summary['cached_grid']['minimum_on_all_five_stable_domain']['cached_finesse_cost']
            self.assertAlmostEqual(summary['online_best_references']['stencil_run4']['online_cost_relative_gap_above_eligible_cached_best'], .003 / best - 1)

    def test_incomplete_cache_rejected_before_model_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / 'cached.npz'
            np.savez(cache, ITM_ROC_List=[-2700.], ETM_ROC_List=[2700.],
                     cost_grid=[[.003]], completed_grid=[[False]], pd_name='p_ITM_p2_i',
                     cost_settings='{}')
            with patch.object(audit, 'read_run', return_value={}):
                with self.assertRaisesRegex(ValueError, 'complete cached'):
                    audit.main(['--cache', str(cache), '--output', str(root / 'audit')])
            self.assertFalse((root / 'audit').exists())


if __name__ == '__main__':
    unittest.main()
