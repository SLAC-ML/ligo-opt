"""Saved-JSON report checks; no production data or numerical model is used."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from analysis.surrogate_diagnostics.build_stencil_run8_report import read_records, run_report


class Run8ReportTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = self.root / 'data'
        acquisition = self.data / 'acquisition'
        acquisition.mkdir(parents=True)
        # Intentionally invalid pickle: the report must never deserialize it.
        (self.data / 'final_result.pkl').write_bytes(b'not a pickle')
        incumbent = {'params': [-1800., 3000.], 'finesse_reference_cost': 10.}
        for number in range(1, 41):
            params = [-1800. + number, 3000. + number]
            cost = 10. - .1 * number
            after = {'params': params, 'finesse_reference_cost': cost}
            kappa = .25 if number % 4 == 0 else 0.
            prediction = cost - .05
            record = {
                'round': number, 'params': params, 'kappa': kappa,
                'nn_predicted_cost': prediction, 'mc_cost_mean': prediction + .01,
                'mc_cost_std': .2, 'acquisition_score': prediction - kappa * .2,
                'finesse_reference_cost': cost, 'best_finesse_reference_cost': cost,
                'incumbent_before': incumbent, 'incumbent_after': after,
                'local_bounds': {'lower': [-2100., 2700.], 'upper': [-1500., 3300.]},
                'mask_seed': 271828 + number, 'mask_sha256': 'a' * 64,
                'checkpoint_sha256': 'b' * 64, 'initial_incumbent_source': 'initial_training',
            }
            (acquisition / f'round{number}.json').write_text(json.dumps(record))
            incumbent = after

    def hashes(self):
        return {str(p.relative_to(self.data)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in self.data.rglob('*') if p.is_file()}

    def test_complete_report_embeds_figures_and_evidence_without_input_mutation(self):
        evaluation = self.data / 'evaluation'
        evaluation.mkdir()
        (evaluation / 'metrics.csv').write_text('model,cost_mae\nstencil_run7_final,0.1\nstencil_run8_final,0.05\n')
        before = self.hashes()
        with patch('pickle.load', side_effect=AssertionError('No pickle loading')):
            result = run_report(self.data, self.root / 'report')
        self.assertEqual(before, self.hashes())
        self.assertEqual(result['round_count'], 40)
        self.assertEqual(result['best_finesse_reference_cost'], 6.)
        html = result['html'].read_text()
        self.assertEqual(html.count('src="data:image/png;base64,'), 3)
        self.assertIn('data:application/json;base64,', html)
        self.assertIn('data:text/csv;base64,', html)
        self.assertNotIn('src="outputs/', html)
        self.assertEqual(len(list(result['artifacts'].glob('*.png'))), 3)
        evidence = json.loads((result['artifacts'] / 'evidence.json').read_text())
        self.assertEqual(evidence['exploration_rounds'], 10)
        self.assertEqual(len(evidence['source_artifacts']), 41)
        self.assertTrue('Historical and run8 deterministic evaluation metrics' in ' '.join(html.split()),
                        'Saved deterministic baseline evidence is missing from the report.')
        self.assertIn('stencil_run7_final', html)
        self.assertEqual(evidence['absolute_improvement'], 4.)
        outputs_before = {p: p.read_bytes() for p in (self.root / 'report').rglob('*') if p.is_file()}
        with self.assertRaises(FileExistsError):
            run_report(self.data, self.root / 'report')
        self.assertEqual(outputs_before, {p: p.read_bytes() for p in outputs_before})

    def test_incomplete_run_writes_no_output(self):
        (self.data / 'acquisition' / 'round40.json').unlink()
        with self.assertRaises(FileNotFoundError):
            run_report(self.data, self.root / 'report')
        self.assertFalse((self.root / 'report').exists())

    def test_completion_marker_is_required(self):
        (self.data / 'final_result.pkl').unlink()
        with self.assertRaises(FileNotFoundError):
            read_records(self.data)

    def test_bad_acquisition_and_broken_incumbent_are_rejected(self):
        path = self.data / 'acquisition' / 'round2.json'
        record = json.loads(path.read_text())
        record['acquisition_score'] += 1
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'acquisition score'):
            read_records(self.data)
        record['acquisition_score'] -= 1
        record['incumbent_before']['params'][0] += 1
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'continuity'):
            read_records(self.data)


if __name__ == '__main__':
    unittest.main()
