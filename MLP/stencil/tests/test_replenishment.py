"""Role isolation, geometry eligibility, and immutable supplemental labels."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import networkx as nx
import numpy as np

from MLP.stencil import replenishment as r
from utils.cavity_stability import (
    STABILITY_BOUNDARY_POLICY, STABILITY_CONVENTION,
)


class ReplenishmentTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        files = []
        for name in ('base.h5', 'source.pt', 'reference.pt'):
            path = self.root / name
            path.write_text(name)
            files.append(path)
        self.manifest = {
            'schema_version': 1, 'stability_policy': 'all_five',
            'stability_boundary_policy': STABILITY_BOUNDARY_POLICY,
            'stability_convention': STABILITY_CONVENTION,
            'cavity_length_m': 3994.47, 'perturbation_fraction': .0033,
            'sampling_seed': 10402, 'seed': 10402, 'bounds_m': [list(v) for v in r.DEFAULT_BOUNDS],
            'training_design_count': 2, 'evaluation_design_count': 1,
            'base_data_path': str(files[0]), 'source_checkpoint': str(files[1]),
            'reference_checkpoint': str(files[2]),
            'source_files': {str(path): r.file_sha256(path) for path in files},
            'excluded_existing_nominal_rocs': [[-2000, 2500]],
            'designs': [
                {'design_id': 'training_000', 'role': 'training', 'itm_roc_m': -2500., 'etm_roc_m': 2700.},
                {'design_id': 'training_001', 'role': 'training', 'itm_roc_m': -2750., 'etm_roc_m': 2300.},
                {'design_id': 'evaluation_000', 'role': 'evaluation', 'itm_roc_m': -3100., 'etm_roc_m': 3000.},
            ],
        }
        self.path = self.root / 'manifest.json'
        self.path.write_text(json.dumps(self.manifest))

    @staticmethod
    def fake_design(itm, etm):
        step_i, step_e = .0033 * abs(itm), .0033 * abs(etm)
        for i, e in ((itm, etm), (itm + step_i, etm), (itm - step_i, etm),
                     (itm, etm + step_e), (itm, etm - step_e)):
            graph = nx.DiGraph()
            graph.add_node('ITM.p1.i', Rc=i, q_re=1., q_im=2.)
            graph.add_node('ETM.p1.i', Rc=e)
            graph.add_node('ITM.p2.i', pd=0.)  # Stable zero labels are retained.
            yield graph, i, e

    def test_geometry_roles_and_source_hashes_are_validated_without_simulation(self):
        with patch.object(r, '_simulate_design', side_effect=AssertionError('must not simulate')):
            manifest = r.validate_manifest(self.path)
        self.assertEqual(len(r.role_rocs(manifest, 'training')), 2)
        self.assertEqual(len(r.role_rocs(manifest, 'evaluation')), 1)
        Path(manifest['base_data_path']).write_text('changed')
        with self.assertRaisesRegex(ValueError, 'missing or changed'):
            r.validate_manifest(self.path)
        # Explicit source-verification bypass still validates geometry/schema.
        r.validate_manifest(self.path, verify_sources=False)

    def test_boundary_crossing_duplicates_and_role_changes_are_rejected(self):
        bad = copy.deepcopy(self.manifest)
        bad['designs'][0]['itm_roc_m'] = -3990  # nominal stable, one partner unstable
        with self.assertRaisesRegex(ValueError, 'all four partners'):
            r.validate_manifest(bad)
        bad = copy.deepcopy(self.manifest)
        bad['designs'][2].update(itm_roc_m=-2500, etm_roc_m=2700)
        with self.assertRaisesRegex(ValueError, 'distinct'):
            r.validate_manifest(bad)
        bad = copy.deepcopy(self.manifest)
        bad['designs'][2]['role'] = 'training'
        with self.assertRaisesRegex(ValueError, 'membership'):
            r.validate_manifest(bad)
        bad = copy.deepcopy(self.manifest)
        bad['designs'][0].update(itm_roc_m=-2000, etm_roc_m=2500)
        with self.assertRaisesRegex(ValueError, 'duplicates an existing'):
            r.validate_manifest(bad)

    def test_maximin_sampling_is_deterministic_and_never_reuses_selected_points(self):
        candidates = np.array([[.1, .2], [.8, .7], [.5, .6], [.7, .1]])
        anchors = np.array([[0., 0.]])
        selected = r._maximin(candidates, anchors, 3)
        np.testing.assert_array_equal(selected, r._maximin(candidates, anchors, 3))
        self.assertEqual(len(np.unique(selected, axis=0)), 3)
        np.testing.assert_array_equal(selected[0], [.8, .7])

    def test_training_generation_never_simulates_reserved_evaluation_and_keeps_zero_labels(self):
        output = self.root / 'initial_extra_train_10.h5'
        hashes = {p: r.file_sha256(p) for p in self.manifest['source_files']}
        with patch.object(r, '_simulate_design', side_effect=self.fake_design) as simulate:
            r.simulate_training_extension(self.path, output)
        self.assertEqual(simulate.call_args_list[0].args, (-2500., 2700.))
        self.assertEqual(simulate.call_args_list[1].args, (-2750., 2300.))
        self.assertEqual(simulate.call_count, 2)
        summary = r.validate_generated_dataset(output, self.path, 'training')
        self.assertEqual(summary['power_label_count'], 10)
        with h5py.File(output) as handle:
            self.assertEqual(handle.attrs['supplementation_role'], 'training')
        self.assertFalse((self.root / 'initial_samples.csv').exists())
        self.assertTrue(output.with_name(output.stem + '_samples.csv').is_file())
        self.assertEqual(hashes, {p: r.file_sha256(p) for p in hashes})
        with patch.object(r, '_simulate_design') as simulate:
            with self.assertRaises(FileExistsError):
                r.simulate_training_extension(self.path, output)
            simulate.assert_not_called()

    def test_test_generation_is_separate_and_role_misassociation_is_rejected(self):
        output = self.root / 'evaluation_5.h5'
        with patch.object(r, '_simulate_design', side_effect=self.fake_design) as simulate:
            r.simulate_reserved_test(self.path, output)
        simulate.assert_called_once_with(-3100., 3000.)
        self.assertEqual(r.validate_generated_dataset(output, self.path, 'evaluation')['power_label_count'], 5)
        with self.assertRaisesRegex(ValueError, 'supplementation_role'):
            r.validate_generated_dataset(output, self.path, 'training')
        with h5py.File(output, 'r+') as handle:
            handle.attrs['replenishment_manifest_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'manifest_sha256'):
            r.validate_generated_dataset(output, self.path, 'evaluation')

    def test_live_step_change_fails_before_any_power_simulation(self):
        output = self.root / 'new_training.h5'
        with (patch('perturbation.roc_perturbation_percent', .004),
              patch.object(r, '_simulate_design') as simulate):
            with self.assertRaisesRegex(ValueError, 'Live perturbation'):
                r.simulate_training_extension(self.path, output)
            simulate.assert_not_called()
        self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
