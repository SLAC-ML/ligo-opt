"""Keep run4 supplemental exposure and reserved evaluation distinct."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from analysis.surrogate_diagnostics.stencil_replenishment_checkpoint_audit import (
    assert_unseen_rocs, cohort_exposure, evaluate_cohort, supplemental_checks,
)
from analysis.surrogate_diagnostics.tests.test_stencil_stability_checkpoint_audit import (
    CountingModel, group,
)


class ReplenishmentCheckpointAuditTests(unittest.TestCase):
    def test_reserved_test_is_never_labeled_as_fitting_or_selection(self):
        for variant in ('stencil1', 'stencil2', 'stencil3', 'stencil4'):
            for stage in ('base', 'final'):
                self.assertEqual(cohort_exposure(variant, stage, 'reserved_test'),
                                 'reserved_unseen_evaluation_never_fit_or_selected')

    def test_new_training_labels_are_exposed_only_to_run4(self):
        self.assertEqual(cohort_exposure('stencil4', 'base', 'supplemental_training'),
                         'initial_supplemental_training_fit')
        self.assertEqual(cohort_exposure('stencil3', 'final', 'supplemental_training'),
                         'supplemental_labels_not_trained_by_this_checkpoint')

    def test_run4_uses_strict_gate_and_never_scores_zero_rejections(self):
        groups = [group(power=90.), group(-4100., power=0.)]
        model = CountingModel()
        row, records, _ = evaluate_cohort(model, groups, 'stencil4', 'final', 'initial_all', 'production',
                                          np.stack([g.features for g in groups]), np.ones((2, 5), dtype=bool))
        self.assertEqual(model.samples, 1)
        self.assertEqual(row['model_label'], 'stencil4_final')
        self.assertEqual(row['rejected_groups'], 1)
        self.assertAlmostEqual(row['power_mae'], 10.)
        self.assertEqual(len(records), 1)

    def test_reserved_nominal_overlap_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            assert_unseen_rocs([group()], [group()])
        self.assertTrue(assert_unseen_rocs([group(-2600., 2700.)], [group()]))

    def test_supplemental_hash_and_membership_are_independently_checked(self):
        groups = [group(-2600. - i, 2700. + i) for i in range(17)]
        path, manifest = Path('/tmp/supplement.h5'), Path('/tmp/manifest.json')
        metadata = {
            'supplemental_training_data': str(path), 'supplemental_training_sha256': 'dataset',
            'supplemental_training_group_count': 17, 'supplemental_training_row_count': 85,
            'supplemental_training_group_ids': [g.group_id for g in groups],
            'supplemental_training_nominal_rocs': [g.features[0, :2].tolist() for g in groups],
            'supplemental_manifest_path': str(manifest), 'supplemental_manifest_sha256': 'manifest',
        }
        original = dict(metadata)
        with patch('analysis.surrogate_diagnostics.stencil_replenishment_checkpoint_audit.reference.sha256',
                   side_effect=lambda p: 'dataset' if p == path else 'manifest'):
            self.assertTrue(all(supplemental_checks(metadata, original, groups, path, manifest).values()))
            metadata['supplemental_training_sha256'] = 'changed'
            checks = supplemental_checks(metadata, original, groups, path, manifest)
            self.assertFalse(checks['supplemental_training_hash_matches'])
            self.assertFalse(checks['supplemental_membership_frozen'])


if __name__ == '__main__':
    unittest.main()
