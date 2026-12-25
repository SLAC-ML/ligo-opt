"""Checks for run4's preserved reference budget and comparison definitions."""

import math
import unittest

from analysis.surrogate_diagnostics.stencil_replenishment_run_audit import (
    comparison_metrics, normalized_training_settings, verify_stage_counts,
)


class ReplenishmentRunAuditTests(unittest.TestCase):
    def stage(self, number):
        rows = 400 + number * 5
        updates = math.ceil(rows / 32)
        return {
            'reference_training_row_count': rows, 'reference_validation_row_count': 100,
            'training_row_count': rows, 'training_group_count': 80 + number,
            'validation_row_count': 75, 'validation_group_count': 15,
            'optimizer_updates_per_epoch': updates,
            'optimizer_update_count': updates * (1000 if number == 0 else 20),
            'supplemental_training_group_count': 17, 'supplemental_training_row_count': 85,
        }

    def test_more_initial_labels_do_not_increase_reference_update_budget(self):
        total = sum(self.stage(n)['optimizer_update_count'] for n in range(41))
        self.assertEqual(total, 25940)
        for number in (0, 1, 17, 40):
            verify_stage_counts(self.stage(number), number)
        changed = self.stage(0)
        changed['reference_training_row_count'] = 485
        with self.assertRaisesRegex(ValueError, 'reference_training_row_count'):
            verify_stage_counts(changed, 0)

    def test_new_training_data_cannot_extend_checkpoint_selection_population(self):
        changed = self.stage(0)
        changed['validation_group_count'] = 20
        with self.assertRaisesRegex(ValueError, 'validation_group_count'):
            verify_stage_counts(changed, 0)

    def test_control_normalization_preserves_actual_learning_settings(self):
        old = {'base': {'learning_rate': .001}, 'finetune': {'learning_rate': .0001},
               'finetune_weight': None, 'finetune_weight_mode': 'automatic'}
        new = {'base': {'learning_rate': .001, 'supplemental_training_data': '/new.h5'},
               'finetune': {'learning_rate': .0001, 'supplemental_training_data': '/new.h5'},
               'finetune_weight': 100, 'finetune_weight_mode': 'explicit'}
        self.assertEqual(normalized_training_settings(old), normalized_training_settings(new))
        new['base']['learning_rate'] = .01
        self.assertNotEqual(normalized_training_settings(old), normalized_training_settings(new))

    def test_online_percent_change_is_an_adaptive_trajectory_comparison(self):
        result = comparison_metrics({'best_true_full_cost': 1.1}, {'best_true_full_cost': 1.})
        self.assertAlmostEqual(result['percent_change_run4_relative_to_reference']['best_true_full_cost'], 10.)
        self.assertFalse(result['online_comparison_is_paired'])


if __name__ == '__main__':
    unittest.main()
