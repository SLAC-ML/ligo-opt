"""Prespecified ranking measures, including invalid and tied predictions."""
import unittest
import numpy as np
from analysis.surrogate_diagnostics.stencil_replenishment_grid_audit import ranking_metrics


class BeamRankingTests(unittest.TestCase):
    def test_ties_use_flat_index_and_gap_uses_cached_best(self):
        result=ranking_metrics(np.array([2.,1.,1.,3.]), np.array([1.,4.,2.,3.]),
            np.ones(4,bool),np.ones(4,bool),top_n=2)
        self.assertEqual(result['selected_flat_grid_index'],1)
        self.assertEqual(result['selected_true_cost_rank'],4)
        self.assertEqual(result['gap_above_cached_best'],3.)
        self.assertEqual(result['top_n_overlap'],.5)

    def test_invalid_rank_last_and_small_finite_set_is_unavailable(self):
        result=ranking_metrics(np.array([np.inf,np.nan,1.]),np.array([1.,2.,3.]),
            np.ones(3,bool),np.ones(3,bool),top_n=2)
        self.assertEqual(result['invalid_prediction_count'],2)
        self.assertEqual(result['core_pair_count'],1)
        self.assertIsNone(result['core_spearman_rho'])
        self.assertIsNone(result['top_n_overlap'])

    def test_average_rank_correlation_and_fixed_domain(self):
        result=ranking_metrics(np.array([0.,1.,1.,2.]),np.array([100.,1.,1.,2.]),
            np.array([False,True,True,True]), np.array([False,True,True,True]),top_n=2)
        self.assertEqual(result['core_spearman_rho'],1.)
        self.assertEqual(result['top_n_overlap'],1.)
        self.assertEqual(result['selected_flat_grid_index'],1)
        self.assertEqual(result['gap_above_cached_best'],0.)

    def test_constant_or_empty_core_has_no_correlation(self):
        for mask in (np.ones(3,bool),np.zeros(3,bool)):
            result=ranking_metrics(np.ones(3),np.arange(1.,4.),np.ones(3,bool),mask)
            self.assertIsNone(result['core_spearman_rho'])


if __name__=='__main__':unittest.main()
