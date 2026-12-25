"""Vectorized PSO selection score, separate from the physical objective."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from utils.power_results import reconstruct_cost

from .uncertainty import FrozenDropoutSampler, distribution_stats, save_uncertainty


class StencilAcquisition:
    """Minimize dropout-off physical cost minus a fixed-mask uncertainty bonus.

    Each search owns one immutable mask bank. The strictly best acquisition
    evaluation retains its original deterministic powers and joint MC draws;
    selecting it never requires a second model evaluation.
    """

    mode = 'vectorization'

    def __init__(self, predictor, base_kat, *, kappa, lower, upper, seed,
                 n_samples=64, is_duplicate=None, sampler=None):
        if isinstance(kappa, bool) or not isinstance(kappa, (int, float)) or not np.isfinite(kappa) or kappa < 0:
            raise ValueError('kappa must be finite and nonnegative.')
        self.lower, self.upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        if (self.lower.shape != (2,) or self.upper.shape != (2,)
                or not np.isfinite([self.lower, self.upper]).all() or not (self.lower < self.upper).all()):
            raise ValueError('Acquisition bounds must be finite increasing two-ROC vectors.')
        self.predictor, self.base_kat, self.kappa = predictor, base_kat, float(kappa)
        self.sampler = sampler if sampler is not None else FrozenDropoutSampler(predictor, n_samples=n_samples, seed=seed)
        self.is_duplicate = is_duplicate or (lambda params: False)
        self.best = None
        self.evaluation_count = 0

    def _power_record(self, params, powers):
        record = {
            'params': np.asarray(params, dtype=float).copy(),
            'powers': dict(zip(('nominal', 'ITM_plus', 'ITM_minus', 'ETM_plus', 'ETM_minus'), map(float, powers))),
            'delta': tuple(abs(np.asarray(params)) * self.predictor.perturbation_fraction),
            'pd_name': self.predictor.detector, 'model_path': str(self.predictor.model_path),
            'evaluation_mode': 'perturbed', 'cost_mode': 'full',
            'power_weight': .5, 'perturbation_weight': .5,
        }
        record['cost'] = reconstruct_cost(record)
        return record

    def __call__(self, params_matrix):
        params = np.asarray(params_matrix, dtype=float)
        if params.ndim != 2 or params.shape[1] != 2:
            raise ValueError('Acquisition requires candidate ROCs[N,2].')
        scores = np.full(len(params), np.inf)
        eligible = (np.isfinite(params).all(axis=1)
                    & (params >= self.lower).all(axis=1) & (params <= self.upper).all(axis=1))
        for index in np.flatnonzero(eligible):
            if self.is_duplicate(params[index]):
                eligible[index] = False
        indices = np.flatnonzero(eligible)
        if not len(indices):
            return scores
        result = self.sampler.sample(params[indices], self.base_kat)
        stats = distribution_stats(result.cost_samples)
        valid = (result.native_valid_flags.all(axis=1) & result.cost_valid.all(axis=0)
                 & np.isfinite(stats['std']) & np.isfinite(stats['mean']))
        self.evaluation_count += len(indices)
        for local in np.flatnonzero(valid):
            index = indices[local]
            physical = self._power_record(params[index], result.deterministic_powers[local])
            cost, std = physical['cost'], float(stats['std'][local])
            # Reject invalid values before subtraction, including kappa=0.
            if not np.isfinite(cost) or std < 0:
                continue
            score = cost - self.kappa * std
            if not np.isfinite(score):
                continue
            scores[index] = score
            if self.best is None or score < self.best['acquisition_score']:
                selected = replace(result,
                    nominal_rocs=result.nominal_rocs[local:local+1].copy(),
                    deterministic_powers=result.deterministic_powers[local:local+1].copy(),
                    native_valid_flags=result.native_valid_flags[local:local+1].copy(),
                    power_samples=result.power_samples[:, local:local+1].copy(),
                    delta_samples=result.delta_samples[:, local:local+1].copy(),
                    cost_samples=result.cost_samples[:, local:local+1].copy())
                self.best = {
                    'params': params[index].copy(), 'nn_predicted_cost': float(cost),
                    'mc_cost_mean': float(stats['mean'][local]), 'mc_cost_std': std,
                    'acquisition_score': float(score), 'kappa': self.kappa,
                    'mask_seed': self.sampler.seed, 'mask_sha256': self.sampler.mask_sha256,
                    'n_samples': self.sampler.n_samples,
                    'power_record': physical, 'samples': selected,
                }
        return scores

    def verified_record(self, params, score):
        record = self.best
        if (record is None or not np.array_equal(record['params'], params)
                or record['acquisition_score'] != float(np.asarray(score).item())):
            raise RuntimeError('Captured acquisition evaluation does not match the PSO winner.')
        physical = record['power_record']
        if reconstruct_cost(physical) != record['nn_predicted_cost']:
            raise RuntimeError('Captured physical powers do not reconstruct the NN-predicted cost.')
        return record

    def save_selected(self, prefix, params, score, *, metadata=None):
        record = self.verified_record(params, score)
        detail = {key: value for key, value in record.items() if key not in ('samples', 'power_record')}
        return save_uncertainty(Path(prefix), record['samples'], metadata={**(metadata or {}), **detail,
            'evaluation_role': 'original_online_before_finesse_and_feedback_update',
            'mask_policy': 'fixed_shared_hidden_masks_for_entire_pso_search',
        })
