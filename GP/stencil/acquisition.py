"""Deterministic Monte Carlo expected improvement for the nonlinear full cost."""

import numpy as np
import torch
from scipy.special import ndtri
from scipy.stats import qmc

from utils.cavity_stability import stable_stencil_mask


class StencilExpectedImprovement:
    """PSO minimizes negative EI; physical and acquisition costs stay separate."""

    mode = "vectorization"

    def __init__(self, predictor, incumbent_cost, *, seed=19303, samples=1024,
                 excluded_inputs=None, min_separation_m=1.0):
        if not np.isfinite(incumbent_cost) or incumbent_cost <= 0:
            raise ValueError("EI requires a positive finite training/online incumbent.")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
            raise ValueError("Monte Carlo seed must be a nonnegative 32-bit integer.")
        if isinstance(samples, bool) or not isinstance(samples, int) or samples < 2 or samples & (samples - 1):
            raise ValueError("Sobol sample count must be a power of two >=2.")
        if not np.isfinite(min_separation_m) or min_separation_m < 0:
            raise ValueError("Minimum separation must be finite and nonnegative.")
        self.predictor, self.incumbent_cost = predictor, float(incumbent_cost)
        self.seed, self.samples = int(seed), samples
        self.min_separation_m = float(min_separation_m)
        self.excluded_inputs = (np.empty((0, 2)) if excluded_inputs is None
                                else np.asarray(excluded_inputs, dtype=float).reshape(-1, 2))
        if not np.isfinite(self.excluded_inputs).all():
            raise ValueError("Excluded geometries must be finite.")
        uniform = qmc.Sobol(5, scramble=True, seed=self.seed).random_base2(samples.bit_length() - 1)
        self.base_normals = ndtri(np.clip(uniform, np.finfo(float).eps, 1 - np.finfo(float).eps))
        self._device_normals = (torch.as_tensor(self.base_normals, dtype=torch.float64,
                                                device=predictor.model.device)
                                if getattr(predictor, "uses_torch", False) else None)
        self.records = {}

    def eligible(self, x):
        valid = stable_stencil_mask(x, self.predictor.fraction, self.predictor.length_m)
        if len(self.excluded_inputs):
            distance = np.linalg.norm(x[:, None, :] - self.excluded_inputs[None, :, :], axis=-1)
            valid &= (distance > self.min_separation_m).all(axis=1)
        return valid

    def __call__(self, inputs):
        x = np.asarray(inputs, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
            raise ValueError("Acquisition requires finite ROC pairs [N,2].")
        scores = np.full(len(x), np.inf)
        eligible = self.eligible(x)
        unknown = list(dict.fromkeys(tuple(row) for row in x[eligible] if tuple(row) not in self.records))
        if unknown:
            if self._device_normals is not None:
                result = self.predictor.posterior_costs_torch(np.asarray(unknown), self._device_normals)
            else:
                result = self.predictor.posterior_costs(np.asarray(unknown), self.base_normals)
            costs = result["cost_samples"]
            # Invalid samples remain in the denominator and contribute zero EI.
            indices = [min(self.samples - 1, int(q * self.samples)) for q in (0.1, 0.5, 0.9)]
            if isinstance(costs, torch.Tensor):
                improvement = (self.incumbent_cost - costs).clamp_min(0).mean(dim=0)
                ordered = torch.sort(costs, dim=0).values
                quantiles = ordered[indices].T
                valid_fraction = torch.isfinite(costs).to(costs.dtype).mean(dim=0)
                # Transfer only the per-candidate summaries, never the full MC samples.
                summary = torch.cat((result["mean"], result["std"], result["powers"],
                                     result["cost_at_mean_targets"][:, None], improvement[:, None],
                                     quantiles, valid_fraction[:, None]), dim=1).detach().cpu().numpy()
            else:
                improvement = np.maximum(self.incumbent_cost - costs, 0.0).mean(axis=0)
                ordered = np.sort(costs, axis=0)
                quantiles = ordered[indices].T
                summary = np.column_stack((result["mean"], result["std"], result["powers"],
                                           result["cost_at_mean_targets"], improvement,
                                           quantiles, np.isfinite(costs).mean(axis=0)))
            for i, key in enumerate(unknown):
                row = summary[i]
                self.records[key] = {
                    "params": list(key), "acquisition_score": -float(row[16]),
                    "expected_improvement": float(row[16]),
                    "incumbent_cost": self.incumbent_cost,
                    "target_mean": row[:5].tolist(),
                    "target_std": row[5:10].tolist(),
                    "predicted_powers": row[10:15].tolist(),
                    "cost_at_mean_targets": float(row[15]),
                    "sampled_cost_q10": float(row[17]),
                    "sampled_cost_median": float(row[18]),
                    "sampled_cost_q90": float(row[19]),
                    "valid_sample_fraction": float(row[20]),
                    "mc_seed": self.seed, "mc_samples": self.samples,
                }
        for i in np.flatnonzero(eligible):
            scores[i] = self.records[tuple(x[i])]["acquisition_score"]
        return scores

    def selected_record(self, params):
        key = tuple(np.asarray(params, dtype=float))
        self(np.asarray([key]))
        if key not in self.records:
            raise ValueError("Selected geometry is ineligible or duplicates an observed design.")
        return dict(self.records[key])

    def fallback(self, bounds, grid_n=35):
        """If MC EI is zero everywhere, explore a low posterior cost quantile.

        The grid uses only surrogate predictions; no reference-grid labels enter
        sampling. Existing PSO candidates participate too. Infinite quantiles
        are rejected; no invalid posterior sample is clipped or discarded.
        """
        bounds = np.asarray(bounds, dtype=float)
        ii, ee = np.meshgrid(np.linspace(*bounds[0], grid_n), np.linspace(*bounds[1], grid_n), indexing="ij")
        self(np.column_stack((ii.ravel(), ee.ravel())))
        candidates = [r for r in self.records.values() if np.isfinite(r["sampled_cost_q10"])]
        if not candidates:
            raise RuntimeError("No eligible candidate has a finite posterior lower cost quantile.")
        winner = min(candidates, key=lambda r: (r["sampled_cost_q10"], r["params"]))
        return np.asarray(winner["params"]), {**winner, "selection_rule": "zero_ei_cost_q10_fallback"}
