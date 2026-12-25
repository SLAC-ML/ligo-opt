"""Numeric stencil-GP diagnostics, independent of checkpoint implementation.

All prediction intervals below are latent-function intervals in each physical
target's units. The already examined cached Finesse grid is a development
benchmark, never a source of training observations or GP hyperparameters.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from .data import OUTPUT_NAMES, StencilData, decode_targets


def objective_costs(powers, steps, *, power_weight=.5, perturbation_weight=.5):
    """Pure existing full cost; invalid reconstructed powers receive infinity."""
    powers, steps = np.asarray(powers, dtype=float), np.asarray(steps, dtype=float)
    if powers.ndim != 2 or powers.shape[1] != 5 or steps.shape != (len(powers), 2):
        raise ValueError("Expected powers[N,5] and steps[N,2].")
    if not all(np.isfinite(value) and value >= 0 for value in (power_weight, perturbation_weight)):
        raise ValueError("Cost weights must be finite and nonnegative.")
    valid = (np.isfinite(powers).all(axis=1) & (powers >= 0).all(axis=1)
             & (powers[:, 0] > 0) & np.isfinite(steps).all(axis=1) & (steps > 0).all(axis=1))
    costs = np.full(len(powers), np.inf)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        costs[valid] = (power_weight / powers[valid, 0]
                        + perturbation_weight * np.sum(
                            np.abs(powers[valid, 1:] - powers[valid, :1])
                            / np.repeat(steps[valid], 2, axis=1), axis=1))
    costs[~np.isfinite(costs)] = np.inf
    return costs


def _mean(values):
    values = np.asarray(values)
    return float(values.mean()) if values.size else None


def uncertainty_coverage(targets, mean, std, mask=None):
    """Report heldout latent-interval coverage separately for all five heads."""
    targets, mean, std = map(lambda value: np.asarray(value, dtype=float), (targets, mean, std))
    if targets.ndim != 2 or targets.shape[1] != 5 or mean.shape != targets.shape or std.shape != targets.shape:
        raise ValueError("Targets, means and latent standard deviations must have shape (N,5).")
    mask = np.ones(targets.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if mask.shape != targets.shape:
        raise ValueError("Coverage mask must match targets.")
    if np.any(std[np.isfinite(std)] < 0):
        raise ValueError("Latent standard deviations cannot be negative.")
    requested = mask & np.isfinite(targets)
    valid = requested & np.isfinite(mean) & np.isfinite(std)
    results = {}
    for column, name in enumerate(OUTPUT_NAMES):
        selected = valid[:, column]
        errors = np.abs(mean[selected, column] - targets[selected, column])
        spreads = std[selected, column]
        results[name] = {
            "observed_count": int(requested[:, column].sum()),
            "finite_prediction_count": int(selected.sum()),
            "invalid_prediction_count": int((requested[:, column] & ~valid[:, column]).sum()),
            "mae": _mean(errors), "rmse": float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
            "mean_latent_std": _mean(spreads),
            "coverage_68_percent": _mean(errors <= spreads),
            "coverage_95_percent": _mean(errors <= 1.959963984540054 * spreads),
            "mean_95_interval_width": _mean(2 * 1.959963984540054 * spreads),
        }
    return {"interval_kind": "latent_function", "output_names": list(OUTPUT_NAMES),
            "per_output": results, "observed_target_count": int(requested.sum()),
            "finite_prediction_count": int(valid.sum()),
            "coverage_68_percent": _mean(np.abs(mean[valid] - targets[valid]) <= std[valid]),
            "coverage_95_percent": _mean(np.abs(mean[valid] - targets[valid]) <= 1.959963984540054 * std[valid])}


def evaluate_predictions(data: StencilData, mean, std=None, *, predicted_powers=None,
                         power_weight=.5, perturbation_weight=.5):
    """Compare raw-target posterior means and decoded powers with saved labels.

    The decoded mean is a deterministic plug-in prediction, not the expected
    nonlinear power/cost. Cost uncertainty must instead use posterior samples.
    Missing responses do not enter power, response, baseline or cost metrics.
    """
    mean = np.asarray(mean, dtype=float)
    if mean.shape != data.targets.shape:
        raise ValueError("Posterior mean must match the five-target data shape.")
    predicted = decode_targets(mean) if predicted_powers is None else np.asarray(predicted_powers, dtype=float)
    if predicted.shape != data.powers.shape:
        raise ValueError("Decoded power predictions must have shape (N,5).")
    pair_mask = np.column_stack((data.mask[:, 1] & data.mask[:, 2],
                                 data.mask[:, 3] & data.mask[:, 4]))
    delta_mask = np.repeat(pair_mask, 2, axis=1)
    power_mask = np.column_stack((data.mask[:, 0], delta_mask)) & np.isfinite(data.powers)
    finite_power = power_mask & np.isfinite(predicted)
    with np.errstate(invalid="ignore"):
        delta_true = data.powers[:, 1:] - data.powers[:, :1]
        delta_predicted = predicted[:, 1:] - predicted[:, :1]
    finite_delta = delta_mask & np.isfinite(delta_true) & np.isfinite(delta_predicted)
    nominal = data.mask[:, 0] & np.isfinite(predicted[:, 0])
    true_cost = objective_costs(data.powers, data.steps, power_weight=power_weight,
                               perturbation_weight=perturbation_weight)
    predicted_cost = objective_costs(predicted, data.steps, power_weight=power_weight,
                                    perturbation_weight=perturbation_weight)
    complete = data.mask.all(axis=1) & np.isfinite(true_cost)
    jointly_finite = complete & np.isfinite(predicted_cost)
    delta_mae = _mean(np.abs(delta_predicted[finite_delta] - delta_true[finite_delta]))
    zero_mae = _mean(np.abs(delta_true[delta_mask & np.isfinite(delta_true)]))
    significant = finite_delta & (np.abs(delta_true) > 1e-4)
    result = {
        "design_count": len(data), "observed_target_count": int(data.mask.sum()),
        "prediction_kind": "decoded_raw_target_posterior_mean_plugin",
        "power_label_count": int(power_mask.sum()),
        "power_metric_count": int(finite_power.sum()),
        "invalid_power_prediction_count": int((power_mask & ~np.isfinite(predicted)).sum()),
        "negative_power_prediction_count": int((power_mask & (predicted < 0)).sum()),
        "power_mae_w": _mean(np.abs(predicted[finite_power] - data.powers[finite_power])),
        "nominal_power_mae_w": _mean(np.abs(predicted[nominal, 0] - data.powers[nominal, 0])),
        "delta_label_count": int(delta_mask.sum()), "delta_metric_count": int(finite_delta.sum()),
        "delta_mae_w": delta_mae, "zero_response_delta_mae_w": zero_mae,
        "delta_to_zero_response_ratio": delta_mae / zero_mae if zero_mae is not None and zero_mae > 0 and delta_mae is not None else None,
        "significant_response_count": int(significant.sum()),
        "response_sign_accuracy": _mean(np.sign(delta_predicted[significant]) == np.sign(delta_true[significant])),
        "true_finite_cost_design_count": int(complete.sum()),
        "jointly_finite_cost_design_count": int(jointly_finite.sum()),
        "invalid_predicted_cost_on_true_finite_count": int((complete & ~np.isfinite(predicted_cost)).sum()),
        "full_cost_mae": _mean(np.abs(predicted_cost[jointly_finite] - true_cost[jointly_finite])),
        "full_cost_bias": _mean(predicted_cost[jointly_finite] - true_cost[jointly_finite]),
        "full_cost_mean_relative_error": _mean(np.abs(predicted_cost[jointly_finite] - true_cost[jointly_finite]) / true_cost[jointly_finite]),
    }
    if std is not None:
        result["target_uncertainty"] = uncertainty_coverage(data.targets, mean, std, data.mask)
    return result


def evaluate_model(model, data, **kwargs):
    """Evaluate any backend exposing predict(x,return_std=True)."""
    mean, std = model.predict(data.x, return_std=True)
    return evaluate_predictions(data, mean, std, **kwargs)


def _spearman(truth, predicted):
    if len(truth) < 2 or len(np.unique(truth)) < 2 or len(np.unique(predicted)) < 2:
        return None
    result = float(spearmanr(truth, predicted).statistic)
    return result if np.isfinite(result) else None


def cost_shape_metrics(truth, predicted, eligible=None, *, core_threshold=.003):
    """Rank and low-cost-region shape, with invalid predictions penalized.

    The overlap compares the model's lowest K finite eligible predictions with
    the K true core points. It is a rank-set overlap, not threshold calibration.
    """
    truth, predicted = np.asarray(truth, dtype=float), np.asarray(predicted, dtype=float)
    if truth.shape != predicted.shape:
        raise ValueError("True and predicted cost grids must have matching shapes.")
    eligible = np.ones(truth.shape, dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    if eligible.shape != truth.shape:
        raise ValueError("Grid eligibility must match the cost shape.")
    truth, predicted, eligible = truth.ravel(), predicted.ravel(), eligible.ravel()
    selected = eligible & np.isfinite(truth) & (truth > 0)
    valid_prediction = np.isfinite(predicted) & (predicted > 0)
    ranking = np.where(valid_prediction, predicted, np.inf)
    core = selected & (truth < core_threshold)
    finite = selected & valid_prediction
    core_finite = core & valid_prediction
    count = int(core.sum())
    indices = np.flatnonzero(finite)
    order = np.lexsort((indices, predicted[indices]))
    lowest = indices[order[:count]]
    predicted_core = np.zeros(len(truth), dtype=bool)
    predicted_core[lowest] = True
    intersection = int((core & predicted_core).sum())
    union = int((core | predicted_core).sum())
    pearson = None
    if finite.sum() > 1:
        left, right = np.log(truth[finite]), np.log(predicted[finite])
        if np.std(left) > 0 and np.std(right) > 0:
            pearson = float(np.corrcoef(left, right)[0, 1])
    return {
        "benchmark_role": "previously_examined_development_grid",
        "eligible_design_count": int(selected.sum()), "true_core_design_count": count,
        "invalid_prediction_count": int((selected & ~valid_prediction).sum()),
        "global_spearman": _spearman(truth[selected], ranking[selected]),
        "core_spearman": _spearman(truth[core], ranking[core]),
        "global_log_pearson_finite_only": pearson,
        "global_cost_mae_finite_only": _mean(np.abs(predicted[finite] - truth[finite])),
        "core_cost_mae_finite_only": _mean(np.abs(predicted[core_finite] - truth[core_finite])),
        "core_mean_relative_error_finite_only": _mean(np.abs(predicted[core_finite] - truth[core_finite]) / truth[core_finite]),
        "low_cost_region_overlap": {
            "actual_count": count, "predicted_count": int(predicted_core.sum()),
            "intersection": intersection, "recall": intersection / count if count else None,
            "precision": intersection / int(predicted_core.sum()) if predicted_core.any() else None,
            "jaccard": intersection / union if union else None,
        },
    }
