"""Compare stencil predictions with an existing Finesse cost cache, without solves.

The complete grid uses analytic spherical-cavity G guards, an approximation to
the native predictor's stability and beam-trace checks. A few selected points
are checked through that predictor and the production cost adapter separately.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from MLP.stencil.checkpoint import load_checkpoint
from MLP.stencil.model import decode_outputs
from .compare_runs import _cost_components
from .dataset import DIRECTIONS, fingerprints, repo_path, write_csv, write_json
from .stencil_run_audit import cavity_g, saved_run_label


def trajectory_for_saved_run(summary, metadata):
    """Select the matching run, never silently fall back to a legacy run1 key."""
    label = saved_run_label(metadata)
    if not label.startswith("stencil_run"):
        raise ValueError("Cached stencil-grid analysis requires a stencil run.")
    if label not in summary["online"]:
        raise ValueError(f"Trajectory summary has no original online records for {label}.")
    return label, summary["online"][label]


def analytic_flags(params, fraction):
    """Nominal and four partner geometric flags; no beam tracing is performed."""
    params = np.asarray(params, dtype=float)
    geometry = np.tile(params[:, None, :], (1, 5, 1))
    steps = np.abs(params) * fraction
    geometry[:, 1, 0] += steps[:, 0]
    geometry[:, 2, 0] -= steps[:, 0]
    geometry[:, 3, 1] += steps[:, 1]
    geometry[:, 4, 1] -= steps[:, 1]
    g = cavity_g(geometry[:, :, 0], geometry[:, :, 1])
    flags = (g > 0) & (g < 1)
    flags &= flags[:, :1]
    return flags, steps


def guarded_predictions(model, params, settings):
    flags, steps = analytic_flags(params, model.config["perturbation_fraction"])
    with torch.inference_mode():
        z, responses = decode_outputs(model(torch.as_tensor(params, dtype=torch.float64)))
        nominal = z.expm1()
        raw_powers = torch.cat((nominal, nominal + responses), dim=1).numpy()
    powers = np.where(flags, raw_powers, 0.0)
    cost = []
    for values, delta in zip(powers, steps):
        components = _cost_components(dict(zip(DIRECTIONS, values)), delta, **settings)
        cost.append(components["total_cost"] if components["total_cost"] is not None else np.inf)
    return powers, np.asarray(cost), flags, raw_powers


def metric_subset(predicted, true, selected):
    selected = np.asarray(selected, dtype=bool)
    jointly_finite = selected & np.isfinite(predicted) & np.isfinite(true)
    error = np.abs(predicted[jointly_finite] - true[jointly_finite])
    relative = error / true[jointly_finite]
    return {"selected_count": int(selected.sum()), "jointly_finite_count": int(jointly_finite.sum()),
            "invalid_prediction_count": int((selected & ~np.isfinite(predicted)).sum()),
            "mean_absolute_cost_error": float(error.mean()) if len(error) else None,
            "median_absolute_cost_error": float(np.median(error)) if len(error) else None,
            "maximum_absolute_cost_error": float(error.max()) if len(error) else None,
            "median_absolute_relative_cost_error": float(np.median(relative)) if len(relative) else None,
            "maximum_absolute_relative_cost_error": float(relative.max()) if len(relative) else None}


def location(index, params, predicted, true):
    return {"flat_grid_index": int(index), "itm_roc": float(params[index, 0]),
            "etm_roc": float(params[index, 1]),
            "predicted_cost": float(predicted[index]) if np.isfinite(predicted[index]) else None,
            "cached_finesse_cost": float(true[index]) if np.isfinite(true[index]) else None}


def native_checks(model_paths, params, indices, analytic, settings, detector):
    from MLP.stencil.predictor import StencilPowerPredictor, stencil_cost
    from utils.finesse_base import base_kat, gnn_base_kat
    from MLP.stencil.features import BEAM_MODE
    from utils import calc
    rows = []
    # The production adapter is exercised with logging disabled only in this
    # lexical context. Its process settings are restored on leaving the block.
    with patch.object(calc, "RECORD_FULL_COST", False), patch.object(calc, "COST_MODE", settings["cost_mode"]), patch.object(calc, "FULL_POWER_WEIGHT", settings["power_weight"]), patch.object(calc, "FULL_PERTURBATION_WEIGHT", settings["perturbation_weight"]):
        for label, path in model_paths.items():
            predictor = StencilPowerPredictor(path, device="cpu")
            template = gnn_base_kat if getattr(getattr(predictor, 'model', None), 'feature_mode', None) == BEAM_MODE else base_kat
            predictions = predictor.predict_stencil_batch(params[indices], template)
            for index, prediction in zip(indices, predictions):
                native = stencil_cost(prediction, detector)
                approximate = analytic[label][index]
                agrees = bool((np.isposinf(native) and np.isposinf(approximate)) or
                              np.isclose(native, approximate, rtol=1e-11, atol=1e-13))
                rows.append({"model_label": label, "flat_grid_index": int(index),
                             "itm_roc": float(params[index, 0]), "etm_roc": float(params[index, 1]),
                             "analytic_cost": float(approximate) if np.isfinite(approximate) else None,
                             "native_cost": float(native) if np.isfinite(native) else None,
                             "cost_agrees": agrees, "native_valid_flags": list(prediction.valid_flags)})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache", default="archive/GNN/data/subspace/full_cost_map_finesse_p_ITM_p2_i_50x50.npz")
    parser.add_argument("--stencil-data", default="MLP/stencil/data/run1")
    parser.add_argument("--trajectory-summary", help="Defaults to outputs/<saved-run-label>_trajectory/summary.json beside this module.")
    args = parser.parse_args(argv)
    output, cache_path, data_root = repo_path(args.output), repo_path(args.cache), repo_path(args.stencil_data)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    metadata_path = data_root / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    run_label = saved_run_label(metadata)
    planned_rounds = metadata["settings"]["experiment"]["planned_rounds"]
    model_paths = {"stencil_base": repo_path(metadata["files"]["base_checkpoint"]),
                   "stencil_final": repo_path(metadata["files"]["finetune_checkpoint_template"].format(planned_rounds))}
    with np.load(cache_path, allow_pickle=False) as saved:
        itm, etm = saved["ITM_ROC_List"].copy(), saved["ETM_ROC_List"].copy()
        true_grid = saved["cost_grid"].copy()
        complete = saved["completed_grid"].copy()
        cache_settings = json.loads(str(saved["cost_settings"]))
        detector = str(saved["pd_name"])
    settings = {"cost_mode": cache_settings["cost_mode"], "power_weight": cache_settings["full_power_weight"],
                "perturbation_weight": cache_settings["full_perturbation_weight"]}
    if true_grid.shape != (len(itm), len(etm)) or not complete.all() or np.isnan(true_grid).any():
        raise ValueError("Expected a complete finite-or-infinite cached grid with ITM-major order.")
    objective = metadata["settings"]["objective"]
    if any(settings[key] != objective[key] for key in settings) or detector != objective["detector"] or cache_settings["roc_perturbation_percent"] != objective["roc_perturbation_fraction"]:
        raise ValueError("Cached grid and completed stencil run use different objective settings.")
    x, y = np.meshgrid(itm, etm, indexing="ij")
    params = np.column_stack((x.ravel(), y.ravel()))
    true = true_grid.ravel()
    true_best = int(np.argmin(true))
    trajectory_path = (repo_path(args.trajectory_summary) if args.trajectory_summary else
                       Path(__file__).parent / "outputs" / f"{run_label}_trajectory" / "summary.json")
    run_label, trajectory = trajectory_for_saved_run(json.loads(trajectory_path.read_text()), metadata)
    online_best = trajectory["best_round_record"]
    online_params = np.array([[online_best["itm_roc"], online_best["etm_roc"]]])
    source_files = [cache_path, metadata_path, trajectory_path, *model_paths.values()]
    hashes = fingerprints(source_files)
    models, predictions, arrays, rows, selected_indices = {}, {}, {}, [], {true_best}
    for label, path in model_paths.items():
        model, payload = load_checkpoint(path, device="cpu")
        powers, predicted, flags, raw_powers = guarded_predictions(model, params, settings)
        if payload["detector"] != detector:
            raise ValueError("Stencil checkpoint detector differs from cached grid.")
        minimum = int(np.argmin(predicted))
        selected_indices.add(minimum)
        minimum_record = location(minimum, params, predicted, true)
        minimum_record["cached_cost_relative_gap_from_cached_best"] = float(true[minimum] / true[true_best] - 1) if np.isfinite(true[minimum]) else None
        minimum_record["cached_true_cost_rank_among_finite"] = int((true < true[minimum]).sum() + 1) if np.isfinite(true[minimum]) else None
        _, online_predicted, _, _ = guarded_predictions(model, online_params, settings)
        models[label] = {"checkpoint": str(path), "best_epoch": payload["training_metadata"]["best_epoch"],
                         "metrics": metric_subset(predicted, true, np.isfinite(true)),
                         "core_true_cost_below_0_003": metric_subset(predicted, true, true < .003),
                         "predicted_minimum": minimum_record,
                         "at_cached_grid_best": location(true_best, params, predicted, true),
                         "at_online_best": {"itm_roc": float(online_params[0, 0]), "etm_roc": float(online_params[0, 1]),
                                            "verified_online_cost": online_best["true_total_cost"],
                                            "predicted_cost": float(online_predicted[0]) if np.isfinite(online_predicted[0]) else None},
                         "finite_prediction_count": int(np.isfinite(predicted).sum()),
                         "finite_prediction_on_infinite_true_cost_count": int((np.isfinite(predicted) & ~np.isfinite(true)).sum()),
                         "invalid_raw_nominal_power_count": int((~np.isfinite(raw_powers[:, 0]) | (raw_powers[:, 0] <= 0)).sum()),
                         "negative_raw_reconstructed_power_count": int((raw_powers < 0).sum()),
                         "all_five_geometrically_valid_count": int(flags.all(axis=1).sum())}
        predictions[label] = predicted
        arrays[f"{label}_cost_grid"] = predicted.reshape(true_grid.shape)
        arrays[f"{label}_power_grid"] = powers.reshape(*true_grid.shape, 5)
        for index, point in enumerate(params):
            row = {"model_label": label, "flat_grid_index": index, "itm_grid_index": index // len(etm),
                   "etm_grid_index": index % len(etm), "itm_roc": float(point[0]), "etm_roc": float(point[1]),
                   "cached_finesse_cost": float(true[index]) if np.isfinite(true[index]) else None,
                   "predicted_cost": float(predicted[index]) if np.isfinite(predicted[index]) else None,
                   "g_nominal": float(cavity_g(*point)), "nominal_geometrically_valid": bool(flags[index, 0]),
                   "all_five_geometrically_valid": bool(flags[index].all())}
            row.update({f"predicted_power_{direction}": float(value) if np.isfinite(value) else None for direction, value in zip(DIRECTIONS, powers[index])})
            rows.append(row)
    rng = np.random.default_rng(9302)
    selected_indices.update(map(int, rng.choice(len(params), size=3, replace=False)))
    checks = native_checks(model_paths, params, sorted(selected_indices), predictions, settings, detector)
    if fingerprints(source_files) != hashes:
        raise RuntimeError("A cached source or checkpoint changed during analysis.")
    cached_minimum = location(true_best, params, true, true)
    summary = {"run_label": run_label,
               "cached_grid": {"source": str(cache_path), "sha256": hashes[str(cache_path)], "shape": list(true_grid.shape),
                               "completed_count": int(complete.sum()), "finite_cost_count": int(np.isfinite(true).sum()),
                               "infinite_cost_count": int(np.isinf(true).sum()), "minimum": cached_minimum,
                               "cost_settings": cache_settings, "detector": detector},
               "models": models, "native_spotcheck_count": len(checks),
               "online_best_reference": {"itm_roc": float(online_params[0, 0]), "etm_roc": float(online_params[0, 1]),
                                         "round": online_best["round"], "verified_online_cost": online_best["true_total_cost"],
                                         "cached_best_relative_reduction_from_online_best": 1 - float(true[true_best]) / online_best["true_total_cost"]},
               "native_spotchecks_all_costs_agree": all(row["cost_agrees"] for row in checks),
               "source_hashes_unchanged": True, "source_sha256": hashes,
               "limitations": ["The full 2500-point inference uses an analytic G guard, approximating native beam-trace validity; only selected points use native guards.",
                               "The cached map records detector, objective weights, perturbation step and grid, but not a complete optical-model/source hash. Its model provenance is therefore less complete than the run artifacts.",
                               "A discrete 50x50 cache minimum is not a global continuous optimum.",
                               "No pointwise-model grid comparison or optical power solves were performed.",
                               "The final stencil checkpoint has seen its own forty feedback groups, while the coarse grid has no asserted independence from initial training locations."]}
    output.mkdir(parents=True)
    write_json(output / "summary.json", summary)
    write_csv(output / "grid_predictions.csv", rows)
    write_csv(output / "native_guard_spotchecks.csv", checks)
    np.savez_compressed(output / "cost_grids.npz", ITM_ROC_List=itm, ETM_ROC_List=etm, cached_finesse_cost_grid=true_grid, **arrays)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    finite_values = np.concatenate([true[np.isfinite(true)], *[value[np.isfinite(value)] for value in predictions.values()]])
    norm = LogNorm(vmin=float(finite_values.min()), vmax=float(np.percentile(finite_values, 95)))
    figure, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    for axis, (label, values) in zip(axes, [("Cached Finesse", true), *predictions.items()]):
        mesh = axis.pcolormesh(x, y, np.ma.masked_invalid(np.where(np.isfinite(values), values, np.nan)).reshape(x.shape), norm=norm, cmap="viridis_r", shading="auto")
        axis.plot(params[true_best, 0], params[true_best, 1], "o", markerfacecolor="none", markeredgecolor="red", label="Cached best")
        axis.plot(online_params[0, 0], online_params[0, 1], "s", markerfacecolor="none", markeredgecolor="deepskyblue", label="Online best")
        if label in models:
            minimum = models[label]["predicted_minimum"]
            axis.plot(minimum["itm_roc"], minimum["etm_roc"], "+", color="black", markersize=10, label="Predicted best")
        axis.set_title(label)
        axis.set_xlabel("ITM ROC (m)")
        axis.set_ylabel("ETM ROC (m)")
        axis.legend(fontsize=8)
    figure.colorbar(mesh, ax=axes, label="Full cost (shared log scale; top 5% saturated)")
    figure.savefig(output / "overview.png", dpi=170)
    plt.close(figure)
    print(json.dumps({"output": str(output), "models": models, "native_spotchecks_all_costs_agree": summary["native_spotchecks_all_costs_agree"]}))


if __name__ == "__main__":
    main()
