"""Compare saved stencil runs on their common strict-stability cached grid.

No fitting, PSO, or optical power solves are performed. Every eligible grid
point uses the production predictor's beam-trace guards, rather than an
approximation to those guards. The cache contains costs, not power labels.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from utils.cavity_stability import (
    DEFAULT_CAVITY_LENGTH_M, STABILITY_BOUNDARY_POLICY, STABILITY_CONVENTION,
    cavity_g, stencil_stability_flags,
)
from .compare_runs import _cost_components
from .dataset import DIRECTIONS, fingerprints, repo_path, write_csv, write_json
from .stencil_grid_audit import metric_subset, native_checks
from .stencil_run_audit import assert_recorded_cost, read_run


def point_record(index, params, predicted, true, domain):
    """Rank a discrete candidate only among eligible finite cached points."""
    eligible_true = np.asarray(domain, dtype=bool) & np.isfinite(true)
    best = float(np.min(true[eligible_true]))
    finite = bool(np.isfinite(true[index]))
    return {
        "flat_grid_index": int(index), "itm_roc": float(params[index, 0]),
        "etm_roc": float(params[index, 1]), "all_five_geometrically_stable": bool(domain[index]),
        "predicted_cost": float(predicted[index]) if np.isfinite(predicted[index]) else None,
        "cached_finesse_cost": float(true[index]) if finite else None,
        "cached_cost_relative_gap_from_eligible_cached_best": float(true[index] / best - 1) if finite else None,
        "cached_true_cost_rank_among_eligible_finite": int((eligible_true & (true < true[index])).sum() + 1)
        if finite and domain[index] else None,
    }


def power_costs(powers, steps, settings):
    """Reconstruct the objective and a same-nominal zero-response comparator."""
    costs, zero_costs = [], []
    for values, step in zip(powers, steps):
        record = _cost_components(dict(zip(DIRECTIONS, values)), step, **settings)
        nominal_only = dict.fromkeys(DIRECTIONS, float(values[0]))
        zero = _cost_components(nominal_only, step, **settings)
        costs.append(record["total_cost"] if record["total_cost"] is not None else np.inf)
        zero_costs.append(zero["total_cost"] if zero["total_cost"] is not None else np.inf)
    return np.asarray(costs), np.asarray(zero_costs)


def complete_case_metrics(predictions, true, common, core):
    """Also offer one finite denominator shared by every compared model."""
    selected = np.asarray(common, dtype=bool) & np.logical_and.reduce(
        [np.isfinite(value) for value in predictions.values()])
    return selected, {
        label: {"common_all_models_jointly_finite_cost": metric_subset(values, true, selected),
                "common_all_models_jointly_finite_core": metric_subset(values, true, selected & core)}
        for label, values in predictions.items()
    }


def online_reference(run, fraction, length_m):
    """Read exact original verified records; no refitting or new simulation."""
    result = run["result"]
    true_records = result["evaluations_finesse"]
    params = np.asarray(result["data"], dtype=float)
    costs = []
    objective = run["metadata"]["settings"]["objective"]
    settings = {key: objective[key] for key in ("cost_mode", "power_weight", "perturbation_weight")}
    for point, record in zip(params, true_records):
        if not np.array_equal(point, record["params"]):
            raise ValueError("Original online record has mismatched geometry.")
        components = _cost_components(record["powers"], record["delta"], **settings)
        assert_recorded_cost(record, components)
        costs.append(components["total_cost"] if components["total_cost"] is not None else np.inf)
    flags = stencil_stability_flags(params, fraction, length_m)
    best = int(np.argmin(costs))
    return {
        "round": best + 1, "itm_roc": float(params[best, 0]), "etm_roc": float(params[best, 1]),
        "verified_online_cost": float(costs[best]),
        "all_five_geometrically_stable": bool(flags[best].all()),
        "best_geometry_flags": flags[best].tolist(),
        "all_five_geometrically_stable_online_count": int(flags.all(axis=1).sum()),
        "online_round_count": len(params),
    }


def plot_results(output, itm, etm, true, domain, predictions, models, cached_best, online):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, LogNorm

    x, y = np.meshgrid(itm, etm, indexing="ij")
    shape = x.shape
    eligible_true = np.where(domain, true, np.nan).reshape(shape)
    norm = LogNorm(vmin=float(np.min(true[domain])), vmax=float(np.percentile(true[domain], 95)))
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    mask = axes[0].pcolormesh(x, y, domain.reshape(shape), cmap=ListedColormap(["#d5d9df", "#236c8c"]), shading="auto", vmin=0, vmax=1)
    axes[0].set_title(f"All five satisfy 0 < G < 1: {domain.sum()}/{len(domain)}")
    figure.colorbar(mask, ax=axes[0], ticks=[0, 1], label="Geometry excluded / eligible")
    mesh = axes[1].pcolormesh(x, y, np.ma.masked_invalid(eligible_true), norm=norm, cmap="viridis_r", shading="auto")
    g = cavity_g(x, y)
    lines = axes[1].contour(x, y, g, levels=[.05, .1, .25, .5, .75], colors="white", linewidths=.6)
    axes[1].clabel(lines, fontsize=7, fmt="G=%.2g")
    axes[1].set_title("Cached Finesse cost on eligible domain")
    figure.colorbar(mesh, ax=axes[1], label="Full cost (log scale; top 5% saturated)")
    for axis in axes:
        axis.set_xlabel("ITM ROC (m)")
        axis.set_ylabel("ETM ROC (m)")
    figure.savefig(output / "stability_domain.png", dpi=170)
    plt.close(figure)

    figure, axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    error_figure, error_axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    all_errors = np.concatenate([np.abs((value[domain] - true[domain]) / true[domain]) for value in predictions.values()])
    finite_errors = all_errors[np.isfinite(all_errors) & (all_errors > 0)]
    error_norm = LogNorm(vmin=max(float(np.percentile(finite_errors, 1)), 1e-5), vmax=float(np.percentile(finite_errors, 99)))
    for index, (label, values) in enumerate(predictions.items()):
        run_number, stage = label.split("_")[1:]
        row, column = (0 if stage == "base" else 1), int(run_number[3:]) - 1
        axis = axes[row, column]
        mesh = axis.pcolormesh(x, y, np.ma.masked_invalid(np.where(domain & np.isfinite(values), values, np.nan)).reshape(shape), norm=norm, cmap="viridis_r", shading="auto")
        axis.plot(cached_best["itm_roc"], cached_best["etm_roc"], "o", mfc="none", mec="red", ms=7, label="Eligible cached best")
        minimum = models[label]["predicted_minimum_on_common_domain"]
        axis.plot(minimum["itm_roc"], minimum["etm_roc"], "+", color="black", ms=10, label="NN grid minimum")
        reference = online[f"stencil_{run_number}"]
        axis.plot(reference["itm_roc"], reference["etm_roc"], "s", mfc="none", mec="deepskyblue", ms=6, label="Own online best")
        axis.set_title(f"{run_number} {stage}")
        if index == 0:
            axis.legend(fontsize=7)
        error_axis = error_axes[row, column]
        with np.errstate(invalid="ignore", divide="ignore"):
            relative = np.abs((values - true) / true)
        error_mesh = error_axis.pcolormesh(x, y, np.ma.masked_invalid(np.where(domain & np.isfinite(relative), relative, np.nan)).reshape(shape), norm=error_norm, cmap="magma", shading="auto")
        median = models[label]["common_all_five_stable_finite_cost"]["median_absolute_relative_cost_error"]
        error_axis.set_title(f"{run_number} {stage}\nMedian |relative error| {median:.2%}", fontsize=11)
        for current in (axis, error_axis):
            current.set_xlabel("ITM ROC (m)")
            current.set_ylabel("ETM ROC (m)")
    figure.colorbar(mesh, ax=axes, label="Full cost (shared log scale; top 5% saturated)")
    error_figure.colorbar(error_mesh, ax=error_axes, label="Absolute relative cost error (shared log scale)")
    figure.savefig(output / "common_domain_costs.png", dpi=170)
    error_figure.savefig(output / "common_domain_relative_errors.png", dpi=170)
    plt.close(figure)
    plt.close(error_figure)

    figure, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for column, stage in enumerate(("base", "final")):
        values = predictions[f"stencil_run3_{stage}"]
        cost_mesh = axes[0, column].pcolormesh(x, y, np.ma.masked_invalid(np.where(domain & np.isfinite(values), values, np.nan)).reshape(shape), norm=norm, cmap="viridis_r", shading="auto")
        axes[0, column].set_title(f"Run3 {stage}: predicted full cost")
        minimum = models[f"stencil_run3_{stage}"]["predicted_minimum_on_common_domain"]
        axes[0, column].plot(cached_best["itm_roc"], cached_best["etm_roc"], "o", mfc="none", mec="red", ms=7, label="Eligible cached best")
        axes[0, column].plot(minimum["itm_roc"], minimum["etm_roc"], "+", color="black", ms=10, label="NN grid minimum")
        axes[0, column].legend(fontsize=8)
        with np.errstate(invalid="ignore", divide="ignore"):
            relative = np.abs((values - true) / true)
        error_mesh = axes[1, column].pcolormesh(x, y, np.ma.masked_invalid(np.where(domain & np.isfinite(relative), relative, np.nan)).reshape(shape), norm=error_norm, cmap="magma", shading="auto")
        axes[1, column].set_title(f"Run3 {stage}: absolute relative cost error")
    for axis in axes.ravel():
        axis.set_xlabel("ITM ROC (m)")
        axis.set_ylabel("ETM ROC (m)")
    figure.colorbar(cost_mesh, ax=axes[0], label="Full cost (shared log scale)")
    figure.colorbar(error_mesh, ax=axes[1], label="Absolute relative cost error (shared log scale)")
    figure.savefig(output / "overview.png", dpi=170)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache", default="archive/GNN/data/subspace/full_cost_map_finesse_p_ITM_p2_i_50x50.npz")
    args = parser.parse_args(argv)
    output, cache_path = repo_path(args.output), repo_path(args.cache)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    runs = [read_run(f"MLP/stencil/data/run{number}") for number in (1, 2, 3)]
    with np.load(cache_path, allow_pickle=False) as cache:
        itm, etm = cache["ITM_ROC_List"].copy(), cache["ETM_ROC_List"].copy()
        true_grid, complete = cache["cost_grid"].copy(), cache["completed_grid"].copy()
        detector, cache_settings = str(cache["pd_name"]), json.loads(str(cache["cost_settings"]))
    if true_grid.shape != (len(itm), len(etm)) or not complete.all() or np.isnan(true_grid).any():
        raise ValueError("Expected a complete cached ITM-major grid with finite-or-infinite costs.")
    settings = {"cost_mode": cache_settings["cost_mode"], "power_weight": cache_settings["full_power_weight"],
                "perturbation_weight": cache_settings["full_perturbation_weight"]}
    fraction, length_m = float(cache_settings["roc_perturbation_percent"]), DEFAULT_CAVITY_LENGTH_M
    x, y = np.meshgrid(itm, etm, indexing="ij")
    params, true = np.column_stack((x.ravel(), y.ravel())), true_grid.ravel()
    flags = stencil_stability_flags(params, fraction, length_m)
    domain = flags.all(axis=1)
    common = domain & np.isfinite(true)
    core = common & (true < .003)
    if not common.any():
        raise ValueError("Cached map has no finite eligible points.")
    best_index = int(np.argmin(np.where(common, true, np.inf)))
    global_best_index = int(np.argmin(true))
    cached_best = point_record(best_index, params, true, true, domain)
    paths, source_files, online = {}, [cache_path], {}
    for run in runs:
        objective, files = run["metadata"]["settings"]["objective"], run["metadata"]["files"]
        if any(objective[key] != value for key, value in settings.items()) or objective["detector"] != detector or objective["roc_perturbation_fraction"] != fraction:
            raise ValueError("Cached grid and saved run have different objective settings.")
        if objective.get("cavity_length_m", length_m) != length_m:
            raise ValueError("Saved run uses a different cavity length.")
        number = run["metadata"]["settings"]["experiment"]["planned_rounds"]
        for stage, path in (("base", files["base_checkpoint"]), ("final", files["finetune_checkpoint_template"].format(number))):
            paths[f"{run['label']}_{stage}"] = repo_path(path)
        source_files.extend([run["metadata_path"], run["result_path"]])
        online[run["label"]] = online_reference(run, fraction, length_m)
        online[run["label"]]["eligible_cached_best_relative_reduction_from_online_best"] = 1 - true[best_index] / online[run["label"]]["verified_online_cost"]
    source_files.extend(paths.values())
    hashes = fingerprints(source_files)
    from MLP.stencil.predictor import StencilPowerPredictor
    from utils.finesse_base import base_kat

    models, predictions, arrays, rows = {}, {}, {}, []
    chosen_indices = {best_index, global_best_index, int(np.flatnonzero(~domain)[0])}
    for label, path in paths.items():
        predictor = StencilPowerPredictor(path, device="cpu")
        if predictor.detector != detector or predictor.perturbation_fraction != fraction:
            raise ValueError("Checkpoint detector/step does not match the cache.")
        eligible_predictions = predictor.predict_stencil_batch(params[domain], base_kat)
        powers = np.full((len(params), 5), np.nan)
        powers[domain] = np.asarray([prediction.powers for prediction in eligible_predictions])
        trace_flags = np.zeros((len(params), 5), dtype=bool)
        trace_flags[domain] = np.asarray([prediction.valid_flags for prediction in eligible_predictions])
        steps = np.abs(params) * fraction
        predicted, zero = power_costs(powers, steps, settings)
        # Explicitly impose the common comparison domain even on legacy models.
        predicted[~domain], zero[~domain] = np.inf, np.inf
        native_rejected = domain & ~trace_flags.all(axis=1)
        predicted[native_rejected] = np.inf
        finite_selected = common & np.isfinite(predicted)
        if not finite_selected.any():
            raise ValueError(f"{label} has no finite predictions in the eligible domain.")
        minimum = int(np.argmin(np.where(domain, predicted, np.inf)))
        chosen_indices.add(minimum)
        baseline = metric_subset(zero, true, common)
        metrics = metric_subset(predicted, true, common)
        models[label] = {
            "checkpoint": str(path), "saved_stability_policy": predictor.stability_policy,
            "common_all_five_stable_finite_cost": metrics,
            "common_core_true_cost_below_0_003": metric_subset(predicted, true, core),
            "same_predicted_nominal_zero_response_cost_baseline": baseline,
            "cost_mae_divided_by_same_nominal_zero_response_cost_mae": metrics["mean_absolute_cost_error"] / baseline["mean_absolute_cost_error"] if baseline["mean_absolute_cost_error"] else None,
            "comparison_geometry_excluded_count": int((~domain).sum()),
            "native_trace_rejection_inside_geometry_domain_count": int(native_rejected.sum()),
            "invalid_network_objective_inside_geometry_domain_count": int((domain & trace_flags.all(axis=1) & ~np.isfinite(predicted)).sum()),
            "negative_reconstructed_power_inside_geometry_domain_count": int((powers[domain] < 0).sum()),
            "predicted_minimum_on_common_domain": point_record(minimum, params, predicted, true, domain),
            "at_eligible_cached_grid_best": point_record(best_index, params, predicted, true, domain),
        }
        predictions[label] = predicted
        arrays[f"{label}_cost_grid"] = predicted.reshape(true_grid.shape)
        arrays[f"{label}_power_grid"] = powers.reshape(*true_grid.shape, 5)
        arrays[f"{label}_native_flags"] = trace_flags.reshape(*true_grid.shape, 5)
        for index in range(len(params)):
            row = {"model_label": label, "flat_grid_index": index, "itm_roc": float(params[index, 0]), "etm_roc": float(params[index, 1]),
                   "all_five_geometrically_stable": bool(domain[index]), "native_all_five_valid": bool(trace_flags[index].all()) if domain[index] else None,
                   "excluded_by_comparison_geometry": bool(not domain[index]),
                   "invalid_network_objective_on_eligible_geometry": bool(trace_flags[index].all() and not np.isfinite(predicted[index])) if domain[index] else None,
                   "cached_finesse_cost": float(true[index]) if np.isfinite(true[index]) else None,
                   "predicted_cost": float(predicted[index]) if np.isfinite(predicted[index]) else None}
            row.update({f"predicted_power_{direction}": float(value) if np.isfinite(value) else None for direction, value in zip(DIRECTIONS, powers[index])})
            rows.append(row)
    complete_case, complete_metrics = complete_case_metrics(predictions, true, common, core)
    for label in models:
        models[label].update(complete_metrics[label])
    # The existing adapter spotcheck expects saved-policy costs outside the
    # common domain; select eligible points only when comparing legacy models.
    eligible_chosen = sorted(index for index in chosen_indices if domain[index])
    checks = native_checks(paths, params, eligible_chosen, predictions, settings, detector)
    if not all(row["cost_agrees"] for row in checks):
        raise ValueError("Pure objective arithmetic disagrees with the production adapter.")
    if fingerprints(source_files) != hashes:
        raise RuntimeError("A saved source changed during analysis.")
    summary = {
        "run_label": "stencil_run3", "comparison_runs": [run["label"] for run in runs],
        "comparison_domain": {"policy": "all_five", "boundary_policy": STABILITY_BOUNDARY_POLICY,
                              "g_convention": STABILITY_CONVENTION, "cavity_length_m": length_m,
                              "perturbation_fraction": fraction, "eligible_count": int(domain.sum()),
                              "geometry_excluded_count": int((~domain).sum()),
                              "nominal_stable_but_partner_unstable_count": int((flags[:, 0] & ~domain).sum()),
                              "eligible_finite_cached_cost_count": int(common.sum()),
                              "all_models_jointly_finite_cost_count": int(complete_case.sum()),
                              "eligible_infinite_cached_cost_count": int((domain & ~np.isfinite(true)).sum()),
                              "eligible_core_true_cost_below_0_003_count": int(core.sum())},
        "cached_grid": {"source": str(cache_path), "sha256": hashes[str(cache_path)], "shape": list(true_grid.shape),
                        "completed_count": int(complete.sum()), "finite_cost_count": int(np.isfinite(true).sum()),
                        "minimum_over_entire_cached_grid": point_record(global_best_index, params, true, true, domain),
                        "minimum_on_all_five_stable_domain": cached_best,
                        "cost_settings": cache_settings, "detector": detector},
        "models": models, "online_best_references": online,
        "native_adapter_spotcheck_count": len(checks), "native_adapter_spotchecks_all_costs_agree": True,
        "all_eligible_points_use_native_beam_trace_guards": True,
        "signed_response_and_power_label_metrics_available": False,
        "source_hashes_unchanged": True, "source_sha256": hashes,
        "analysis_recipe_sha256": {str(Path(__file__).resolve()): hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "limitations": [
            "The common domain deliberately imposes run3's strict all-five policy on legacy run1/run2 predictions for fair same-location comparisons; it is not their original full search domain.",
            "The cache stores only total objective costs. True power MAE, signed-response MAE, and a true-power zero-response baseline cannot be recovered from it. The reported zero-response comparator uses each NN's own predicted nominal power.",
            "The cache records objective settings, detector and grid, but lacks a complete optical-model/source hash.",
            "A discrete 50x50 cached minimum is not a continuous global optimum, and cached simulation locations have no asserted independence from initial training locations.",
            "Each final checkpoint has seen its own forty feedback designs. This is one saved seed schedule, not a repeated-seed comparison.",
        ],
    }
    output.mkdir(parents=True)
    write_json(output / "summary.json", summary)
    write_csv(output / "grid_predictions.csv", rows)
    write_csv(output / "native_adapter_spotchecks.csv", checks)
    write_csv(output / "metrics.csv", [{"model_label": label, **model["common_all_five_stable_finite_cost"],
                                       **{f"core_{key}": value for key, value in model["common_core_true_cost_below_0_003"].items()},
                                       "same_nominal_zero_response_cost_mae": model["same_predicted_nominal_zero_response_cost_baseline"]["mean_absolute_cost_error"],
                                       "geometry_excluded_count": model["comparison_geometry_excluded_count"],
                                       "native_trace_rejection_count": model["native_trace_rejection_inside_geometry_domain_count"],
                                       "invalid_network_objective_count": model["invalid_network_objective_inside_geometry_domain_count"]}
                                      for label, model in models.items()])
    write_csv(output / "minima.csv", [{"model_label": label, **model["predicted_minimum_on_common_domain"]} for label, model in models.items()])
    np.savez_compressed(output / "cost_grids.npz", ITM_ROC_List=itm, ETM_ROC_List=etm,
                        cached_finesse_cost_grid=true_grid, all_five_stable_grid=domain.reshape(true_grid.shape),
                        geometric_flags=flags.reshape(*true_grid.shape, 5), **arrays)
    plot_results(output, itm, etm, true, domain, predictions, models, cached_best, online)
    print(json.dumps({"output": str(output), "domain": summary["comparison_domain"], "models": models, "online_best_references": online}))


if __name__ == "__main__":
    main()
