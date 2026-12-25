"""Saved-label and cached-grid diagnostics for the standalone direct-cost MLP.

This module never runs Finesse, traces a beam, or selects a training checkpoint.
The cached grid is an already examined development benchmark, not a fresh test.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.stats import spearmanr


REPO_ROOT = Path(__file__).resolve().parents[2]
GRID_RELATIVE_PATH = Path(
    "analysis/surrogate_diagnostics/outputs/stencil_run4_grid/cost_grids.npz"
)
COST_COLOR_LIMITS = (0.0024621424379630977, 1.597350944792168)
CORE_COST_THRESHOLD = 0.003


def load_grid_benchmark(
    repo_root: str | Path | None = None, path: str | Path | None = None
) -> dict[str, Any]:
    """Load the frozen run4 benchmark; flattening follows ITM-major indexing."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    source = Path(path) if path is not None else root / GRID_RELATIVE_PATH
    if not source.is_absolute():
        source = root / source
    with np.load(source, allow_pickle=False) as saved:
        itm = saved["ITM_ROC_List"].copy()
        etm = saved["ETM_ROC_List"].copy()
        truth = saved["cached_finesse_cost_grid"].copy()
        stable = saved["all_five_stable_grid"].astype(bool)
        reference = saved["stencil_run4_base_cost_grid"].copy()
    expected_shape = (len(itm), len(etm))
    if truth.shape != expected_shape or stable.shape != expected_shape:
        raise ValueError("Cached grid axes, costs, and stability mask disagree.")
    if reference.shape != expected_shape:
        raise ValueError("The run4 base comparison does not match the cached grid.")
    if not np.all(np.isfinite(truth[stable]) & (truth[stable] > 0)):
        raise ValueError("Stable cached grid contains an invalid true cost.")
    x, y = np.meshgrid(itm, etm, indexing="ij")
    return {
        "inputs": np.column_stack((x.ravel(), y.ravel())),
        "shape": expected_shape,
        "ITM_ROC_List": itm,
        "ETM_ROC_List": etm,
        "truth": truth,
        "stable_mask": stable,
        "core_mask": stable & (truth < CORE_COST_THRESHOLD),
        "stencil_run4_base_prediction": reference,
        "source": str(source.resolve()),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }


def matching_grid_mask(
    grid_inputs: np.ndarray, design_inputs: np.ndarray, atol: float = 1e-8
) -> np.ndarray:
    """Identify numerical coordinate matches, never nearby training designs."""
    grid_inputs = np.asarray(grid_inputs, dtype=np.float64).reshape(-1, 2)
    design_inputs = np.asarray(design_inputs, dtype=np.float64).reshape(-1, 2)
    if not len(design_inputs):
        return np.zeros(len(grid_inputs), dtype=bool)
    return np.any(
        np.all(
            np.isclose(
                grid_inputs[:, None, :], design_inputs[None, :, :], rtol=0, atol=atol
            ),
            axis=2,
        ),
        axis=1,
    )


def regression_metrics(
    truth: np.ndarray, prediction: np.ndarray, mask: np.ndarray | None = None
) -> dict[str, Any]:
    """Cost errors with invalid predictions penalized instead of silently dropped.

    Overall errors use infinite error for nonpositive/nonfinite predictions.
    Finite-pair errors and correlations are explicitly labeled separately.
    """
    truth = np.asarray(truth, dtype=np.float64).ravel()
    prediction = np.asarray(prediction, dtype=np.float64).ravel()
    if truth.shape != prediction.shape:
        raise ValueError("True and predicted costs have different shapes.")
    chosen = np.ones(len(truth), dtype=bool) if mask is None else np.asarray(mask, bool).ravel()
    if chosen.shape != truth.shape:
        raise ValueError("Cost selection mask has the wrong shape.")
    actual, predicted = truth[chosen], prediction[chosen]
    if not np.all(np.isfinite(actual) & (actual > 0)):
        raise ValueError("Metrics require positive finite true costs.")
    valid = np.isfinite(predicted) & (predicted > 0)
    count = len(actual)
    result: dict[str, Any] = {
        "selected_count": count,
        "finite_positive_prediction_count": int(valid.sum()),
        "invalid_prediction_count": int((~valid).sum()),
        "all_predictions_valid": bool(valid.all()),
    }
    if not count:
        return result
    absolute = np.full(count, np.inf)
    relative = np.full(count, np.inf)
    log_error = np.full(count, np.inf)
    absolute[valid] = np.abs(predicted[valid] - actual[valid])
    relative[valid] = absolute[valid] / actual[valid]
    log_error[valid] = np.abs(np.log(predicted[valid]) - np.log(actual[valid]))
    result.update(
        mean_absolute_cost_error=float(absolute.mean()),
        median_absolute_cost_error=float(np.median(absolute)),
        mean_absolute_relative_cost_error=float(relative.mean()),
        median_absolute_relative_cost_error=float(np.median(relative)),
        log_cost_mae=float(log_error.mean()),
        log_cost_mse=float(np.square(log_error).mean()),
        finite_subset_mean_absolute_cost_error=(float(absolute[valid].mean()) if valid.any() else None),
        finite_subset_mean_absolute_relative_cost_error=(float(relative[valid].mean()) if valid.any() else None),
    )
    correlation = None
    if valid.sum() > 1 and np.ptp(actual[valid]) > 0 and np.ptp(predicted[valid]) > 0:
        correlation = float(spearmanr(actual[valid], predicted[valid]).statistic)
    result["finite_subset_spearman"] = correlation
    result["spearman_pair_count"] = int(valid.sum())
    return result


def ranking_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    mask: np.ndarray,
    inputs: np.ndarray | None = None,
    top_k: int = 50,
) -> dict[str, Any]:
    """Rank only eligible grid points; resolve ties by ascending flat index."""
    truth = np.asarray(truth, dtype=np.float64).ravel()
    prediction = np.asarray(prediction, dtype=np.float64).ravel()
    selected = np.flatnonzero(np.asarray(mask, dtype=bool).ravel())
    valid_indices = selected[np.isfinite(prediction[selected]) & (prediction[selected] > 0)]
    result: dict[str, Any] = {
        "selected_count": int(len(selected)),
        "invalid_prediction_count": int(len(selected) - len(valid_indices)),
        "tie_policy": "ascending_flat_grid_index",
    }
    if not len(selected):
        return result
    true_order = selected[np.argsort(truth[selected], kind="stable")]
    predicted_order = valid_indices[np.argsort(prediction[valid_indices], kind="stable")]
    k = min(int(top_k), len(selected))
    result["top_k"] = k
    result["predicted_top_k_valid_count"] = min(k, int(len(predicted_order)))
    result["top_k_overlap_fraction"] = float(
        len(set(true_order[:k]) & set(predicted_order[:k])) / k
    )
    result["minimum_cached_true_cost"] = float(truth[true_order[0]])
    if not len(predicted_order):
        result["selected_minimum"] = None
        return result
    index = int(predicted_order[0])
    minimum = {
        "flat_grid_index": index,
        "predicted_cost": float(prediction[index]),
        "cached_finesse_cost": float(truth[index]),
        "relative_gap_above_cached_best": float(truth[index] / truth[true_order[0]] - 1),
        "cached_true_cost_rank": int(np.flatnonzero(true_order == index)[0]) + 1,
    }
    if inputs is not None:
        minimum.update(itm_roc=float(inputs[index, 0]), etm_roc=float(inputs[index, 1]))
    result["selected_minimum"] = minimum
    return result


def interpolation_predictions(
    prepared: Mapping[str, Any], grid: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Fit both reference interpolators on the same 80 training log costs only."""
    train = np.asarray(prepared["train_inputs"], dtype=np.float64)
    log_cost = np.log(np.asarray(prepared["train_cost"], dtype=np.float64))
    nearest = NearestNDInterpolator(train, log_cost)
    linear = LinearNDInterpolator(train, log_cost, fill_value=np.nan)
    queries = {
        "train": train,
        "validation": np.asarray(prepared["validation_inputs"], dtype=np.float64),
        "grid": np.asarray(grid["inputs"], dtype=np.float64),
    }
    predictions: dict[str, dict[str, Any]] = {
        "nearest_log_cost": {"description": "Nearest neighbor in training log cost"},
        "linear_log_cost": {"description": "Linear training log-cost interpolation; nearest fallback outside hull"},
    }
    coverage: dict[str, Any] = {}
    for split, query in queries.items():
        nearest_log = np.asarray(nearest(query), dtype=np.float64).ravel()
        linear_log = np.asarray(linear(query), dtype=np.float64).ravel()
        inside = np.isfinite(linear_log)
        filled = np.where(inside, linear_log, nearest_log)
        predictions["nearest_log_cost"][f"{split}_prediction"] = np.exp(nearest_log)
        predictions["linear_log_cost"][f"{split}_prediction"] = np.exp(filled)
        coverage[split] = {
            "query_count": int(len(query)),
            "inside_training_convex_hull_count": int(inside.sum()),
            "nearest_fallback_count": int((~inside).sum()),
        }
        if split == "grid":
            predictions["linear_log_cost"]["grid_inside_training_hull"] = inside
            stable = np.asarray(grid["stable_mask"], dtype=bool).ravel()
            coverage["stable_grid"] = {
                "query_count": int(stable.sum()),
                "inside_training_convex_hull_count": int((inside & stable).sum()),
                "nearest_fallback_count": int((~inside & stable).sum()),
            }
    predictions["linear_log_cost"]["coverage"] = coverage
    return predictions


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return "Infinity" if value > 0 else "-Infinity" if value < 0 else "NaN"
        return float(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _metric_number(value: Any) -> float:
    if isinstance(value, (float, int, np.number)):
        return float(value)
    return math.nan


def _seed_summary(seed_metrics: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Never choose a seed using grid performance; summarize the full repeat set."""
    def aggregate(values: Sequence[Any]) -> dict[str, Any]:
        numbers = np.asarray([_metric_number(value) for value in values])
        usable = numbers[~np.isnan(numbers)]
        return {
            "repeat_count": int(len(numbers)),
            "defined_count": int(len(usable)),
            "median": float(np.median(usable)) if len(usable) else None,
            "minimum": float(usable.min()) if len(usable) else None,
            "maximum": float(usable.max()) if len(usable) else None,
        }

    output: dict[str, Any] = {}
    for split in ("training", "validation", "grid_stable", "grid_core", "grid_stable_excluding_training"):
        output[split] = {}
        for name in ("mean_absolute_cost_error", "mean_absolute_relative_cost_error", "log_cost_mae", "log_cost_mse", "finite_subset_spearman"):
            output[split][name] = aggregate([item[split].get(name) for item in seed_metrics])
        output[split]["invalid_prediction_count"] = aggregate([item[split]["invalid_prediction_count"] for item in seed_metrics])
    for domain in ("grid_ranking", "core_ranking"):
        rankings = [item[domain] for item in seed_metrics]
        output[domain] = {
            "top_k_overlap_fraction": aggregate([item.get("top_k_overlap_fraction") for item in rankings]),
            "invalid_prediction_count": aggregate([item["invalid_prediction_count"] for item in rankings]),
            "no_valid_minimum_repeat_count": sum(item.get("selected_minimum") is None for item in rankings),
        }
        for key, source_key in (("selected_minimum_true_cost_gap", "relative_gap_above_cached_best"), ("selected_minimum_cached_true_cost_rank", "cached_true_cost_rank")):
            # A repeat without any valid selectable candidate is a failure,
            # not an undefined value that can disappear from the seed summary.
            values = [(item.get("selected_minimum") or {}).get(source_key, math.inf) for item in rankings]
            output[domain][key] = aggregate(values)
    return output


def _make_plots(
    output: Path,
    grid: Mapping[str, Any],
    grid_predictions: Mapping[str, np.ndarray],
    seed_results: Sequence[Mapping[str, Any]],
    prepared: Mapping[str, Any],
    capacity_result: Mapping[str, Any] | None,
) -> list[tuple[str, Path]]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    shape = grid["shape"]
    x, y = np.meshgrid(grid["ITM_ROC_List"], grid["ETM_ROC_List"], indexing="ij")
    stable = np.asarray(grid["stable_mask"], dtype=bool).reshape(shape)
    truth = np.asarray(grid["truth"], dtype=np.float64).reshape(shape)
    entries = [("Cached Finesse", truth)] + [(name.replace("_", " "), np.asarray(values).reshape(shape)) for name, values in grid_predictions.items()]
    columns = 3
    rows = math.ceil(len(entries) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(17, 4.4 * rows), squeeze=False, constrained_layout=True)
    norm = LogNorm(*COST_COLOR_LIMITS, clip=True)
    for axis, (name, values) in zip(axes.flat, entries):
        valid = stable & np.isfinite(values) & (values > 0)
        mesh = axis.pcolormesh(x, y, np.ma.masked_where(~valid, values), cmap="viridis_r", norm=norm, shading="auto")
        axis.set(title=name, xlabel="ITM ROC (m)", ylabel="ETM ROC (m)")
    for axis in list(axes.flat)[len(entries):]:
        axis.set_visible(False)
    fig.colorbar(mesh, ax=list(axes.flat)[:len(entries)], label="Full cost (fixed run4 color scale)", shrink=0.7)
    maps = figures / "cost_maps.png"
    fig.savefig(maps, dpi=145)
    plt.close(fig)

    errors = []
    for name, prediction in grid_predictions.items():
        values = np.asarray(prediction).reshape(shape)
        valid = stable & np.isfinite(values) & (values > 0)
        relative = np.full(shape, np.nan)
        relative[valid] = np.abs(values[valid] - truth[valid]) / truth[valid]
        errors.append((name, relative))
    finite_errors = np.concatenate([values[stable & np.isfinite(values) & (values > 0)] for _, values in errors])
    upper = max(float(np.quantile(finite_errors, 0.98)), 1e-2) if len(finite_errors) else 1.0
    error_norm = LogNorm(vmin=1e-4, vmax=max(upper, 1e-3), clip=True)
    rows = math.ceil(len(errors) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(17, 4.4 * rows), squeeze=False, constrained_layout=True)
    for axis, (name, values) in zip(axes.flat, errors):
        valid = stable & np.isfinite(values)
        # Only the display floor is clipped. Saved errors and reported metrics are exact.
        mesh = axis.pcolormesh(x, y, np.ma.masked_where(~valid, np.maximum(values, 1e-4)), cmap="magma", norm=error_norm, shading="auto")
        axis.set(title=name.replace("_", " "), xlabel="ITM ROC (m)", ylabel="ETM ROC (m)")
    for axis in list(axes.flat)[len(errors):]:
        axis.set_visible(False)
    fig.colorbar(mesh, ax=list(axes.flat)[:len(errors)], label="Absolute relative cost error", shrink=0.7)
    error_map = figures / "relative_error_maps.png"
    fig.savefig(error_map, dpi=145)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for result in seed_results:
        history = result.get("history", [])
        if not history:
            continue
        epochs = [item["epoch"] for item in history]
        for axis, key in zip(axes, ("training_log_mse", "validation_log_mse")):
            if all(key in item for item in history):
                axis.semilogy(epochs, [max(float(item[key]), 1e-16) for item in history], label=f"Seed {result['seed']}")
    axes[0].set(title="Training log-cost MSE", xlabel="Epoch", ylabel="MSE")
    axes[1].set(title="Validation log-cost MSE", xlabel="Epoch", ylabel="MSE")
    for axis in axes:
        handles, _ = axis.get_legend_handles_labels()
        if handles:
            axis.legend(fontsize=8)
        axis.grid(alpha=0.2)
    curves = figures / "training_curves.png"
    fig.savefig(curves, dpi=145)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for result in seed_results:
        for axis, split, key in zip(axes, ("train", "validation"), ("train_cost", "validation_cost")):
            actual = np.asarray(prepared[key])
            prediction = np.asarray(result[f"{split}_prediction"])
            valid = np.isfinite(prediction) & (prediction > 0)
            axis.scatter(actual[valid], prediction[valid], s=20, alpha=0.55, label=f"Seed {result['seed']}")
    all_actual = np.concatenate((prepared["train_cost"], prepared["validation_cost"]))
    lo, hi = float(all_actual.min()) * 0.8, float(all_actual.max()) * 1.2
    for axis, title in zip(axes, ("Training saved labels", "Validation saved labels")):
        axis.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        axis.set(xscale="log", yscale="log", xlabel="Saved Finesse cost", ylabel="Predicted cost", title=title)
        axis.legend(fontsize=8)
    parity = figures / "saved_label_parity.png"
    fig.savefig(parity, dpi=145)
    plt.close(fig)
    result_figures = [("Cost maps", maps), ("Relative error maps", error_map), ("Training curves", curves), ("Saved-label parity", parity)]
    if capacity_result and capacity_result.get("history"):
        fig, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
        history = capacity_result["history"]
        for key, label in (("training_log_mse", "Training"), ("validation_log_mse", "Validation (not selection)")):
            if all(key in item for item in history):
                axis.semilogy([item["epoch"] for item in history], [max(float(item[key]), 1e-16) for item in history], label=label)
        axis.set(title="Separate extended capacity probe", xlabel="Epoch", ylabel="Log-cost MSE")
        axis.legend()
        probe = figures / "capacity_probe_curves.png"
        fig.savefig(probe, dpi=145)
        plt.close(fig)
        result_figures.append(("Separate capacity probe", probe))
    return result_figures


def _format(value: Any, percent: bool = False) -> str:
    if value is None:
        return "undefined"
    if isinstance(value, str):
        return value
    number = float(value)
    if not math.isfinite(number):
        return "invalid / infinite" if math.isinf(number) else "undefined"
    return f"{number * 100:.3g}%" if percent else f"{number:.5g}"


def _write_reports(
    summary: Mapping[str, Any], figures: Sequence[tuple[str, Path]], output: Path,
    report_md: Path, report_html: Path,
) -> None:
    run_label = summary["experiment"].removeprefix("direct_cost_").replace("_", " ")
    title = f"Direct-cost MLP {run_label} findings"
    paragraphs = [
        "This experiment predicts full cost directly from nominal ITM and ETM ROCs. It reuses stencil run4's 80 initial training designs and 15 validation designs; no online samples or new Finesse simulations are used.",
        "Each main checkpoint is selected by validation log-cost MSE. Every initialization seed is reported. The cached Finesse grid is an already examined development benchmark and does not select checkpoints or seeds. The pointwise median map below is a descriptive summary, not a separately trained or selected model.",
        "Invalid predictions are nonfinite or nonpositive costs. They receive infinite error in aggregate error metrics and cannot earn a top-k match. Finite-subset correlations and errors are labeled in the machine-readable results; a good finite-subset value does not erase invalid predictions.",
    ]
    md = [f"# {title}", ""]
    body = [f"<h1>{html.escape(title)}</h1>"]
    for paragraph in paragraphs:
        md.extend([paragraph, ""])
        body.append(f"<p>{html.escape(paragraph)}</p>")

    def table(caption: str, headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
        md.extend([f"## {caption}", "", "| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"])
        md.extend("| " + " | ".join(row) + " |" for row in rows)
        md.append("")
        body.append(f"<h2>{html.escape(caption)}</h2><div class='table'><table><thead><tr>" + "".join(f"<th>{html.escape(header)}</th>" for header in headers) + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>" for row in rows) + "</tbody></table></div>")

    rows = []
    for name, metrics in summary["models"].items():
        training = metrics.get("training", {})
        validation = metrics.get("validation", {})
        rows.append([name, _format(training.get("log_cost_mse")), _format(validation.get("log_cost_mse")), _format(validation.get("mean_absolute_relative_cost_error"), True), str(training.get("invalid_prediction_count", "—")), str(validation.get("invalid_prediction_count", "—"))])
    table("Saved-label fit", ["Model", "Train log MSE", "Validation log MSE", "Validation mean relative error", "Invalid train", "Invalid validation"], rows)

    rows = []
    for name, metrics in summary["models"].items():
        stable, core = metrics["grid_stable"], metrics["grid_core"]
        ranking = metrics["grid_ranking"]
        minimum = ranking.get("selected_minimum") or {}
        rows.append([name, _format(stable.get("mean_absolute_cost_error")), _format(core.get("mean_absolute_cost_error")), _format(core.get("finite_subset_spearman")), _format(ranking.get("top_k_overlap_fraction"), True), _format(minimum.get("relative_gap_above_cached_best"), True), str(stable["invalid_prediction_count"])])
    table("Cached stable grid", ["Model", "Cost MAE", "Core cost MAE", "Core Spearman (valid pairs)", "Top-50 overlap", "Selected minimum true-cost gap", "Invalid"], rows)

    rows = []
    for name, metrics in summary["models"].items():
        subset = metrics["grid_stable_excluding_training"]
        core = metrics["grid_core_excluding_training"]
        rows.append([name, str(subset["selected_count"]), _format(subset.get("mean_absolute_cost_error")), _format(core.get("mean_absolute_cost_error")), str(subset["invalid_prediction_count"])])
    table("Grid with training-coordinate matches removed", ["Model", "Points", "Cost MAE", "Core cost MAE", "Invalid"], rows)

    rows = []
    for name, metrics in summary["models"].items():
        subset = metrics["grid_stable_excluding_training_and_validation"]
        core = metrics["grid_core_excluding_training_and_validation"]
        rows.append([name, str(subset["selected_count"]), _format(subset.get("mean_absolute_cost_error")), _format(core.get("mean_absolute_cost_error")), str(subset["invalid_prediction_count"])])
    table("Grid with training and validation coordinate matches removed", ["Model", "Points", "Cost MAE", "Core cost MAE", "Invalid"], rows)

    rows = []
    for split, metrics in summary["seed_aggregate"].items():
        if split in ("grid_ranking", "core_ranking"):
            continue
        for name in ("log_cost_mse", "mean_absolute_cost_error", "mean_absolute_relative_cost_error"):
            values = metrics[name]
            percent = name == "mean_absolute_relative_cost_error"
            rows.append([split, name, _format(values["median"], percent), _format(values["minimum"], percent), _format(values["maximum"], percent)])
    table("All main seeds: median and range", ["Domain", "Metric", "Median", "Minimum", "Maximum"], rows)

    rows = []
    for domain in ("grid_ranking", "core_ranking"):
        metrics = summary["seed_aggregate"][domain]
        for name in ("top_k_overlap_fraction", "selected_minimum_true_cost_gap", "selected_minimum_cached_true_cost_rank", "invalid_prediction_count"):
            values = metrics[name]
            percent = name in ("top_k_overlap_fraction", "selected_minimum_true_cost_gap")
            rows.append([domain, name, _format(values["median"], percent), _format(values["minimum"], percent), _format(values["maximum"], percent)])
    table("All main seeds: ranking median and range", ["Domain", "Metric", "Median", "Minimum", "Maximum"], rows)

    table("Main fit settings and checkpoint selection", ["Seed", "Epochs", "Updates per epoch", "Total updates", "Weight decay", "Selected epoch", "Selection"], [[str(item.get("seed")), str(item.get("completed_epochs", item.get("settings", {}).get("epochs", "—"))), str(item.get("settings", {}).get("updates_per_epoch", "—")), str(item.get("completed_optimizer_steps", "—")), _format(item.get("settings", {}).get("weight_decay")), str(item.get("best_epoch", "—")), str(item.get("selection", "validation"))] for item in summary["checkpoints"]])

    benchmark = summary["benchmark"]
    notes = [
        f"The comparison domain contains {benchmark['stable_count']} all-five-stable grid points, including {benchmark['core_count']} core points with true cost below 0.003. Coordinate matching uses an absolute ROC tolerance of 1e-8 m and zero relative tolerance.",
        f"Stable-grid coordinate matches: {benchmark['training_overlap_count']} training and {benchmark['validation_overlap_count']} validation. Machine-readable results also exclude both training and validation matches; no claim of a fresh independent test is made.",
        "Nearest and linear baselines are fit to training log costs only. Linear interpolation uses nearest-neighbor log cost outside the training convex hull; its coverage is reported below. Stencil run4 base uses the saved cached prediction array without retraining or new inference.",
        f"All cost maps use viridis_r with the fixed run4 logarithmic limits {COST_COLOR_LIMITS[0]:.8g} to {COST_COLOR_LIMITS[1]:.8g}. Display saturation does not clip saved predictions or metrics. Gray/blank regions are outside the geometric domain or have invalid predictions.",
        "A successful training fit with weaker validation/grid performance points toward coverage or generalization. Poor held-out performance alone does not demonstrate inadequate MLP capacity. The extended zero-weight-decay capacity probe is a separate training-fit diagnostic, not a matched-budget contender.",
    ]
    md.extend(["## Interpretation and provenance", ""])
    body.append("<h2>Interpretation and provenance</h2>")
    for note in notes:
        md.extend([note, ""])
        body.append(f"<p>{html.escape(note)}</p>")
    coverage = summary["linear_interpolation_coverage"]
    table("Linear interpolation coverage", ["Domain", "Queries", "Inside training hull", "Nearest fallbacks"], [[name, str(item["query_count"]), str(item["inside_training_convex_hull_count"]), str(item["nearest_fallback_count"])] for name, item in coverage.items()])
    if summary.get("capacity_probe"):
        probe = summary["capacity_probe"]
        table("Separate extended capacity probe", ["Selection", "Training log MSE", "Training mean relative error", "Validation log MSE", "Invalid train"], [["Training loss only", _format(probe["training"].get("log_cost_mse")), _format(probe["training"].get("mean_absolute_relative_cost_error"), True), _format(probe["validation"].get("log_cost_mse")), str(probe["training"]["invalid_prediction_count"])]])
        probe_settings = f"Capacity probe: {probe.get('completed_epochs', probe.get('settings', {}).get('epochs', 'unspecified'))} epochs, weight decay {probe.get('settings', {}).get('weight_decay', 0)}, selected epoch {probe.get('best_epoch', 'unspecified')}. Validation does not select this checkpoint."
        md.extend([probe_settings, ""])
        body.append(f"<p>{html.escape(probe_settings)}</p>")
    for caption, path in figures:
        relative = Path(os.path.relpath(path, report_md.parent)).as_posix()
        md.extend([f"## {caption}", "", f"![{caption}]({relative})", ""])
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        body.append(f"<h2>{html.escape(caption)}</h2><img alt='{html.escape(caption)}' src='data:image/png;base64,{encoded}'>")
    provenance = json.dumps(_json_safe({"benchmark": benchmark, "manifest": summary.get("manifest"), "checkpoints": summary["checkpoints"], "capacity_probe": summary.get("capacity_probe")}), indent=2, allow_nan=False)
    md.extend(["## Source records", "", "```json", provenance, "```", ""])
    body.append(f"<details><summary>Source records and checkpoints</summary><pre>{html.escape(provenance)}</pre></details>")
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_html.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text("\n".join(md), encoding="utf-8")
    style = "body{font:16px/1.55 system-ui,sans-serif;margin:35px auto;max-width:1500px;padding:0 25px;color:#192c3b}h1,h2{line-height:1.2}.table{overflow:auto}table{border-collapse:collapse;margin:20px 0;font-size:14px}th,td{padding:8px 12px;border:1px solid #ccd6dd;text-align:left}th{background:#edf3f6}img{max-width:100%;height:auto}pre{white-space:pre-wrap;background:#f1f4f6;padding:18px}"
    report_html.write_text("<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>" + html.escape(title) + "</title><style>" + style + "</style><body>" + "\n".join(body) + "</body></html>", encoding="utf-8")


def evaluate_run(
    prepared: Mapping[str, Any],
    seed_results: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    report_md: str | Path | None = None,
    report_html: str | Path | None = None,
    capacity_result: Mapping[str, Any] | None = None,
    grid: Mapping[str, Any] | None = None,
    *,
    run_name: str = "direct_cost_run1",
) -> dict[str, Any]:
    """Write metrics, prediction arrays, figures, Markdown, and portable HTML.

    Each seed result supplies ``seed``, ``train_prediction``,
    ``validation_prediction``, and a flat or 2-D ``grid_prediction``. Optional
    ``history`` records have epoch/training_log_mse/validation_log_mse keys.
    The caller must restore each validation-selected checkpoint before inference.
    ``run_name`` determines the experiment label, report title, and default
    report filenames; explicit ``report_md``/``report_html`` paths take priority.
    """
    if (not isinstance(run_name, str) or not run_name
            or any(not (character.isalnum() or character in "_-") for character in run_name)):
        raise ValueError("run_name must contain only letters, digits, underscores, or hyphens.")
    if not seed_results:
        raise ValueError("At least one completed seed is required for evaluation.")
    seeds = [int(result["seed"]) for result in seed_results]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Repeated seed IDs would double-count a model.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    grid = dict(grid) if grid is not None else load_grid_benchmark()
    stable = np.asarray(grid["stable_mask"], dtype=bool).ravel()
    core = np.asarray(grid["core_mask"], dtype=bool).ravel()
    truth = np.asarray(grid["truth"], dtype=np.float64).ravel()
    train_overlap = matching_grid_mask(grid["inputs"], prepared["train_inputs"])
    validation_overlap = matching_grid_mask(grid["inputs"], prepared["validation_inputs"])
    masks = {
        "grid_stable": stable,
        "grid_core": core,
        "grid_stable_excluding_training": stable & ~train_overlap,
        "grid_core_excluding_training": core & ~train_overlap,
        "grid_stable_excluding_training_and_validation": stable & ~train_overlap & ~validation_overlap,
        "grid_core_excluding_training_and_validation": core & ~train_overlap & ~validation_overlap,
    }
    baselines = interpolation_predictions(prepared, grid)
    predictions: dict[str, dict[str, Any]] = {
        f"seed_{result['seed']}": dict(result) for result in seed_results
    }
    predictions.update(baselines)
    predictions["stencil_run4_base"] = {"grid_prediction": grid["stencil_run4_base_prediction"]}
    seed_stack = np.stack([np.asarray(result["grid_prediction"], dtype=np.float64).ravel() for result in seed_results])
    if seed_stack.shape[1] != len(truth):
        raise ValueError("Seed grid prediction has the wrong number of points.")
    # A descriptive aggregate is valid only where every repeat has a valid cost.
    all_seeds_valid = np.all(np.isfinite(seed_stack) & (seed_stack > 0), axis=0)
    median_map = np.full(len(truth), np.nan)
    median_map[all_seeds_valid] = np.median(seed_stack[:, all_seeds_valid], axis=0)
    predictions["pointwise_seed_median"] = {"grid_prediction": median_map}
    model_metrics: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {
        "inputs": grid["inputs"], "cached_true_cost": truth.reshape(grid["shape"]),
        "all_five_stable_mask": stable.reshape(grid["shape"]),
        "training_coordinate_overlap": train_overlap.reshape(grid["shape"]),
        "validation_coordinate_overlap": validation_overlap.reshape(grid["shape"]),
    }
    grid_predictions: dict[str, np.ndarray] = {}
    for name, result in predictions.items():
        prediction = np.asarray(result["grid_prediction"], dtype=np.float64).ravel()
        if prediction.shape != truth.shape:
            raise ValueError(f"{name} grid prediction shape does not match the benchmark.")
        metrics = {mask_name: regression_metrics(truth, prediction, mask) for mask_name, mask in masks.items()}
        metrics["grid_ranking"] = ranking_metrics(truth, prediction, stable, grid["inputs"])
        metrics["core_ranking"] = ranking_metrics(truth, prediction, core, grid["inputs"])
        for split, key in (("train", "training"), ("validation", "validation")):
            if f"{split}_prediction" in result:
                metrics[key] = regression_metrics(prepared[f"{split}_cost"], result[f"{split}_prediction"])
                arrays[f"{name}_{split}_prediction"] = np.asarray(result[f"{split}_prediction"])
        model_metrics[name] = metrics
        grid_predictions[name] = prediction
        arrays[f"{name}_grid_prediction"] = prediction.reshape(grid["shape"])
    summary: dict[str, Any] = {
        "experiment": run_name,
        "selection": "Per-seed validation standardized log-cost MSE; no grid or seed selection",
        "benchmark_role": "Already examined development comparison, not a fresh independent test",
        "invalid_prediction_policy": "Nonpositive/nonfinite cost gives infinite aggregate errors; valid-subset metrics explicitly labeled; no top-k credit for invalid predictions",
        "manifest": prepared.get("manifest"),
        "benchmark": {
            "source": grid.get("source"), "source_sha256": grid.get("source_sha256"),
            "shape": grid["shape"], "stable_count": int(stable.sum()), "core_count": int(core.sum()),
            "core_true_cost_threshold": CORE_COST_THRESHOLD,
            "training_overlap_count": int((stable & train_overlap).sum()),
            "validation_overlap_count": int((stable & validation_overlap).sum()),
            "overlap_absolute_tolerance_m": 1e-8,
            "cost_color_limits": COST_COLOR_LIMITS,
        },
        "checkpoints": [{key: result[key] for key in ("seed", "checkpoint_path", "best_epoch", "best_score", "selection", "run_kind", "settings", "completed_epochs", "completed_optimizer_steps") if key in result} for result in seed_results],
        "models": model_metrics,
        "seed_aggregate": _seed_summary([model_metrics[f"seed_{seed}"] for seed in seeds]),
        "linear_interpolation_coverage": baselines["linear_log_cost"]["coverage"],
    }
    if capacity_result is not None:
        summary["capacity_probe"] = {
            "selection": "Training loss only; extended budget and zero weight decay",
            "seed": capacity_result.get("seed"),
            "checkpoint_path": capacity_result.get("checkpoint_path"),
            "best_epoch": capacity_result.get("best_epoch"),
            "best_score": capacity_result.get("best_score"),
            "settings": capacity_result.get("settings", {}),
            "completed_epochs": capacity_result.get("completed_epochs"),
            "completed_optimizer_steps": capacity_result.get("completed_optimizer_steps"),
            "training": regression_metrics(prepared["train_cost"], capacity_result["train_prediction"]),
            "validation": regression_metrics(prepared["validation_cost"], capacity_result["validation_prediction"]),
        }
        arrays["capacity_probe_train_prediction"] = np.asarray(capacity_result["train_prediction"])
        arrays["capacity_probe_validation_prediction"] = np.asarray(capacity_result["validation_prediction"])
    np.savez_compressed(output / "predictions.npz", **arrays)
    figures = _make_plots(output, grid, grid_predictions, seed_results, prepared, capacity_result)
    report_stem = f"{run_name.upper()}_FINDINGS"
    md_path = Path(report_md) if report_md is not None else output / f"{report_stem}.md"
    html_path = Path(report_html) if report_html is not None else output / f"{report_stem}.html"
    summary["reports"] = {"markdown": str(md_path), "html": str(html_path), "figures": [str(path) for _, path in figures]}
    (output / "summary.json").write_text(json.dumps(_json_safe(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _write_reports(summary, figures, output, md_path, html_path)
    return summary
