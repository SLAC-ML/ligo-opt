"""Measure the shape of completed run2 cost maps using cached Finesse labels.

No fitting, simulation, or checkpoint selection takes place. Rank-based region
overlap separates broad basin location from absolute cost calibration.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from analysis.direct_cost_mlp import _completed_fit, load_config, predict_stable_grid
from analysis.surrogate_diagnostics.direct_cost_run_audit import _compare_metrics, _safe, _snapshot
from archive.MLP.direct_cost.dataset import prepare_data
from archive.MLP.direct_cost.evaluation import (
    interpolation_predictions, load_grid_benchmark, ranking_metrics, regression_metrics,
)
from archive.MLP.direct_cost.training import predict_costs


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "archive/MLP/direct_cost/configs/run2.json"
DEFAULT_OUTPUT = REPO_ROOT / "analysis/surrogate_diagnostics/outputs/direct_cost_run2_shape"


def _path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def ranked_region_overlap(truth, prediction, mask, k, inputs=None):
    """Compare equal-sized lowest-cost sets; invalid predictions get no credit.

Sort ties by flat grid index. Positive monotonic transformations of predicted
costs leave this statistic unchanged, apart from changes to numeric ties.
"""
    truth, prediction = np.asarray(truth).ravel(), np.asarray(prediction).ravel()
    mask = np.asarray(mask, dtype=bool).ravel()
    if truth.shape != prediction.shape or mask.shape != truth.shape:
        raise ValueError("Truth, prediction and eligibility masks must have equal shapes.")
    selected = np.flatnonzero(mask)
    if (isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k <= len(selected)
            or not np.all(np.isfinite(truth[selected]) & (truth[selected] > 0))):
        raise ValueError("Require positive finite eligible truth and a valid region size.")
    actual = selected[np.argsort(truth[selected], kind="stable")][:k]
    valid = selected[np.isfinite(prediction[selected]) & (prediction[selected] > 0)]
    predicted = valid[np.argsort(prediction[valid], kind="stable")][:k]
    intersection = len(set(actual) & set(predicted))
    union = len(actual) + len(predicted) - intersection
    result = {
        "actual_count": int(len(actual)), "predicted_count": int(len(predicted)),
        "intersection": intersection, "recall": intersection / len(actual),
        "precision": intersection / len(predicted) if len(predicted) else None,
        "jaccard": intersection / union,
    }
    if inputs is not None:
        coordinates = np.asarray(inputs, dtype=np.float64)
        if coordinates.shape != (len(truth), 2) or not np.isfinite(coordinates).all():
            raise ValueError("Centroid coordinates must be finite [N, 2] nominal ROCs.")
        actual_centroid = coordinates[actual].mean(axis=0)
        predicted_centroid = coordinates[predicted].mean(axis=0) if len(predicted) else None
        result.update(
            actual_centroid_rocs_m=actual_centroid.tolist(),
            predicted_centroid_rocs_m=predicted_centroid.tolist() if predicted_centroid is not None else None,
            centroid_distance_m=float(np.linalg.norm(actual_centroid - predicted_centroid)) if predicted_centroid is not None else None,
        )
    return result


def _log_pearson(truth, prediction, mask):
    actual, predicted = np.asarray(truth).ravel(), np.asarray(prediction).ravel()
    valid = np.asarray(mask, bool).ravel() & np.isfinite(predicted) & (predicted > 0)
    if valid.sum() < 2:
        return None
    a, p = np.log(actual[valid]), np.log(predicted[valid])
    if np.ptp(a) == 0 or np.ptp(p) == 0:
        return None
    return float(np.corrcoef(a, p)[0, 1])


def shape_metrics(truth, prediction, stable_mask, core_mask, inputs=None):
    """Describe broad and core map shape without choosing a preferred model."""
    stable = regression_metrics(truth, prediction, stable_mask)
    core = regression_metrics(truth, prediction, core_mask)
    stable_count, core_count = int(np.asarray(stable_mask).sum()), int(np.asarray(core_mask).sum())
    return {
        "stable_spearman": stable["finite_subset_spearman"],
        "core_spearman": core["finite_subset_spearman"],
        "stable_log_pearson": _log_pearson(truth, prediction, stable_mask),
        "core_log_pearson": _log_pearson(truth, prediction, core_mask),
        "low_cost_region_overlap": ranked_region_overlap(truth, prediction, stable_mask, core_count, inputs),
        "top10_percent_overlap": ranked_region_overlap(truth, prediction, stable_mask,
                                                        math.ceil(.1 * stable_count)),
    }


def audit_shape(config_path=DEFAULT_CONFIG, output_dir=DEFAULT_OUTPUT):
    """Load completed checkpoints and save shape diagnostics; sources stay fixed."""
    config_path, output_dir = _path(config_path), _path(output_dir)
    config = load_config(config_path)
    data_dir, model_dir, saved_output = [_path(config["paths"][key])
                                        for key in ("data_dir", "models_dir", "output_dir")]
    grid_path = _path(config["paths"]["grid"])
    run1_output = REPO_ROOT / "analysis/surrogate_diagnostics/outputs/direct_cost_run1"
    files = ([config_path, grid_path]
             + [_path(value) for value in config["sources"].values()]
             + [path for directory in (data_dir, model_dir) for path in directory.rglob("*") if path.is_file()]
             + [directory / filename for directory in (saved_output, run1_output)
                for filename in ("summary.json", "predictions.npz")])
    before = _snapshot(files)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        data = prepare_data(config, repo_root=REPO_ROOT)
        grid = load_grid_benchmark(path=grid_path)
        if (len(data["train_cost"]) != 80 or len(data["validation_cost"]) != 15
                or grid["shape"] != (50, 50) or int(grid["stable_mask"].sum()) != 1946
                or int(grid["core_mask"].sum()) != 697):
            raise ValueError("The fixed run2 training/validation/benchmark domain changed.")
        frozen = json.loads((data_dir / "manifest.json").read_text())
        if frozen["source_manifest"] != data["manifest"] or frozen["config"] != config:
            raise ValueError("Run2 prepared manifest disagrees with verified saved sources.")
        with np.load(data_dir / "targets.npz", allow_pickle=False) as targets:
            if any(not np.array_equal(targets[name], np.asarray(data[name])) for name in targets.files):
                raise ValueError("Run2 prepared targets differ from verified saved labels.")
        saved_summary = json.loads((saved_output / "summary.json").read_text())
        models, model_predictions, prediction_checks = {}, {}, []
        predictions = {
            "truth": grid["truth"], "stable_mask": grid["stable_mask"], "core_mask": grid["core_mask"],
            "grid_inputs": grid["inputs"], "ITM_ROC_List": grid["ITM_ROC_List"],
            "ETM_ROC_List": grid["ETM_ROC_List"],
        }
        specifications = [(f"seed_{seed}", f"seed{seed}", seed, config["training"], "validation", "main")
                          for seed in config["seeds"]]
        probe = config["capacity_probe"]
        if probe["enabled"]:
            specifications.append(("capacity_probe", "capacity_probe", probe["seed"],
                                   {**config["training"], "epochs": probe["epochs"], "weight_decay": 0.},
                                   "training", "capacity_probe"))
        with np.load(saved_output / "predictions.npz", allow_pickle=False) as saved:
            for name, folder, seed, settings, selection, kind in specifications:
                result = _completed_fit(data, settings, seed, model_dir / folder, torch.device("cpu"), selection, kind)
                if any(row["epoch"] != index + 1 or row["optimizer_steps"] != (index + 1) * settings["updates_per_epoch"]
                       for index, row in enumerate(result["history"])):
                    raise ValueError(f"Completed history epoch/update sequence changed: {name}")
                models[name] = {"seed": seed, "best_epoch": result["best_epoch"], "selection": selection,
                                "run_kind": kind, "completed_epochs": result["completed_epochs"],
                                "completed_optimizer_steps": result["completed_optimizer_steps"], "settings": settings}
                for split in ("train", "validation"):
                    key = f"{name}_{split}_prediction"
                    values = predict_costs(result["model"], data[f"{split}_inputs"])
                    predictions[key] = values
                    if not np.allclose(values, saved[key], rtol=1e-10, atol=1e-12):
                        raise ValueError(f"Reloaded saved-label predictions disagree: {key}")
                    prediction_checks.append(key)
                model_predictions[name] = predict_stable_grid(result["model"], grid)
                del result["model"]
            linear = interpolation_predictions(data, grid)["linear_log_cost"]["grid_prediction"].reshape(grid["shape"])
            model_predictions["linear_log_cost"] = np.where(grid["stable_mask"], linear, np.inf)
            model_predictions["stencil_run4_base"] = np.where(
                grid["stable_mask"], grid["stencil_run4_base_prediction"], np.inf)
            seed_maps = [model_predictions[f"seed_{seed}"] for seed in config["seeds"]]
            model_predictions["pointwise_seed_median"] = np.median(np.stack(seed_maps), axis=0)
            for name, prediction in model_predictions.items():
                key = f"{name}_grid_prediction"
                if key in saved.files:
                    if not np.allclose(prediction[grid["stable_mask"]], saved[key][grid["stable_mask"]], rtol=1e-10, atol=1e-12):
                        raise ValueError(f"Reloaded stable-grid predictions disagree: {name}")
                    prediction_checks.append(key)
                predictions[key] = prediction
                entry = models.setdefault(name, {"run_kind": "descriptive_seed_aggregate" if name == "pointwise_seed_median" else "baseline"})
                entry.update(
                    grid_stable=regression_metrics(grid["truth"], prediction, grid["stable_mask"]),
                    grid_core=regression_metrics(grid["truth"], prediction, grid["core_mask"]),
                    grid_ranking=ranking_metrics(grid["truth"], prediction, grid["stable_mask"], grid["inputs"]),
                    core_ranking=ranking_metrics(grid["truth"], prediction, grid["core_mask"], grid["inputs"]),
                    shape=shape_metrics(grid["truth"], prediction, grid["stable_mask"], grid["core_mask"], grid["inputs"]),
                )
                if name in saved_summary["models"]:
                    for split in ("grid_stable", "grid_core", "grid_ranking", "core_ranking"):
                        _compare_metrics(entry[split], saved_summary["models"][name][split], f"{name}.{split}")
        after = _snapshot(files)
        if before != after:
            raise ValueError("An original source artifact changed during the shape audit.")
        summary = {
            "schema_version": 1, "experiment": config["run_name"],
            "audit": {"passed": True, "verified_fit_count": len(specifications), "source_files_unchanged": True,
                      "source_file_count": len(before), "checkpoint_hashes_and_selection_losses_verified": True,
                      "saved_prediction_checks": prediction_checks, "training_performed": False, "simulations_performed": False},
            "benchmark": {"stable_count": 1946, "core_count": 697, "core_threshold": .003,
                          "shape": list(grid["shape"]), "source": grid["source"], "source_sha256": grid["source_sha256"]},
            "data": {"training_design_count": 80, "validation_design_count": 15,
                     "training_core_count": int(np.sum(data["train_cost"] < .003)),
                     "validation_core_count": int(np.sum(data["validation_cost"] < .003)),
                     **{name: np.asarray(data[name]).tolist() for name in
                        ("input_mean", "input_scale", "target_mean", "target_scale")}},
            "models": models,
            "definitions": {
                "low_cost_region_overlap": "Lowest 697 predicted costs among 1946 stable points versus 697 true-cost core points; rank based, not a fixed predicted-cost threshold",
                "top10_percent_overlap": "Lowest 195 predicted versus lowest 195 true costs among the stable points",
                "log_pearson": "Signed Pearson correlation between log true and log predicted cost, over valid positive predictions",
                "rank_ties": "Ascending flat grid index", "invalid_predictions": "Excluded from predicted low-cost sets and receive no overlap credit",
                "centroid_distance": "Distance between true/predicted region mean nominal ROCs; coarse location only, not a complete shape comparison",
                "core_ranking": "Oracle true-cost core restriction is a shape diagnostic, not a deployment selection rule",
                "capacity_probe": "Training-selected, extended budget, zero weight decay; distinct from the five validation-selected main fits",
                "selection": "No checkpoint or preferred seed is selected using these shape diagnostics",
                "benchmark_role": "Previously examined development grid, not a fresh independent test",
            },
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "summary.json").write_text(json.dumps(_safe(summary), indent=2, allow_nan=False) + "\n")
        np.savez_compressed(output_dir / "predictions.npz", **predictions)
        (output_dir / "source_hashes.json").write_text(json.dumps({"before": before, "after": after, "unchanged": True}, indent=2) + "\n")
        return summary
    finally:
        torch.set_num_threads(previous_threads)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    summary = audit_shape(args.config, args.output_dir)
    print(f"Shape audit passed for {summary['audit']['verified_fit_count']} completed fits; "
          f"{summary['audit']['source_file_count']} original files unchanged.")
    for name, model in summary["models"].items():
        print(name, json.dumps(model["shape"]))
    print(f"Shape audit outputs: {_path(args.output_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
