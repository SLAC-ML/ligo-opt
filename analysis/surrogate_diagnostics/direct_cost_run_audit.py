"""Audit completed direct-cost fits and evaluate the saved capacity checkpoint.

This reads trusted local checkpoints and cached Finesse labels. It never trains,
simulates, traces beams, or changes the original experiment artifacts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from analysis.direct_cost_mlp import _completed_fit, load_config, predict_stable_grid
from archive.MLP.direct_cost.dataset import prepare_data
from archive.MLP.direct_cost.evaluation import load_grid_benchmark, ranking_metrics, regression_metrics
from archive.MLP.direct_cost.training import predict_costs


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "archive/MLP/direct_cost/configs/run1.json"
DEFAULT_OUTPUT = REPO_ROOT / "analysis/surrogate_diagnostics/outputs/direct_cost_run1_audit"


def _path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _snapshot(paths):
    return {str(path): _sha256(path) for path in sorted(set(paths))}


def _safe(value):
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _safe(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else str(float(value))
    return value


def _compare_metrics(actual, expected, label):
    """Compare reported numeric fields without depending on dictionary order."""
    for name, value in actual.items():
        if name not in expected:
            raise ValueError(f"Missing saved metric: {label}.{name}")
        reference = expected[name]
        if isinstance(value, dict):
            _compare_metrics(value, reference, f"{label}.{name}")
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            if not np.isclose(value, reference, rtol=1e-10, atol=1e-12, equal_nan=True):
                raise ValueError(f"Saved metric changed: {label}.{name}")
        elif value != reference:
            raise ValueError(f"Saved metric changed: {label}.{name}")


def audit_run(config_path=DEFAULT_CONFIG, output_dir=DEFAULT_OUTPUT):
    """Verify all completed fits, then save independent metrics and predictions."""
    config_path, output_dir = _path(config_path), _path(output_dir)
    config = load_config(config_path)
    data_dir = _path(config["paths"]["data_dir"])
    model_dir = _path(config["paths"]["models_dir"])
    saved_output = _path(config["paths"]["output_dir"])
    grid_path = _path(config["paths"]["grid"])
    sources = [_path(value) for value in config["sources"].values()]
    files = [config_path, grid_path, saved_output / "summary.json", saved_output / "predictions.npz"]
    files += sources + [path for folder in (data_dir, model_dir) for path in folder.rglob("*") if path.is_file()]
    before = _snapshot(files)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        data = prepare_data(config, repo_root=REPO_ROOT)
        grid = load_grid_benchmark(path=grid_path)
        frozen = json.loads((data_dir / "manifest.json").read_text())
        digest = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if (frozen["config"] != config or frozen["configuration_sha256"] != digest
                or frozen["source_manifest"] != data["manifest"]):
            raise ValueError("Prepared run manifest differs from verified sources/configuration.")
        if json.loads((data_dir / "run_config.json").read_text()) != config:
            raise ValueError("Prepared run configuration changed.")
        if frozen["benchmark"]["source_sha256"] != grid["source_sha256"]:
            raise ValueError("The frozen cached benchmark changed.")
        with np.load(data_dir / "targets.npz", allow_pickle=False) as archived:
            for name in archived.files:
                if not np.array_equal(archived[name], np.asarray(data[name])):
                    raise ValueError(f"Prepared target array changed: {name}")
        with (data_dir / "targets.csv").open(newline="") as stream:
            csv_records = list(csv.DictReader(stream))
        records = data["train_records"] + data["validation_records"]
        expected_records = [{key: json.dumps(value) if isinstance(value, (list, dict)) else str(value)
                             for key, value in record.items()} for record in records]
        if csv_records != expected_records:
            raise ValueError("Prepared target CSV differs from verified saved labels.")
        saved_summary = json.loads((saved_output / "summary.json").read_text())
        fits, diagnostics, prediction_checks, predictions = {}, {}, [], {
            "grid_inputs": grid["inputs"], "truth": grid["truth"],
            "stable_mask": grid["stable_mask"], "core_mask": grid["core_mask"],
            "training_inputs": data["train_inputs"], "training_truth": data["train_cost"],
            "validation_inputs": data["validation_inputs"], "validation_truth": data["validation_cost"],
        }
        specifications = [(f"seed_{seed}", f"seed{seed}", seed, config["training"], "validation", "main")
                          for seed in config["seeds"]]
        probe = config["capacity_probe"]
        if probe["enabled"]:
            specifications.append(("capacity_probe", "capacity_probe", probe["seed"],
                                   {**config["training"], "epochs": probe["epochs"], "weight_decay": 0.},
                                   "training", "capacity_probe"))
        with np.load(saved_output / "predictions.npz", allow_pickle=False) as saved_predictions:
            for name, folder, seed, settings, selection, kind in specifications:
                result = _completed_fit(data, settings, seed, model_dir / folder,
                                        torch.device("cpu"), selection, kind)
                history = result["history"]
                if any(row["epoch"] != index + 1 or row["optimizer_steps"] != (index + 1) * settings["updates_per_epoch"]
                       for index, row in enumerate(history)):
                    raise ValueError(f"History epoch/update sequence changed: {name}")
                if not result["fresh_weights"] or result["grid_used_for_selection"]:
                    raise ValueError(f"Fresh-weight or checkpoint-selection contract changed: {name}")
                train_prediction = predict_costs(result["model"], data["train_inputs"])
                validation_prediction = predict_costs(result["model"], data["validation_inputs"])
                grid_prediction = predict_stable_grid(result["model"], grid)
                local_predictions = {"train": train_prediction, "validation": validation_prediction,
                                     "grid": grid_prediction}
                for split, values in local_predictions.items():
                    key = f"{name}_{split}_prediction"
                    predictions[key] = values
                    if key in saved_predictions.files:
                        reference = saved_predictions[key]
                        if not np.allclose(values, reference, rtol=1e-10, atol=1e-12, equal_nan=True):
                            raise ValueError(f"Reloaded predictions disagree with saved results: {key}")
                        finite = np.isfinite(values) & np.isfinite(reference)
                        prediction_checks.append({"array": key, "maximum_absolute_difference":
                                                  float(np.max(np.abs(values[finite] - reference[finite])))})
                fit = {
                    "seed": seed, "selection": selection, "run_kind": kind,
                    "best_epoch": result["best_epoch"], "best_standardized_log_mse": result["best_score"],
                    "settings": settings, "completed_epochs": result["completed_epochs"],
                    "completed_optimizer_steps": result["completed_optimizer_steps"],
                    "checkpoint_sha256": result["checkpoint_sha256"], "recorded_training_device": result["device"],
                    "training": regression_metrics(data["train_cost"], train_prediction),
                    "validation": regression_metrics(data["validation_cost"], validation_prediction),
                    "training_core": regression_metrics(data["train_cost"], train_prediction, data["train_cost"] < .003),
                    "validation_core": regression_metrics(data["validation_cost"], validation_prediction, data["validation_cost"] < .003),
                    "grid_stable": regression_metrics(grid["truth"], grid_prediction, grid["stable_mask"]),
                    "grid_core": regression_metrics(grid["truth"], grid_prediction, grid["core_mask"]),
                    "grid_ranking": ranking_metrics(grid["truth"], grid_prediction, grid["stable_mask"], grid["inputs"]),
                    "core_ranking": ranking_metrics(grid["truth"], grid_prediction, grid["core_mask"], grid["inputs"]),
                }
                reference = saved_summary["capacity_probe"] if kind == "capacity_probe" else saved_summary["models"][name]
                for split in ("training", "validation", "grid_stable", "grid_core", "grid_ranking", "core_ranking"):
                    if split in reference:
                        _compare_metrics(fit[split], reference[split], f"{name}.{split}")
                fits[name] = fit
                selected = history[result["best_epoch"] - 1]
                minimum_training = min(history, key=lambda row: row["training_loss"])
                last = history[-1]
                diagnostics[name] = {
                    "selected_epoch": result["best_epoch"], "minimum_training_epoch": minimum_training["epoch"],
                    "last_epoch": last["epoch"], "selected_training_log_mse": selected["training_log_mse"],
                    "selected_validation_log_mse": selected["validation_log_mse"],
                    "minimum_training_log_mse": minimum_training["training_log_mse"],
                    "last_training_log_mse": last["training_log_mse"], "last_validation_log_mse": last["validation_log_mse"],
                    "invalid_training_predictions_over_history": max(row["training_invalid_cost_count"] for row in history),
                    "invalid_validation_predictions_over_history": max(row["validation_invalid_cost_count"] for row in history),
                }
                del result["model"]
        outliers = []
        if "capacity_probe" in fits:
            actual = data["validation_cost"]
            predicted = predictions["capacity_probe_validation_prediction"]
            relative = np.abs(predicted / actual - 1.)
            for index in np.argsort(-relative, kind="stable"):
                record = data["validation_records"][int(index)]
                outliers.append({"design_id": record["design_id"], "source_design_index": record["source_design_index"],
                                 "input_rocs_m": record["input_rocs_m"], "true_cost": float(actual[index]),
                                 "predicted_cost": float(predicted[index]), "relative_error": float(relative[index]),
                                 "fraction_of_summed_relative_error": float(relative[index] / relative.sum())})
        after = _snapshot(files)
        if before != after:
            raise ValueError("An original source/result file changed during the audit.")
        summary = {
            "schema_version": 1, "experiment": config["run_name"],
            "audit": {"passed": True, "verified_fit_count": len(fits), "source_files_unchanged": True,
                      "source_file_count": len(before), "source_hashes_verified": True, "fixed_split_verified": True,
                      "prepared_targets_verified": True, "whole_histories_verified": True,
                      "checkpoint_hashes_verified": True, "reloaded_selection_losses_verified": True,
                      "saved_prediction_checks": prediction_checks, "training_performed": False,
                      "simulations_performed": False, "reserved_evaluation_labels_loaded": False},
            "data": {"training_design_count": len(data["train_cost"]), "validation_design_count": len(data["validation_cost"]),
                     "training_core_count": int(np.sum(data["train_cost"] < .003)),
                     "validation_core_count": int(np.sum(data["validation_cost"] < .003)),
                     "core_true_cost_threshold": .003, "grid_stable_count": int(grid["stable_mask"].sum()),
                     "grid_core_count": int(grid["core_mask"].sum()), "target_mean": data["target_mean"],
                     "target_scale": data["target_scale"], "source_manifest": data["manifest"]},
            "fits": fits, "validation_outliers": outliers,
            "checkpoint_selection_diagnostics": diagnostics,
            "interpretation_limits": {
                "benchmark_role": "Previously examined development benchmark; not a fresh independent test",
                "capacity_probe": "Training-selected extended-budget zero-weight-decay fit; not a matched-budget main repeat",
                "core_ranking": "Oracle true-cost core restriction is a diagnostic, not an available deployment selection rule",
                "checkpoint_or_seed_selection_using_grid": False,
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
    summary = audit_run(args.config, args.output_dir)
    print(f"Audit passed: {summary['audit']['verified_fit_count']} completed fits; original source files unchanged.")
    probe = summary["fits"].get("capacity_probe")
    if probe:
        print("Capacity-probe grid minimum:", json.dumps(probe["grid_ranking"]["selected_minimum"]))
    print(f"Audit outputs: {_path(args.output_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
