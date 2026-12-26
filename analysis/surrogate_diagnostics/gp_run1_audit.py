"""Audit saved GP run1 artifacts without fitting, PSO, or new simulations.

Run from the repository root with the repository's ligoopt Python executable.
Checkpoints are opened only with allow_pickle=False; predictions and training
arrays are read as saved. Outputs live in outputs/gp_stencil_run1_audit.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.stats import spearmanr

from archive.GP.stencil.data import OUTPUT_NAMES, load_feedback, targets_from_powers
from archive.GP.stencil.evaluation import cost_shape_metrics, objective_costs, uncertainty_coverage

OUT = ROOT / "analysis/surrogate_diagnostics/outputs/gp_stencil_run1_audit"
DATA = ROOT / "archive/GP/stencil/data/run1"
MODELS = ROOT / "archive/GP/stencil/models/run1"
EVAL = ROOT / "analysis/surrogate_diagnostics/outputs/gp_stencil_run1"
POWER_NAMES = ("nominal", "ITM_plus", "ITM_minus", "ETM_plus", "ETM_minus")


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def plain(value):
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(plain(rows))


def validation_row(number, metrics):
    row = {"round": number, **{key: value for key, value in metrics.items()
                              if not isinstance(value, (dict, list))}}
    uncertainty = metrics["target_uncertainty"]
    row.update({"target_coverage_68": uncertainty["coverage_68_percent"],
                "target_coverage_95": uncertainty["coverage_95_percent"]})
    for name, item in uncertainty["per_output"].items():
        for key in ("mae", "rmse", "coverage_68_percent", "coverage_95_percent", "mean_latent_std"):
            row[f"{name}_{key}"] = item[key]
    return row


def grid_metrics(stage, saved):
    truth = saved["cached_finesse_cost"].ravel()
    pred = saved["plugin_cost"].ravel()
    eligible = saved["all_five_stable"].ravel() & np.isfinite(truth) & (truth > 0)
    full = cost_shape_metrics(truth, pred, eligible)
    rows = []
    for cohort, mask in (("all_five_stable", eligible), ("true_cost_lt_0.003", eligible & (truth < .003))):
        idx = np.flatnonzero(mask)
        true_order = idx[np.lexsort((idx, truth[idx]))]
        pred_order = idx[np.lexsort((idx, np.where(np.isfinite(pred[idx]), pred[idx], np.inf)))]
        k = min(50, len(idx))
        intersection = len(set(true_order[:k]) & set(pred_order[:k]))
        chosen = pred_order[0]
        finite = np.isfinite(pred[idx])
        error = pred[idx][finite] - truth[idx][finite]
        rank = int(1 + np.sum(truth[idx] < truth[chosen]))
        rows.append({"stage": stage, "cohort": cohort, "count": len(idx),
                     "finite_prediction_count": int(finite.sum()),
                     "cost_mae": float(np.mean(np.abs(error))),
                     "cost_median_absolute_error": float(np.median(np.abs(error))),
                     "cost_bias": float(np.mean(error)),
                     "mean_relative_error": float(np.mean(np.abs(error) / truth[idx][finite])),
                     "spearman": float(spearmanr(truth[idx], np.where(np.isfinite(pred[idx]), pred[idx], np.inf)).statistic),
                     "top50_overlap_count": intersection, "top50_overlap_fraction": intersection / k,
                     "selected_grid_index": int(chosen), "selected_itm_m": saved["inputs"][chosen, 0],
                     "selected_etm_m": saved["inputs"][chosen, 1], "selected_predicted_cost": pred[chosen],
                     "selected_true_cost": truth[chosen], "selected_true_rank": rank,
                     "true_minimum_cost": truth[true_order[0]],
                     "selected_absolute_gap": truth[chosen] - truth[true_order[0]],
                     "selected_relative_gap": truth[chosen] / truth[true_order[0]] - 1})
    return full, rows


def main():
    config_path = ROOT / "archive/GP/stencil/configs/run1.json"
    config = read_json(config_path)
    source_paths = [config_path, Path(__file__).resolve()]
    source_paths += [ROOT / value for value in config["sources"].values()]
    source_paths += [ROOT / config["paths"]["grid"]]
    source_paths += [path for directory in (DATA, MODELS, EVAL) for path in directory.rglob("*")
                     if path.is_file() and path.suffix in (".npz", ".json", ".h5", ".csv")]
    source_paths = sorted(set(source_paths))
    hashes_before = {str(path.relative_to(ROOT)): sha256(path) for path in source_paths}
    original_hash_checks = {key: sha256(ROOT / path) == config["expected_sha256"][key]
                            for key, path in config["sources"].items()}
    assert all(original_hash_checks.values()), "Original source hash mismatch"
    initial = archive(DATA / "initial_data.npz")
    base = archive(MODELS / "base_gp.npz")
    assert np.array_equal(base["X"], initial["train_x"])
    assert np.array_equal(base["Y"], initial["train_targets"], equal_nan=True)
    assert np.array_equal(base["mask"], initial["train_mask"])
    initial_costs = objective_costs(initial["train_powers"], initial["train_steps"])
    best_index = int(np.argmin(initial_costs))
    incumbent = float(initial_costs[best_index])
    initial_incumbent = {"cost": incumbent, "params": initial["train_x"][best_index],
                         "design_id": initial["train_ids"][best_index], "round": 0}
    rounds = [read_json(DATA / "rounds" / f"round{number}.json") for number in range(1, 41)]
    validation = [validation_row(0, read_json(DATA / "base_validation.json"))]
    online, checkpoint_rows, feedbacks = [], [], []
    x, y, mask = initial["train_x"], initial["train_targets"], initial["train_mask"]
    previous_path = MODELS / "base_gp.npz"
    min_separation = np.inf
    target_truth, target_mean, target_std = [], [], []
    for record in rounds:
        number, proposal, physical = record["round"], record["proposal"], record["physical_record"]
        checkpoint_path = MODELS / f"round{number}_gp.npz"
        feedback_path = DATA / f"round{number}.h5"
        feedback, feedback_manifest = load_feedback(feedback_path)
        checkpoint = archive(checkpoint_path)
        payload = json.loads(checkpoint["payload_json"].item())
        metadata = payload["metadata"]
        checks = {
            "checkpoint_hash_matches": sha256(checkpoint_path) == record["checkpoint_sha256"],
            "feedback_hash_matches": sha256(feedback_path) == record["feedback_sha256"],
            "feedback_manifest_hash_matches": feedback_manifest["source"]["sha256"] == record["feedback_sha256"],
            "proposal_parent_hash_matches": sha256(previous_path) == proposal["source_checkpoint_sha256"],
            "checkpoint_parent_hash_matches": sha256(previous_path) == metadata["previous_checkpoint_sha256"],
            "frozen_target_mean": np.array_equal(checkpoint["target_mean"], base["target_mean"]),
            "frozen_target_scale": np.array_equal(checkpoint["target_scale"], base["target_scale"]),
            "frozen_input_bounds": np.array_equal(checkpoint["input_bounds"], base["input_bounds"]),
            "validation_declared_excluded": metadata["validation_is_conditioning_data"] is False,
        }
        x = np.concatenate((x, feedback.x))
        y = np.concatenate((y, feedback.targets))
        mask = np.concatenate((mask, feedback.mask))
        checks.update({"conditioning_inputs_match": np.array_equal(checkpoint["X"], x),
                       "conditioning_targets_match": np.array_equal(checkpoint["Y"], y, equal_nan=True),
                       "conditioning_masks_match": np.array_equal(checkpoint["mask"], mask),
                       "training_count_matches": len(x) == record["training_designs"]})
        distances = np.linalg.norm(checkpoint["X"][:, None] - initial["validation_x"][None], axis=2)
        minimum = float(distances.min())
        min_separation = min(min_separation, minimum)
        checks["no_validation_coordinate_in_conditioning"] = minimum > 0
        assert all(checks.values()), f"Checkpoint/feedback audit failed at round {number}: {checks}"
        checkpoint_rows.append({"round": number, "training_designs": len(x),
                                "min_validation_separation_m": minimum, **checks})
        powers = np.array([physical["powers"][name] for name in POWER_NAMES])
        steps = np.array(physical["delta"])
        cost = float(objective_costs(powers[None], steps[None])[0])
        assert np.isclose(cost, physical["cost"], rtol=1e-12, atol=1e-14)
        assert np.allclose(feedback.powers[0], powers, rtol=1e-12, atol=1e-12)
        incumbent = min(incumbent, cost)
        true_targets, _ = targets_from_powers(powers[None])
        target_truth.append(true_targets[0])
        target_mean.append(proposal["target_mean"])
        target_std.append(proposal["target_std"])
        row = {"round": number, "training_designs": len(x),
               "accepted_for_training": record["accepted_for_training"],
               "itm_m": physical["params"][0], "etm_m": physical["params"][1],
               "true_cost": cost, "recorded_cost": physical["cost"],
               "cost_recompute_absolute_error": abs(cost - physical["cost"]),
               "verified_incumbent_cost": incumbent,
               **{key: proposal[key] for key in ("selection_rule", "expected_improvement", "cost_at_mean_targets",
                   "sampled_cost_q10", "sampled_cost_q90", "sampled_cost_median", "valid_sample_fraction")},
               "below_sampled_q10": cost < proposal["sampled_cost_q10"],
               "within_sampled_q10_q90": proposal["sampled_cost_q10"] <= cost <= proposal["sampled_cost_q90"],
               "above_sampled_q90": cost > proposal["sampled_cost_q90"],
               "plugin_error": proposal["cost_at_mean_targets"] - cost,
               "sampled_median_error": proposal["sampled_cost_median"] - cost}
        online.append(row)
        validation.append(validation_row(number, record["validation"]))
        feedbacks.append(feedback_manifest)
        previous_path = checkpoint_path
    grid, grid_rows, saved_summaries = {}, [], {}
    for stage in ("base", "final"):
        saved_summaries[stage] = read_json(EVAL / stage / "summary.json")
        grid[stage], rows = grid_metrics(stage, archive(EVAL / stage / "predictions.npz"))
        grid_rows.extend(rows)
        for key in ("global_spearman", "core_spearman", "global_cost_mae_finite_only", "core_cost_mae_finite_only"):
            assert np.isclose(grid[stage][key], saved_summaries[stage]["grid"]["shape"][key])
    true = np.array([row["true_cost"] for row in online])
    predicted = np.array([row["cost_at_mean_targets"] for row in online])
    median = np.array([row["sampled_cost_median"] for row in online])
    best_online = rounds[int(np.argmin(true))]["best_online"]
    counts = {rule: sum(row["selection_rule"] == rule for row in online)
              for rule in sorted(set(row["selection_rule"] for row in online))}
    hashes_after = {str(path.relative_to(ROOT)): sha256(path) for path in source_paths}
    assert hashes_before == hashes_after, "Source artifacts changed during read-only audit"
    summary = {
        "schema_version": 1,
        "scope": "saved_artifact_audit_no_fitting_no_PSO_no_new_simulations",
        "provenance": {"source_file_count": len(source_paths), "source_hashes_unchanged": True,
                       "original_source_hash_checks": original_hash_checks,
                       "source_sha256_before": hashes_before, "source_sha256_after": hashes_after},
        "checkpoint_chain": {"round_count": len(rounds), "verified_link_count": len(checkpoint_rows),
                             "initial_training_designs": len(initial["train_x"]), "final_training_designs": len(x),
                             "validation_designs": len(initial["validation_x"]),
                             "all_checkpoint_checks_passed": True,
                             "minimum_conditioning_to_validation_distance_m": min_separation,
                             "all_targets_observed": bool(mask.all())},
        "online": {"attempts": len(rounds), "accepted": sum(row["accepted_for_training"] for row in online),
                   "selection_counts": counts, "initial_incumbent": initial_incumbent,
                   "best_online": best_online, "best_verified": rounds[-1]["best_verified"],
                   "improved_initial_incumbent": bool(true.min() < initial_costs.min()),
                   "best_online_relative_gap_to_initial_incumbent": true.min() / initial_costs.min() - 1,
                   "true_cost_min": true.min(), "true_cost_median": np.median(true), "true_cost_max": true.max(),
                   "plugin_cost_mae": np.mean(np.abs(predicted - true)),
                   "plugin_cost_bias": np.mean(predicted - true),
                   "plugin_cost_median_absolute_error": np.median(np.abs(predicted - true)),
                   "sampled_median_cost_mae": np.mean(np.abs(median - true)),
                   "sampled_median_overprediction_count": int(np.sum(median > true)),
                   "below_q10_count": sum(row["below_sampled_q10"] for row in online),
                   "within_q10_q90_count": sum(row["within_sampled_q10_q90"] for row in online),
                   "above_q90_count": sum(row["above_sampled_q90"] for row in online),
                   "empirical_q10_q90_coverage": np.mean([row["within_sampled_q10_q90"] for row in online]),
                   "maximum_cost_recompute_error": max(row["cost_recompute_absolute_error"] for row in online),
                   "target_prequential_coverage": uncertainty_coverage(target_truth, target_mean, target_std),
                   "coverage_scope": "adaptive_online_candidates; descriptive_not_a_calibration_guarantee"},
        "validation": {"base": saved_summaries["base"]["validation"],
                       "final": saved_summaries["final"]["validation"],
                       "best_cost_mae_round": min(validation, key=lambda row: row["full_cost_mae"])["round"],
                       "best_cost_mae": min(row["full_cost_mae"] for row in validation)},
        "training": {stage: saved_summaries[stage]["training"] for stage in ("base", "final")},
        "grid": {"shape": grid, "rows": grid_rows,
                 "benchmark_role": "previously_examined_development_grid; not_independent_holdout"},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "online_rounds.csv", online)
    write_csv(OUT / "validation_by_round.csv", validation)
    write_csv(OUT / "grid_metrics.csv", grid_rows)
    write_csv(OUT / "checkpoint_chain.csv", checkpoint_rows)
    (OUT / "summary.json").write_text(json.dumps(plain(summary), indent=2, allow_nan=False) + "\n")
    print(json.dumps(plain({"checkpoint_chain": summary["checkpoint_chain"], "online": summary["online"],
                            "grid": grid_rows}), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
