"""Audit saved stencil and pointwise online trajectories without running either model.

Only saved records, metadata, checkpoints, and simulation graphs are read.  The
objective is reconstructed with pure arithmetic; production cost logs are never
opened.  Restricted project-artifact loading rejects unlisted pickle globals.
"""

import argparse
import json
import math
from pathlib import Path

import h5py
import numpy as np
import torch

from .compare_runs import _cost_components, _paired_cost_record, _summarize
from .dataset import DIRECTIONS, REPO_ROOT, fingerprints, repo_path, write_csv, write_json


def cavity_g(itm_roc, etm_roc, length_m=3994.47):
    """Signed-ROC spherical-cavity G used by this repository's optical model."""
    return (1.0 + length_m / np.asarray(itm_roc)) * (1.0 - length_m / np.asarray(etm_roc))


def assert_recorded_cost(record, components):
    """Require near-machine-precision agreement, including the invalid sentinel."""
    recorded = float(record["cost"])
    computed = components["total_cost"]
    if computed is None:
        if not np.isposinf(recorded):
            raise ValueError("Invalid saved powers require infinite recorded cost.")
    elif not math.isclose(recorded, computed, rel_tol=1e-12, abs_tol=1e-14):
        raise ValueError(f"Recorded cost {recorded} disagrees with reconstructed {computed}.")


def shape_metrics(rows, threshold_w=0.0):
    """Count two-sided decreases separately from response sign accuracy."""
    grouped = {}
    for row in rows:
        grouped.setdefault(row["round"], {})[row["direction"]] = row
    result = {}
    for mirror in ("ITM", "ETM"):
        pairs = [(directions[f"{mirror}_plus"], directions[f"{mirror}_minus"])
                 for directions in grouped.values()
                 if f"{mirror}_plus" in directions and f"{mirror}_minus" in directions]
        true_flags = [all(row["delta_power"] < -threshold_w for row in pair) for pair in pairs]
        predicted_flags = [all(row["predicted_delta_power"] < -threshold_w for row in pair)
                           for pair in pairs]
        odd_true = [(plus["delta_power"] - minus["delta_power"]) / 2 for plus, minus in pairs]
        odd_pred = [(plus["predicted_delta_power"] - minus["predicted_delta_power"]) / 2
                    for plus, minus in pairs]
        even_true = [(plus["delta_power"] + minus["delta_power"]) / 2 for plus, minus in pairs]
        even_pred = [(plus["predicted_delta_power"] + minus["predicted_delta_power"]) / 2
                     for plus, minus in pairs]
        result[mirror] = {
            "groups": len(pairs), "threshold_w": threshold_w,
            "true_both_negative_count": sum(true_flags),
            "predicted_both_negative_count": sum(predicted_flags),
            "both_negative_classification_correct": sum(a == b for a, b in zip(true_flags, predicted_flags)),
            "both_negative_true_positive_count": sum(a and b for a, b in zip(true_flags, predicted_flags)),
            "odd_response_mae_w": float(np.mean(np.abs(np.array(odd_pred) - odd_true))) if pairs else None,
            "even_response_mae_w": float(np.mean(np.abs(np.array(even_pred) - even_true))) if pairs else None,
            "true_mean_abs_odd_w": float(np.mean(np.abs(odd_true))) if pairs else None,
            "true_mean_abs_even_w": float(np.mean(np.abs(even_true))) if pairs else None,
            "predicted_mean_abs_odd_w": float(np.mean(np.abs(odd_pred))) if pairs else None,
            "predicted_mean_abs_even_w": float(np.mean(np.abs(even_pred))) if pairs else None,
        }
    return result


def sign_metrics(rows, threshold_w):
    selected = [row for row in rows if row["direction"] != "nominal"
                and abs(row["delta_power"]) > threshold_w]
    correct = sum(np.sign(row["predicted_delta_power"]) == np.sign(row["delta_power"])
                  for row in selected)
    return {"threshold_w": threshold_w, "count": len(selected), "correct": int(correct),
            "accuracy": float(correct / len(selected)) if selected else None,
            "true_negative_count": sum(row["delta_power"] < 0 for row in selected),
            "true_positive_count": sum(row["delta_power"] > 0 for row in selected)}


def _load_saved(path):
    # Kept local so this module's numerical helpers can be imported independently.
    from .saved_artifacts import load_result
    return load_result(path)


def _graph_values(graph, detector):
    features = np.asarray([graph.nodes["ITM.p1.i"]["Rc"], graph.nodes["ETM.p1.i"]["Rc"],
                           graph.nodes["ITM.p1.i"]["q_re"], graph.nodes["ITM.p1.i"]["q_im"]], dtype=float)
    nodes = [node for node in graph.nodes if f"p_{node.replace('.', '_')}" == detector]
    if len(nodes) != 1:
        raise ValueError("Saved graph does not contain one requested detector.")
    power = float(complex(graph.nodes[nodes[0]]["pd"]).real)
    if not np.isfinite(features).all() or not math.isfinite(power) or power < 0:
        raise ValueError("Saved graph contains nonfinite features or invalid power.")
    return features, power


def verify_feedback_graphs(path, params, true_record):
    """Check exact raw float64 graph geometry/powers against original online data."""
    from .saved_artifacts import load_graph_bytes
    with h5py.File(path, "r") as handle:
        if set(handle) != {f"sim_{index}" for index in range(5)}:
            raise ValueError(f"Expected exactly one five-row feedback design in {path}.")
        if int(handle.attrs.get("design_group_size", 5)) != 5:
            raise ValueError("Feedback design-group size is not five.")
        rows = [_graph_values(load_graph_bytes(bytes(handle[f"sim_{index}"][()])),
                              true_record["pd_name"]) for index in range(5)]
    features = np.stack([row[0] for row in rows])
    actual_powers = np.asarray([row[1] for row in rows])
    expected_powers = np.asarray([true_record["powers"][direction] for direction in DIRECTIONS])
    if not np.allclose(actual_powers, expected_powers, rtol=1e-12, atol=1e-10):
        raise ValueError("Saved feedback graph powers disagree with original Finesse record.")
    expected_geometry = np.tile(np.asarray(params, dtype=float), (5, 1))
    step_i, step_e = true_record["delta"]
    expected_geometry[1, 0] += step_i
    expected_geometry[2, 0] -= step_i
    expected_geometry[3, 1] += step_e
    expected_geometry[4, 1] -= step_e
    if not np.allclose(features[:, :2], expected_geometry, rtol=1e-12, atol=1e-9):
        raise ValueError("Saved feedback graph geometry disagrees with exact recorded ROC steps.")
    valid_q = bool((features[:, 3] > 0).all()
                   and np.allclose(features[:, 2:], features[0, 2:], rtol=1e-10, atol=1e-8))
    g_values = cavity_g(features[:, 0], features[:, 1])
    return {"graph_count": 5, "valid_fixed_q": valid_q,
            "all_five_geometrically_stable": bool(((g_values > 0) & (g_values < 1)).all()),
            "g_nominal": float(g_values[0]), "g_min_five": float(g_values.min()),
            "g_max_five": float(g_values.max()),
            "q_input_real": float(features[0, 2]), "q_input_imag": float(features[0, 3]),
            "power_max_abs_graph_record_disagreement_w": float(np.abs(actual_powers - expected_powers).max())}


def saved_run_label(metadata):
    """Name a saved run from its recorded representation and experiment number."""
    settings = metadata["settings"]
    number = settings["experiment"]["run_number"]
    if isinstance(number, bool) or not isinstance(number, int) or number < 1:
        raise ValueError("Saved run number must be a positive integer.")
    if settings.get("surrogate_type") != "MLP":
        raise ValueError("This comparison requires saved MLP runs.")
    variant = settings.get("surrogate_variant", "pointwise")
    if variant not in ("stencil", "pointwise"):
        raise ValueError(f"Unknown saved MLP representation {variant!r}.")
    return f"{variant}_run{number}"


def without_scale_multiplier(settings):
    """Drop only the proposed intervention; retain all other training settings."""
    if isinstance(settings, dict):
        return {key: without_scale_multiplier(value) for key, value in settings.items()
                if key != "delta_scale_multiplier"}
    return settings


def saved_scale_controls(training):
    """Resolve pre-multiplier checkpoints as alpha=1 with their saved scale."""
    effective = float(training["delta_scale_w"])
    multiplier = float(training.get("delta_scale_multiplier", 1.0))
    reference = float(training.get("delta_scale_reference_w", effective))
    if not all(math.isfinite(value) and value > 0 for value in (effective, multiplier, reference)):
        raise ValueError("Saved response scales and multiplier must be positive and finite.")
    return {"delta_scale_w": effective, "delta_scale_multiplier": multiplier,
            "delta_scale_reference_w": reference,
            "scale_provenance": "recorded_reference_and_multiplier" if "delta_scale_multiplier" in training else "legacy_implicit_multiplier_one",
            "effective_scale_matches_reference_times_multiplier": math.isclose(effective, reference * multiplier, rel_tol=1e-12, abs_tol=1e-14)}


def read_run(root, label=None):
    root = repo_path(root)
    metadata_path = root / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    result_path = repo_path(metadata["files"]["final_result"])
    result = _load_saved(result_path)
    counts = [len(result[key]) for key in ("data", "evaluations_surrogate", "evaluations_finesse")]
    if not counts[0] or len(set(counts)) != 1:
        raise ValueError("Missing, empty, or misaligned original online records.")
    return {"root": root, "label": label or saved_run_label(metadata), "metadata": metadata, "result": result,
            "metadata_path": metadata_path, "result_path": result_path}


def analyze_online(run, threshold_w=0.1):
    rows, rounds, costs = [], [], []
    result, metadata = run["result"], run["metadata"]
    center = metadata["settings"]["training"]["base"].get("loss", {})
    objective = metadata["settings"]["objective"]
    fraction = objective["roc_perturbation_fraction"]
    cumulative_best = math.inf
    for number, (params, predicted_record, true_record) in enumerate(zip(
            result["data"], result["evaluations_surrogate"], result["evaluations_finesse"]), 1):
        params = np.asarray(params, dtype=float)
        if not np.array_equal(params, predicted_record["params"]) or not np.array_equal(params, true_record["params"]):
            raise ValueError("Original online powers are misassociated with selected geometry.")
        settings = {key: predicted_record[key] for key in ("cost_mode", "power_weight", "perturbation_weight")}
        if any(settings[key] != true_record[key] or settings[key] != objective[key] for key in settings):
            raise ValueError("Saved predicted/Finesse objective settings do not match metadata.")
        if predicted_record["delta"] != true_record["delta"] or not np.allclose(
                true_record["delta"], np.abs(params) * fraction, rtol=1e-12, atol=1e-12):
            raise ValueError("Saved original ROC steps do not match configured perturbation fraction.")
        graph_path = run["root"] / f"round{number}.h5"
        graph_check = verify_feedback_graphs(graph_path, params, true_record)
        pc = _cost_components(predicted_record["powers"], predicted_record["delta"], **settings)
        tc = _cost_components(true_record["powers"], true_record["delta"], **settings)
        assert_recorded_cost(predicted_record, pc)
        assert_recorded_cost(true_record, tc)
        for key, record in (("costs_surrogate", predicted_record), ("costs_finesse", true_record)):
            if len(result[key]) != len(result["data"]) or not np.isclose(
                    float(np.asarray(result[key][number - 1]).squeeze()), record["cost"], rtol=1e-12, atol=1e-14):
                raise ValueError("Top-level cost series disagrees with original detailed record.")
        common = {"run_label": run["label"], "round": number, "group_id": f"round:{number}:0",
                  "itm_roc": float(params[0]), "etm_roc": float(params[1]),
                  "model_path": predicted_record["model_path"], "checkpoint_round": number - 1,
                  "evaluation_role": "original_online_before_feedback", **settings}
        pred, true = predicted_record["powers"], true_record["powers"]
        current = []
        for direction in DIRECTIONS:
            dp, dt = float(pred[direction] - pred["nominal"]), float(true[direction] - true["nominal"])
            current.append({**common, "direction": direction, "power": float(true[direction]),
                            "predicted_power": float(pred[direction]), "power_error": float(pred[direction] - true[direction]),
                            "delta_power": dt, "predicted_delta_power": dp, "delta_error": dp - dt,
                            "valid_fixed_q_group": graph_check["valid_fixed_q"],
                            "sign_significant": direction != "nominal" and abs(dt) > threshold_w,
                            "sign_correct": bool(np.sign(dp) == np.sign(dt))})
        cost = _paired_cost_record(common["group_id"], pred, true, predicted_record["delta"], settings)
        costs.append(cost)
        local = _summarize(current, [cost], threshold_w, center)
        if tc["total_cost"] is not None:
            cumulative_best = min(cumulative_best, tc["total_cost"])
        round_data = {**common, **cost, **graph_check,
                      "nominal_power": float(true["nominal"]), "predicted_nominal_power": float(pred["nominal"]),
                      "nominal_power_error": float(pred["nominal"] - true["nominal"]),
                      "delta_mae": local["delta_mae"], "zero_response_delta_mae": local["true_mean_abs_delta"],
                      "sign_count": local["sign_count"], "sign_correct": local["sign_correct"],
                      "cumulative_best_true_full_cost": cumulative_best if math.isfinite(cumulative_best) else None,
                      "true_to_predicted_cost_ratio": tc["total_cost"] / pc["total_cost"] if pc["total_cost"] and tc["total_cost"] is not None else None,
                      "true_weighted_power_fraction": tc["weighted_power_cost"] / tc["total_cost"] if tc["total_cost"] else None,
                      "true_full_cost_optimistic": bool(pc["total_cost"] < tc["total_cost"]) if pc["total_cost"] is not None and tc["total_cost"] is not None else None,
                      "surrogate_cost_reconstruction_abs_error": abs(float(predicted_record["cost"]) - pc["total_cost"]) if pc["total_cost"] is not None else None,
                      "finesse_cost_reconstruction_abs_error": abs(float(true_record["cost"]) - tc["total_cost"]) if tc["total_cost"] is not None else None}
        for mirror in ("ITM", "ETM"):
            for prefix, values in (("true", true), ("predicted", pred)):
                plus = values[f"{mirror}_plus"] - values["nominal"]
                minus = values[f"{mirror}_minus"] - values["nominal"]
                round_data[f"{prefix}_{mirror}_both_negative"] = bool(plus < 0 and minus < 0)
                round_data[f"{prefix}_{mirror}_odd_w"] = float((plus - minus) / 2)
                round_data[f"{prefix}_{mirror}_even_w"] = float((plus + minus) / 2)
        rounds.append(round_data)
        rows.extend(current)
    summary = _summarize(rows, costs, threshold_w, center)
    valid = [row for row in rounds if row["true_total_cost"] is not None]
    best = min(valid, key=lambda row: row["true_total_cost"])
    summary.update({
        "round_count": len(rounds), "planned_round_count": metadata["settings"]["experiment"]["planned_rounds"],
        "completed_planned_rounds": len(rounds) == metadata["settings"]["experiment"]["planned_rounds"],
        "feedback_graph_count": sum(row["graph_count"] for row in rounds),
        "best_true_full_cost": best["true_total_cost"], "best_true_full_cost_round": best["round"],
        "best_round_record": best, "last_true_full_cost": rounds[-1]["true_total_cost"],
        "last_predicted_full_cost": rounds[-1]["predicted_total_cost"],
        "median_true_full_cost": float(np.median([row["true_total_cost"] for row in valid])),
        "minimum_nominal_power_w": min(row["nominal_power"] for row in rounds),
        "maximum_nominal_power_w": max(row["nominal_power"] for row in rounds),
        "zero_response_delta_mae_w": summary["true_mean_abs_delta"],
        "delta_mae_divided_by_zero_response_mae": summary["delta_mae"] / summary["true_mean_abs_delta"] if summary["true_mean_abs_delta"] else None,
        "sign_thresholds": {str(threshold): sign_metrics(rows, threshold) for threshold in (0.1, 0.001, 0.0001, 0.0)},
        "shape_metrics": shape_metrics(rows), "shape_metrics_1e4_w": shape_metrics(rows, 0.0001),
        "median_true_to_predicted_cost_ratio": float(np.median([row["true_to_predicted_cost_ratio"] for row in valid if row["true_to_predicted_cost_ratio"] is not None])),
        "median_true_weighted_power_fraction": float(np.median([row["true_weighted_power_fraction"] for row in valid])),
        "itm_range_m": [min(row["itm_roc"] for row in rounds), max(row["itm_roc"] for row in rounds)],
        "etm_range_m": [min(row["etm_roc"] for row in rounds), max(row["etm_roc"] for row in rounds)],
        "g_nominal_range": [min(row["g_nominal"] for row in rounds), max(row["g_nominal"] for row in rounds)],
        "all_five_geometrically_stable_groups": sum(row["all_five_geometrically_stable"] for row in rounds),
        "maximum_saved_cost_reconstruction_abs_error": max(max(row["surrogate_cost_reconstruction_abs_error"], row["finesse_cost_reconstruction_abs_error"]) for row in valid),
        "source_result": str(run["result_path"]), "segments": {},
    })
    for start in range(1, len(rounds) + 1, 10):
        end = min(start + 9, len(rounds))
        segment_rows = [row for row in rows if start <= row["round"] <= end]
        summary["segments"][f"rounds_{start}_{end}"] = _summarize(segment_rows, costs[start - 1:end], threshold_w, center)
    return rows, rounds, summary


def compare_controls(runs):
    """Report actual files and base-checkpoint controls, with differences explicit."""
    controls = {}
    for run in runs:
        files, settings = run["metadata"]["files"], run["metadata"]["settings"]
        checkpoint = torch.load(repo_path(files["base_checkpoint"]), map_location="cpu", weights_only=True)
        training = checkpoint["training_metadata"]
        base_path = repo_path(files["base_data"])
        sample_path = repo_path(files["initial_samples"])
        hashes = fingerprints([base_path, sample_path])
        with h5py.File(base_path, "r") as handle:
            base_count = len(handle)
            if set(handle) != {f"sim_{index}" for index in range(base_count)}:
                raise ValueError("Initial HDF5 graphs are noncontiguous.")
        train_rows = training["train_indices"]
        validation_rows = training["validation_indices"]
        if set(train_rows) & set(validation_rows) or set(train_rows) | set(validation_rows) != set(range(base_count)):
            raise ValueError("Base checkpoint split overlaps or omits initial rows.")
        for indices in (train_rows, validation_rows):
            if any(sum(index // 5 == group for index in indices) != 5 for group in {index // 5 for index in indices}):
                raise ValueError("Base checkpoint split separates a five-row design.")
        controls[run["label"]] = {
            "base_data_sha256": hashes[str(base_path)], "initial_samples_sha256": hashes[str(sample_path)],
            "base_hash_matches_checkpoint": hashes[str(base_path)] == training["base_data_sha256"],
            "base_hash_matches_metadata": hashes[str(base_path)] == settings["sampling"]["initial_data_reuse"]["base_data_sha256"],
            "initial_graph_count": base_count, "train_rows": len(train_rows), "validation_rows": len(validation_rows),
            "split_seed": training["split_seed"], "train_indices": train_rows, "validation_indices": validation_rows,
            **saved_scale_controls(training), "loss_config": training["loss_config"],
            "checkpoint_selection": training["checkpoint_selection"], "base_best_epoch": training["best_epoch"],
            "base_hyperparams": training["hyperparams"], "training_settings": settings["training"],
            "base_hyperparams_without_scale_multiplier": without_scale_multiplier(training["hyperparams"]),
            "training_settings_without_scale_multiplier": without_scale_multiplier(settings["training"]),
            "pso_settings": settings["pso"], "sampling_settings": settings["sampling"],
            "objective_settings": settings["objective"], "model_config": checkpoint["model_config"],
            "planned_round_count": settings["experiment"]["planned_rounds"],
            "surrogate_variant": settings.get("surrogate_variant", "pointwise"),
            "state_floating_dtypes": sorted({str(value.dtype) for value in checkpoint["state_dict"].values() if value.is_floating_point()}),
            "base_optimizer_updates_per_epoch": training.get("optimizer_updates_per_epoch", math.ceil(len(train_rows) / training["hyperparams"]["batch_size"])),
            "optimizer_update_count_source": "recorded_checkpoint" if "optimizer_updates_per_epoch" in training else "derived_from_scalar_row_batch_count",
        }
    target, reference = [controls[run["label"]] for run in runs]
    keys = ("base_data_sha256", "initial_samples_sha256", "initial_graph_count", "split_seed", "train_indices", "validation_indices",
            "delta_scale_w", "delta_scale_multiplier", "delta_scale_reference_w", "loss_config", "checkpoint_selection", "base_hyperparams", "training_settings", "pso_settings", "objective_settings", "base_optimizer_updates_per_epoch",
            "base_hyperparams_without_scale_multiplier", "training_settings_without_scale_multiplier",
            "sampling_settings", "model_config", "state_floating_dtypes", "planned_round_count", "surrogate_variant")
    same_representation = target["surrogate_variant"] == reference["surrogate_variant"]
    return {"runs": controls, "matches": {key: reference[key] == target[key] for key in keys},
            "comparison": {"target_label": runs[0]["label"], "reference_label": runs[1]["label"],
                           "same_representation": same_representation,
                           "effective_delta_scale_ratio_target_over_reference": target["delta_scale_w"] / reference["delta_scale_w"],
                           "delta_scale_multiplier_ratio_target_over_reference": target["delta_scale_multiplier"] / reference["delta_scale_multiplier"]},
            "interpretation": "Saved initial labels, split, sampling bounds, objective, lambda, nominal criterion, reference/effective scales, multiplier, recorded PSO schedule, architecture, precision and update budgets are checked individually. Legacy checkpoints have implicit multiplier one. Training controls with only the scale multiplier removed are compared separately from exact settings. "
            + ("Both runs use the same representation. " if same_representation else "The representation comparison changes inputs, outputs, precision and grouped minibatch composition together. ")
            + "Matching the PSO seed schedule does not establish identical initial swarm positions or adaptive trajectories; historical swarms are not saved or replayed here."}


def make_plots(output, all_rounds, all_rows, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for label in labels:
        rounds = [row for row in all_rounds if row["run_label"] == label]
        x = [row["round"] for row in rounds]
        axes[0, 0].plot(x, [row["true_total_cost"] for row in rounds], label=label)
        axes[0, 1].plot(x, [row["cumulative_best_true_full_cost"] for row in rounds], label=label)
        axes[1, 0].plot(x, [row["nominal_power_error"] for row in rounds], label=label)
        axes[1, 1].plot(x, [row["delta_mae"] for row in rounds], label=label)
        axes[1, 1].plot(x, [row["zero_response_delta_mae"] for row in rounds], linestyle="--", alpha=.6, label=f"{label}: zero response")
    for axis, title in zip(axes.flat, ("Finesse-verified winning cost", "Cumulative best verified cost", "Original nominal prediction error (W)", "Original response MAE (W)")):
        axis.set_title(title)
        axis.set_xlabel("Round")
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    axes[0, 0].set_yscale("log")
    axes[1, 1].set_yscale("log")
    figure.savefig(output / "online_cost_power.png", dpi=170)
    plt.close(figure)
    figure, axes = plt.subplots(4, 2, figsize=(13, 12), constrained_layout=True)
    for column, label in enumerate(labels):
        for row_index, direction in enumerate(DIRECTIONS[1:]):
            values = [row for row in all_rows if row["run_label"] == label and row["direction"] == direction]
            axes[row_index, column].plot([row["round"] for row in values], [row["delta_power"] * 1000 for row in values], label="Finesse")
            axes[row_index, column].plot([row["round"] for row in values], [row["predicted_delta_power"] * 1000 for row in values], label="Original prediction")
            axes[row_index, column].axhline(0, color="black", linewidth=.6)
            axes[row_index, column].set_title(f"{label}: {direction}")
            axes[row_index, column].set_ylabel("Signed response (mW)")
            axes[row_index, column].grid(alpha=.2)
            axes[row_index, column].legend(fontsize=8)
    figure.savefig(output / "online_responses.png", dpi=170)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, label in zip(axes, labels):
        rounds = [row for row in all_rounds if row["run_label"] == label]
        scatter = axis.scatter([row["itm_roc"] for row in rounds], [row["etm_roc"] for row in rounds], c=[row["round"] for row in rounds], cmap="viridis")
        axis.set_title(label)
        axis.set_xlabel("ITM ROC (m)")
        axis.set_ylabel("ETM ROC (m)")
        figure.colorbar(scatter, ax=axis, label="Round")
    figure.savefig(output / "online_geometry.png", dpi=170)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stencil-data", default="MLP/stencil/data/run1")
    parser.add_argument("--reference-data", default="MLP/data/run8")
    args = parser.parse_args(argv)
    output = repo_path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing analysis output {output}")
    runs = [read_run(args.stencil_data), read_run(args.reference_data)]
    if not runs[0]["label"].startswith("stencil_run"):
        raise ValueError("--stencil-data must identify a saved stencil run.")
    if runs[0]["label"] == runs[1]["label"]:
        raise ValueError("Target and reference must be different saved runs.")
    source_files = []
    for run in runs:
        files = run["metadata"]["files"]
        source_files.extend([run["metadata_path"], run["result_path"], repo_path(files["base_data"]),
                             repo_path(files["initial_samples"]), repo_path(files["base_checkpoint"])])
        source_files.extend(run["root"] / f"round{index}.h5" for index in range(1, len(run["result"]["data"]) + 1))
    before = fingerprints(source_files)
    online, all_rows, all_rounds = {}, [], []
    for run in runs:
        rows, rounds, online[run["label"]] = analyze_online(run)
        all_rows.extend(rows)
        all_rounds.extend(rounds)
    controls = compare_controls(runs)
    after = fingerprints(source_files)
    if before != after:
        raise RuntimeError("A source artifact changed during this analysis.")
    stencil, reference = (online[run["label"]] for run in runs)
    comparison = {"best_verified_cost_reduction_fraction": 1 - stencil["best_true_full_cost"] / reference["best_true_full_cost"],
                  "mean_verified_cost_reduction_fraction": 1 - stencil["true_full_cost_mean"] / reference["true_full_cost_mean"],
                  "last_verified_cost_reduction_fraction": 1 - stencil["last_true_full_cost"] / reference["last_true_full_cost"],
                  "target_label": runs[0]["label"], "reference_label": runs[1]["label"]}
    summary = {"online": online, "comparison": comparison, "controls": controls,
               "source_hashes_before_and_after_equal": True, "source_sha256": before,
               "limitations": ["Original online predictions are compared at each run's own selected geometries; response MAEs across trajectories do not isolate architecture accuracy.",
                               "This is one recorded PSO seed schedule per run, without repeated paired seeds; historical swarm positions are not saved or replayed here.",
                               ("Both runs use the same saved representation; the scale multiplier is the intervention and other recorded controls are audited separately."
                                if controls["comparison"]["same_representation"] else
                                "The stencil changes output representation, inputs, precision and grouped minibatches together; no saved float64 pointwise control was found or trained here."),
                               "Checkpoint final-round evaluation is retrospective because the final checkpoint has seen all forty feedback designs.",
                               "Analytic G checks describe geometric stability, not independent proof of lockability."]}
    output.mkdir(parents=True)
    write_json(output / "summary.json", summary)
    write_json(output / "controls.json", controls)
    write_csv(output / "online_rows.csv", all_rows)
    write_csv(output / "online_rounds.csv", all_rounds)
    metric_keys = ("round_count", "rows", "count", "valid_fixed_q_groups", "best_true_full_cost", "best_true_full_cost_round",
                   "true_full_cost_mean", "median_true_full_cost", "last_true_full_cost", "power_mae", "nominal_power_mae",
                   "delta_mae", "zero_response_delta_mae_w", "delta_mae_divided_by_zero_response_mae", "full_cost_mae",
                   "perturbation_cost_mae", "optimistic_cost_groups", "median_true_to_predicted_cost_ratio")
    write_csv(output / "comparison_metrics.csv", [{"run_label": label, **{key: metrics[key] for key in metric_keys}}
                                                  for label, metrics in online.items()])
    make_plots(output, all_rounds, all_rows, [run["label"] for run in runs])
    print(json.dumps({"output": str(output), "comparison": comparison,
                      "best_verified_costs": {label: metrics["best_true_full_cost"] for label, metrics in online.items()}}))


if __name__ == "__main__":
    main()
