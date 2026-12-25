"""Read-only audit of the all-five-stable stencil experiment and saved controls.

Reconstructs original online predictions and Finesse costs from saved records;
does not run the optical model, train a network, or launch PSO.
"""

import argparse
import json
import math
from pathlib import Path

import h5py
import numpy as np
import torch

from .dataset import DIRECTIONS, fingerprints, repo_path, write_csv, write_json
from .saved_artifacts import load_graph_bytes
from .stencil_run_audit import (
    _graph_values, analyze_online, cavity_g, compare_controls, read_run,
    saved_scale_controls,
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def checkpoint_paths(run):
    files = run["metadata"]["files"]
    return [repo_path(files["base_checkpoint"])] + [
        repo_path(files["finetune_checkpoint_template"].format(number))
        for number in range(1, len(run["result"]["data"]) + 1)
    ]


def strict_geometry_mask(geometry, length_m):
    """Independent raw-geometry check; a whole five-row group is eligible."""
    geometry = np.asarray(geometry, dtype=float)
    if geometry.ndim != 3 or geometry.shape[1:] != (5, 2):
        raise ValueError("Geometry must have shape (groups, five, two).")
    with np.errstate(divide="ignore", invalid="ignore"):
        g = cavity_g(geometry[:, :, 0], geometry[:, :, 1], length_m)
    return (np.isfinite(g) & (g > 0) & (g < 1)).all(axis=1), g


def verify_eligibility(training, mask):
    """Detect changed masks, split membership, or incomplete whole-group counts."""
    mask = np.asarray(mask, dtype=bool)
    _require(training["base_stability_mask"] == mask.tolist(), "Saved base stability mask disagrees with raw geometries.")
    for role in ("train", "validation"):
        original = training[f"{role}_group_indices"]
        eligible = [index for index in original if mask[index]]
        excluded = [index for index in original if not mask[index]]
        _require(training[f"eligible_{role}_group_indices"] == eligible,
                 f"Eligible {role} split disagrees with geometry.")
        _require(training[f"excluded_{role}_group_indices"] == excluded,
                 f"Excluded {role} split disagrees with geometry.")
        _require(training[f"eligible_base_{role}_group_count"] == len(eligible),
                 f"Eligible {role} count disagrees with geometry.")
        _require(training[f"excluded_base_{role}_group_count"] == len(excluded),
                 f"Excluded {role} count disagrees with geometry.")


def _raw_base_geometry(run):
    path = repo_path(run["metadata"]["files"]["base_data"])
    detector = run["metadata"]["settings"]["objective"]["detector"]
    with h5py.File(path, "r") as handle:
        _require(len(handle) == 500, "Expected the complete original 500-row base dataset.")
        values = [_graph_values(load_graph_bytes(bytes(handle[f"sim_{index}"][()])), detector)
                  for index in range(len(handle))]
    geometry = np.stack([features[:2] for features, _ in values]).reshape(-1, 5, 2)
    powers = np.array([power for _, power in values]).reshape(-1, 5)
    fraction = run["metadata"]["settings"]["objective"]["roc_perturbation_fraction"]
    expected = np.repeat(geometry[:, :1, :], 5, axis=1)
    steps = np.abs(geometry[:, 0, :]) * fraction
    expected[:, 1, 0] += steps[:, 0]
    expected[:, 2, 0] -= steps[:, 0]
    expected[:, 3, 1] += steps[:, 1]
    expected[:, 4, 1] -= steps[:, 1]
    _require(np.allclose(geometry, expected, rtol=1e-12, atol=1e-9),
             "Initial graph geometries disagree with the five-row perturbation convention.")
    return geometry, powers


def _without_intervention(value):
    if isinstance(value, dict):
        return {key: _without_intervention(item) for key, item in value.items()
                if key not in ("stability_policy", "cavity_length_m", "reference_checkpoint")}
    return value


def audit_controls(target, reference, hashes):
    """Verify frozen preprocessing and every saved run3 training stage."""
    paired = compare_controls([target, reference])
    for key in ("base_data_sha256", "initial_samples_sha256", "initial_graph_count", "split_seed",
                "train_indices", "validation_indices", "sampling_settings", "model_config", "state_floating_dtypes"):
        _require(paired["matches"][key], f"Run2 experimental control changed: {key}.")
    for label, values in paired["runs"].items():
        _require(values["base_hash_matches_checkpoint"] and values["base_hash_matches_metadata"],
                 f"Base data provenance mismatch for {label}.")
    target_base = torch.load(checkpoint_paths(target)[0], map_location="cpu", weights_only=True)
    reference_base = torch.load(checkpoint_paths(reference)[0], map_location="cpu", weights_only=True)
    base = target_base["training_metadata"]
    ref = reference_base["training_metadata"]
    settings = target["metadata"]["settings"]
    ref_settings = reference["metadata"]["settings"]
    length = settings["objective"]["cavity_length_m"]
    _require(settings["objective"]["stability_policy"] == "all_five", "Run3 objective must require all five stable geometries.")
    _require(settings["pso"] == ref_settings["pso"], "Recorded PSO controls changed from run2.")
    _require(settings["pso"]["round_seeds"] == list(range(1730, 1770)), "Unexpected recorded PSO seed schedule.")
    _require(_without_intervention(settings["training"]) == ref_settings["training"],
             "Non-intervention training settings changed from run2.")
    _require(_without_intervention(settings["objective"]) == ref_settings["objective"],
             "Non-intervention objective settings changed from run2.")
    for key in ("base_data_sha256", "split_seed", "train_indices", "validation_indices",
                "train_group_indices", "validation_group_indices", "loss_config", "checkpoint_selection"):
        _require(base[key] == ref[key], f"Frozen base control changed: {key}.")
    _require(saved_scale_controls(base) == saved_scale_controls(ref), "Response scale controls changed from run2.")
    geometry, powers = _raw_base_geometry(target)
    mask, g = strict_geometry_mask(geometry, length)
    verify_eligibility(base, mask)
    reference_path = checkpoint_paths(reference)[0]
    _require(repo_path(base["reference_checkpoint"]) == reference_path, "Reference checkpoint is not run2 base.")
    _require(base["reference_checkpoint_sha256"] == hashes[str(reference_path)], "Reference checkpoint hash mismatch.")
    for name in ("input_mean", "input_scale"):
        _require(torch.equal(target_base["state_dict"][name], reference_base["state_dict"][name]),
                 f"Base {name} differs from run2 reference.")
    stage_rows = []
    for number, path in enumerate(checkpoint_paths(target)):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        t = checkpoint["training_metadata"]
        _require(t["current_round"] == number, "Checkpoint round metadata mismatch.")
        _require(checkpoint["model_config"] == reference_base["model_config"], "Architecture or dtype changed.")
        _require(all(tensor.dtype == torch.float64 for tensor in checkpoint["state_dict"].values()
                     if tensor.is_floating_point()), "Checkpoint floating-state precision changed.")
        _require(t["stability_policy"] == "all_five" and t["cavity_length_m"] == length,
                 "Checkpoint stability policy changed.")
        verify_eligibility(t, mask)
        for key in ("train_indices", "validation_indices", "split_seed", "loss_config", "checkpoint_selection",
                    "reference_checkpoint", "reference_checkpoint_sha256", "normalization_policy"):
            _require(t[key] == base[key], f"Frozen stage control changed: {key}.")
        _require(saved_scale_controls(t) == saved_scale_controls(base), "Frozen stage response scales changed.")
        for name in ("input_mean", "input_scale"):
            _require(torch.equal(checkpoint["state_dict"][name], target_base["state_dict"][name]),
                     f"Stage normalization changed: {name}.")
        reference_rows = 400 + 5 * number
        expected_steps = math.ceil(reference_rows / 32)
        expected_epochs = 1000 if number == 0 else 20
        _require(t["reference_training_row_count"] == reference_rows, "Reference update row count changed.")
        _require(t["optimizer_updates_per_epoch"] == expected_steps, "Optimizer updates per epoch changed.")
        _require(t["optimizer_update_count"] == expected_steps * expected_epochs, "Total optimizer update count changed.")
        _require(t["training_row_count"] == 315 + 5 * number and t["validation_row_count"] == 75,
                 "Effective fit/validation row counts disagree with eligible groups.")
        if number:
            previous = checkpoint_paths(target)[number - 1]
            _require(t["previous_checkpoint_filename"] == previous.name, "Checkpoint chain filename changed.")
            _require(t["base_checkpoint_sha256"] == hashes[str(checkpoint_paths(target)[0])], "Base checkpoint provenance changed.")
            _require(t["newest_round_weight"] == 100, "Newest feedback weight changed.")
            _require(t["replay_rounds"] == list(range(1, number)), "Feedback replay schedule changed.")
            for round_number in range(1, number + 1):
                key = str(round_number)
                source = target["root"] / f"round{round_number}.h5"
                _require(t["round_data_sha256"][key] == hashes[str(source)], "Feedback source hash mismatch.")
                _require(t["round_data_counts"][key] == t["round_eligible_data_counts"][key] == 5,
                         "Feedback row eligibility mismatch.")
                _require(t["round_stability_eligibility"][key]["stability_mask"] == [True],
                         "Feedback group eligibility mismatch.")
        stage_rows.append({"checkpoint_round": number, "path": str(path), "best_epoch": t["best_epoch"],
                           "best_selection_score": t["best_selection_score"], "training_rows": t["training_row_count"],
                           "validation_rows": t["validation_row_count"], "reference_training_rows": reference_rows,
                           "optimizer_updates_per_epoch": expected_steps,
                           "optimizer_update_count": t["optimizer_update_count"],
                           "delta_scale_w": t["delta_scale_w"], "newest_round_weight": t.get("newest_round_weight"),
                           "frozen_preprocessing_verified": True, "eligible_split_verified": True})
    stable_zero_rows = int(((powers == 0) & mask[:, None]).sum())
    return {"paired_run2_controls": paired, "all_41_checkpoint_stages_verified": len(stage_rows) == 41,
            "non_intervention_training_settings_match_run2": True, "non_intervention_objective_settings_match_run2": True,
            "pso_settings_match_run2": True, "all_stage_input_normalization_exactly_frozen": True,
            "all_stage_response_scales_exactly_frozen": True, "all_stage_original_splits_and_masks_verified": True,
            "total_optimizer_updates": sum(row["optimizer_update_count"] for row in stage_rows),
            "base_group_count": len(mask), "eligible_base_group_count": int(mask.sum()),
            "excluded_base_group_count": int((~mask).sum()), "eligible_training_group_count": 63,
            "eligible_validation_group_count": 15, "stable_zero_power_rows_retained": stable_zero_rows,
            "eligible_all_five_g_range": [float(g[mask].min()), float(g[mask].max())],
            "reference_checkpoint_sha256": hashes[str(reference_path)],
            "input_mean": target_base["state_dict"]["input_mean"].tolist(),
            "input_scale": target_base["state_dict"]["input_scale"].tolist(),
            **saved_scale_controls(base)}, stage_rows


def comparison_metrics(target, reference):
    keys = ("best_true_full_cost", "true_full_cost_mean", "median_true_full_cost", "last_true_full_cost",
            "nominal_power_mae", "delta_mae", "full_cost_mae", "perturbation_cost_mae")
    return {"percent_change_run3_relative_to_reference": {
        key: 100 * (target[key] / reference[key] - 1) for key in keys if reference.get(key)
    }, "online_comparison_is_paired": False,
            "interpretation": "Each adaptive run selects its own geometries. Percent changes describe these trajectories; they do not isolate pointwise prediction accuracy."}


def make_plots(output, all_rounds, all_rows, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for label in labels:
        rows = [row for row in all_rounds if row["run_label"] == label]
        x = [row["round"] for row in rows]
        axes[0, 0].plot(x, [row["true_total_cost"] for row in rows], label=label)
        axes[0, 1].plot(x, [row["cumulative_best_true_full_cost"] for row in rows], label=label)
        axes[1, 0].plot(x, [row["nominal_power_error"] for row in rows], label=label)
        axes[1, 1].plot(x, [row["delta_mae"] for row in rows], label=label)
        axes[1, 1].plot(x, [row["zero_response_delta_mae"] for row in rows], "--", alpha=.55, label=f"{label}: zero response")
    titles = ("Finesse-verified online full cost", "Cumulative best verified cost", "Original nominal error (W)", "Original response MAE (W)")
    for axis, title in zip(axes.flat, titles):
        axis.set(title=title, xlabel="Round")
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    axes[1, 1].set_yscale("log")
    figure.savefig(output / "online_cost_power.png", dpi=170)
    plt.close(figure)
    figure, axes = plt.subplots(4, len(labels), figsize=(5 * len(labels), 12), constrained_layout=True, squeeze=False)
    for column, label in enumerate(labels):
        for row_index, direction in enumerate(DIRECTIONS[1:]):
            values = [row for row in all_rows if row["run_label"] == label and row["direction"] == direction]
            axis = axes[row_index, column]
            axis.plot([row["round"] for row in values], [1000 * row["delta_power"] for row in values], label="Finesse")
            axis.plot([row["round"] for row in values], [1000 * row["predicted_delta_power"] for row in values], label="Original NN prediction")
            axis.axhline(0, color="black", linewidth=.5)
            axis.set(title=f"{label}: {direction}", ylabel="Response (mW)", xlabel="Round")
            axis.grid(alpha=.2)
            axis.legend(fontsize=7)
    figure.savefig(output / "online_responses.png", dpi=170)
    plt.close(figure)
    figure, axes = plt.subplots(1, len(labels), figsize=(5 * len(labels), 4.5), constrained_layout=True, squeeze=False)
    for axis, label in zip(axes[0], labels):
        rows = [row for row in all_rounds if row["run_label"] == label]
        scatter = axis.scatter([row["itm_roc"] for row in rows], [row["etm_roc"] for row in rows],
                               c=[row["round"] for row in rows], cmap="viridis")
        axis.set(title=label, xlabel="ITM ROC (m)", ylabel="ETM ROC (m)")
        figure.colorbar(scatter, ax=axis, label="Round")
    figure.savefig(output / "online_geometry.png", dpi=170)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = repo_path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite analysis output {output}")
    runs = [read_run(f"MLP/stencil/data/run{number}") for number in (1, 2, 3)]
    sources = []
    for run in runs:
        files = run["metadata"]["files"]
        sources.extend([run["metadata_path"], run["result_path"], repo_path(files["base_data"]),
                        repo_path(files["initial_samples"])])
        sources.extend(checkpoint_paths(run))
        sources.extend(run["root"] / f"round{number}.h5" for number in range(1, 41))
    before = fingerprints(sources)
    online, all_rows, all_rounds = {}, [], []
    for run in runs:
        rows, rounds, online[run["label"]] = analyze_online(run)
        all_rows.extend(rows)
        all_rounds.extend(rounds)
    controls, stages = audit_controls(runs[2], runs[1], before)
    target = online["stencil_run3"]
    comparisons = {label: comparison_metrics(target, online[label]) for label in ("stencil_run1", "stencil_run2")}
    target_rounds = [row for row in all_rounds if row["run_label"] == "stencil_run3"]
    _require(len(target_rounds) == 40 and all(row["all_five_geometrically_stable"] and row["valid_fixed_q"] for row in target_rounds),
             "Run3 must contain forty valid fixed-q, all-five-stable feedback groups.")
    after = fingerprints(sources)
    _require(before == after, "A saved source artifact changed during analysis.")
    retained = min(((metrics["best_true_full_cost"], label, metrics["best_true_full_cost_round"])
                    for label, metrics in online.items()))
    summary = {"online": online, "comparisons": comparisons, "controls": controls,
               "retained_best": {"run_label": retained[1], "round": retained[2], "true_full_cost": retained[0],
                                 "record": online[retained[1]]["best_round_record"]},
               "run3_all_200_feedback_geometries_stable": True,
               "run3_all_200_feedback_graphs_match_original_powers_and_steps": True,
               "source_hashes_before_and_after_equal": True, "source_sha256": before,
               "limitations": ["Online errors are adaptive trajectory metrics at different selected geometries, not a paired accuracy benchmark.",
                               "One recorded PSO seed schedule was used per run; historical swarm positions were not saved or replayed.",
                               "The all-five g gate and eligible training/checkpoint-selection subsets change together in run3.",
                               "Geometric stability is not proof of optical lockability or high power.",
                               "All 160 observed online perturbations decrease power; always predicting a negative sign is a perfect sign-only baseline here.",
                               "Checkpoint metadata verifies saved controls and update counts, not a replay of training or proof of bitwise execution determinism."]}
    output.mkdir(parents=True)
    write_json(output / "summary.json", summary)
    write_json(output / "controls.json", controls)
    write_csv(output / "online_rows.csv", all_rows)
    write_csv(output / "online_rounds.csv", all_rounds)
    write_csv(output / "checkpoint_stages.csv", stages)
    keys = ("round_count", "best_true_full_cost", "best_true_full_cost_round", "true_full_cost_mean", "median_true_full_cost",
            "last_true_full_cost", "power_mae", "nominal_power_mae", "delta_mae", "zero_response_delta_mae_w",
            "delta_mae_divided_by_zero_response_mae", "full_cost_mae", "perturbation_cost_mae", "optimistic_cost_groups",
            "median_true_to_predicted_cost_ratio", "all_five_geometrically_stable_groups")
    write_csv(output / "comparison_metrics.csv", [{"run_label": label, **{key: value[key] for key in keys}}
                                                 for label, value in online.items()])
    make_plots(output, all_rounds, all_rows, list(online))
    print(json.dumps({"output": str(output), "comparisons": comparisons, "retained_best": summary["retained_best"],
                      "total_optimizer_updates": controls["total_optimizer_updates"]}, allow_nan=False))


if __name__ == "__main__":
    main()
