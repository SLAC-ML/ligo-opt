"""Read-only audit of stencil run3's all-five geometric stability experiment.

The common validation cohort is the original heldout split intersected with
strict all-five stability. Excluded designs are reported as extrapolation;
rejected zero placeholders never count as accurate power predictions.
"""

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch

from MLP.stencil.checkpoint import load_checkpoint
from MLP.stencil.data import initial_delta_scale
from utils.cavity_stability import cavity_g, stable_stencil_mask
from utils.training_groups import split_design_indices
from . import stencil_checkpoint_audit as reference
from . import stencil_scaling_checkpoint_audit as scaling
from .dataset import repo_path, write_csv, write_json


VARIANTS = ("stencil1", "stencil2", "stencil3")
CONTRACT_KEYS = ("model_kind", "schema_version", "model_config", "feature_names",
                 "output_names", "dtype", "response_units", "q_policy",
                 "perturbation_fraction", "detector")


def group_stability(groups):
    """Eligibility depends only on nominal ROC geometry, never saved labels."""
    return stable_stencil_mask(np.stack([group.features[0, :2] for group in groups]))


def cohort_exposure(variant, stage, cohort):
    if "excluded" in cohort:
        return "excluded_geometry_extrapolation" if variant == "stencil3" else (
            "checkpoint_selection_holdout_outside_run3_domain" if "validation" in cohort
            else "initial_training_fit_outside_run3_domain")
    if "validation" in cohort:
        return "checkpoint_selection_holdout"
    if "train" in cohort:
        return "initial_training_fit"
    if cohort.startswith("initial"):
        return "mixed_initial_training_and_selection_holdout"
    if stage == "final" and cohort.startswith(f"{variant}_feedback"):
        return "own_feedback_replay_fit"
    return "adaptive_feedback_labels_not_trained_by_this_checkpoint"


def prediction_for_policy(model, groups, variant, policy, traced, flags):
    """Return predictions and eligibility; rejected groups have no NN output.

    For legacy models, use their original nominal/partner trace overrides.
    For run3 production, execute the model only for all-five eligible traces.
    A NaN sentinel is never scored: callers must use the returned mask.
    """
    accepted = np.ones(len(groups), dtype=bool)
    if policy == "raw":
        return reference.raw_predictions(model, groups, "stencil1"), accepted
    if variant != "stencil3":
        return reference.production_predictions(model, groups, "stencil1", traced, flags), accepted
    accepted = group_stability(groups) & flags.all(1)
    predictions = np.full((len(groups), 5), np.nan)
    if accepted.any():
        selected = [group for group, keep in zip(groups, accepted) if keep]
        predictions[accepted] = reference.raw_predictions(model, selected, "stencil1")
    return predictions, accepted


def evaluate_cohort(model, groups, variant, stage, cohort, policy, traced, flags):
    predictions, accepted = prediction_for_policy(model, groups, variant, policy, traced, flags)
    identifiers = {"model_label": f"{variant}_{stage}", "cohort": cohort, "policy": policy}
    selected = [group for group, keep in zip(groups, accepted) if keep]
    metrics = reference.metric_summary(selected, predictions[accepted]) if selected else {
        "groups": 0, "rows": 0, "power_mae": None, "nominal_power_mae": None,
        "delta_mae": None, "zero_delta_mae": None, "delta_to_zero_ratio": None,
        "full_cost_mae": None, "full_cost_sample_count": 0,
    }
    row = {**identifiers, "exposure": cohort_exposure(variant, stage, cohort),
           "requested_groups": len(groups), "rejected_groups": int((~accepted).sum()),
           "metric_domain": "accepted_prediction_groups_only", **metrics}
    group_rows, delta_rows = (reference.prediction_records(
        selected, predictions[accepted], flags[accepted], identifiers) if selected else ([], []))
    for record in group_rows + delta_rows:
        record["exposure"] = row["exposure"]
    return row, group_rows, delta_rows


def audit_checkpoints(metadata, groups, feedback, variant):
    """Audit every saved model using its actual training/selection population."""
    base_path = repo_path(metadata["files"]["base_checkpoint"])
    base = torch.load(base_path, map_location="cpu", weights_only=True)
    base_meta = base["training_metadata"]
    original_train, original_validation = split_design_indices(500, seed=9302, group_size=5)
    train = [row // 5 for row in original_train[::5]]
    validation = [row // 5 for row in original_validation[::5]]
    stable = group_stability(groups)
    strict = variant == "stencil3"
    eligible_train = [index for index in train if stable[index] or not strict]
    eligible_validation = [index for index in validation if stable[index] or not strict]
    selected_groups = [groups[index] for index in eligible_validation]
    original_x = torch.tensor(np.stack([groups[i].features[0, :2] for i in train]), dtype=torch.float64)
    original_delta = torch.tensor(np.stack([groups[i].deltas for i in train]), dtype=torch.float64)
    scale_rms = initial_delta_scale(original_delta, torch.ones_like(original_delta, dtype=torch.bool),
                                    floor_w=base_meta["loss_config"]["delta_scale_floor_w"])
    reference_path = repo_path("MLP/stencil/models/run2/base_500_stencil.pt")
    reference_payload = torch.load(reference_path, map_location="cpu", weights_only=True)
    reference_hash = reference.sha256(reference_path)
    data_hash = reference.sha256(repo_path(metadata["files"]["base_data"]))
    base_hash = reference.sha256(base_path)
    feedback_stability = group_stability(feedback)
    feedback_hashes = {str(i): reference.sha256(repo_path(metadata["files"]["round_data_template"].format(i)))
                       for i in range(1, 41)}
    records, histories, models, failures = [], [], {}, []
    for number in range(41):
        path = base_path if number == 0 else repo_path(metadata["files"]["finetune_checkpoint_template"].format(number))
        model, payload = load_checkpoint(path, device="cpu")
        current = payload["training_metadata"]
        expected_training_groups = len(eligible_train) + sum(feedback_stability[:number] if strict
                                                           else np.ones(number, dtype=bool))
        expected_reference_rows = 400 + 5 * number
        expected_updates = math.ceil(expected_reference_rows / 32)
        expected_params = copy.deepcopy(metadata["settings"]["training"]["base" if number == 0 else "finetune"])
        actual_params = copy.deepcopy(current["hyperparams"])
        # Legacy run1 predates the explicit multiplier parameter.
        expected_params.setdefault("delta_scale_multiplier", 1.0)
        actual_params.setdefault("delta_scale_multiplier", 1.0)
        components = scaling.selection_components(model, current, selected_groups)
        score = components["nominal_loss"] + current["loss_config"]["delta_weight"] * components["delta_loss"]
        minimum = current["selection_rule_minima"]["nominal_delta_loss"]
        checks = {
            "round_matches": current["current_round"] == number,
            "base_data_hash_matches": current["base_data_sha256"] == data_hash,
            "original_train_split_matches": current["train_indices"] == original_train,
            "original_validation_split_matches": current["validation_indices"] == original_validation,
            "original_group_splits_match": current["train_group_indices"] == train
                and current["validation_group_indices"] == validation,
            "split_seed_matches": current["split_seed"] == 9302,
            "training_rows_match_eligible_population": current["training_row_count"] == int(expected_training_groups * 5),
            "training_groups_match_eligible_population": current["training_group_count"] == int(expected_training_groups),
            "validation_rows_match_selection_population": current["validation_row_count"] == len(eligible_validation) * 5,
            "validation_groups_match_selection_population": current["validation_group_count"] == len(eligible_validation),
            "normalization_frozen_from_base": all(torch.equal(payload["state_dict"][key], base["state_dict"][key])
                                                   for key in ("input_mean", "input_scale")),
            "normalization_mean_matches_original_unfiltered_train": torch.allclose(model.input_mean, original_x.mean(0), rtol=0, atol=1e-10),
            "normalization_scale_matches_original_unfiltered_train": torch.allclose(model.input_scale, original_x.std(0, unbiased=False), rtol=0, atol=1e-10),
            "reference_scale_matches_original_unfiltered_train": math.isclose(current.get("delta_scale_reference_w", current["delta_scale_w"]), scale_rms, rel_tol=1e-12),
            "hyperparams_match_run_metadata": actual_params == expected_params,
            "model_contract_matches_base": all(payload[key] == base[key] for key in CONTRACT_KEYS),
            "loss_configuration_frozen": current["loss_config"] == base_meta["loss_config"],
            "selection_rule_matches": current["checkpoint_selection"] == "nominal_delta_loss",
            "saved_best_epoch_matches_minimum": current["best_epoch"] == minimum["epoch"],
            "saved_best_score_matches_minimum": current["best_selection_score"] == minimum["score"],
            "saved_weights_reconstruct_selection_score": math.isclose(score, current["best_selection_score"], rel_tol=0, abs_tol=1e-10),
            "saved_weights_reconstruct_nominal_component": math.isclose(components["nominal_loss"], current["best_validation_scores"]["validation_nominal_loss"], rel_tol=0, abs_tol=1e-10),
            "saved_weights_reconstruct_delta_component": math.isclose(components["delta_loss"], current["best_validation_scores"]["validation_delta_loss"], rel_tol=0, abs_tol=1e-10),
            "dtype_matches": all(tensor.dtype == torch.float64 for tensor in payload["state_dict"].values()),
            "optimizer_updates_per_epoch_match_reference_budget": current["optimizer_updates_per_epoch"] == expected_updates,
            "optimizer_update_count_matches_reference_budget": current["optimizer_update_count"] == expected_updates * current["hyperparams"]["n_epochs"],
            **scaling.scale_provenance_checks(current, base_meta, base_meta.get("delta_scale_multiplier", 1.0)),
        }
        if strict:
            checks.update({
                "strict_stability_policy_matches": current["stability_policy"] == "all_five" and current["cavity_length_m"] == 3994.47,
                "base_geometry_mask_matches": current["base_stability_mask"] == stable.tolist(),
                "eligible_training_indices_match": current["eligible_train_group_indices"] == eligible_train,
                "eligible_validation_indices_match": current["eligible_validation_group_indices"] == eligible_validation,
                "excluded_training_indices_match": current["excluded_train_group_indices"] == [i for i in train if not stable[i]],
                "excluded_validation_indices_match": current["excluded_validation_group_indices"] == [i for i in validation if not stable[i]],
                "reference_checkpoint_hash_matches": current["reference_checkpoint_sha256"] == reference_hash,
                "reference_checkpoint_path_matches": Path(current["reference_checkpoint"]).resolve() == reference_path.resolve(),
                "reference_normalization_copied_exactly": all(torch.equal(payload["state_dict"][key], reference_payload["state_dict"][key])
                                                              for key in ("input_mean", "input_scale")),
                "reference_response_scale_copied_exactly": current["delta_scale_w"] == reference_payload["training_metadata"]["delta_scale_w"],
                "reference_training_row_count_matches": current["reference_training_row_count"] == expected_reference_rows,
                "reference_validation_row_count_matches": current["reference_validation_row_count"] == 100,
                "normalization_policy_matches": current["normalization_policy"] == "frozen_reference_checkpoint_original_unfiltered_training_split",
            })
        if number:
            expected_previous = base_path.name if number == 1 else Path(metadata["files"]["finetune_checkpoint_template"].format(number - 1)).name
            checks.update({
                "base_checkpoint_hash_matches": current["base_checkpoint_sha256"] == base_hash,
                "previous_checkpoint_filename_matches": current["previous_checkpoint_filename"] == expected_previous,
                "replay_rounds_match": current["replay_rounds"] == list(range(1, number)),
                "newest_feedback_weight_matches": current["newest_round_weight"] == 100,
                "newest_feedback_group_count_matches": current["newest_round_group_count"] == 1 and current["newest_round_count"] == 5,
                "feedback_hashes_match": current["round_data_sha256"] == {str(i): feedback_hashes[str(i)] for i in range(1, number + 1)},
                "feedback_raw_counts_match": current["round_data_counts"] == {str(i): 5 for i in range(1, number + 1)},
            })
            if strict:
                checks.update({
                    "feedback_eligible_counts_match": current["round_eligible_data_counts"] == {str(i): 5 * int(feedback_stability[i - 1]) for i in range(1, number + 1)},
                    "feedback_eligible_group_counts_match": current["round_eligible_group_counts"] == {str(i): int(feedback_stability[i - 1]) for i in range(1, number + 1)},
                    "feedback_geometry_masks_match": all(current["round_stability_eligibility"][str(i)]["stability_mask"] == [bool(feedback_stability[i - 1])]
                                                         for i in range(1, number + 1)),
                })
        record = {"variant": variant, "round": number, "model_label": f"{variant}_round{number}",
                  "checkpoint": str(path), "checkpoint_sha256": reference.sha256(path),
                  "best_epoch": current["best_epoch"], "best_selection_score": current["best_selection_score"],
                  "recomputed_selection_score": score, "selection_score_residual": score - current["best_selection_score"],
                  "selected_nominal_loss": components["nominal_loss"], "selected_delta_loss": components["delta_loss"],
                  "selected_weighted_delta_loss": current["loss_config"]["delta_weight"] * components["delta_loss"],
                  "selected_delta_fraction": current["loss_config"]["delta_weight"] * components["delta_loss"] / score if score else None,
                  "selected_nominal_power_mae": current["best_power_metrics"]["nominal_power_mae"],
                  "selected_fixed_q_delta_mae": current["best_power_metrics"]["fixed_q_delta_mae"],
                  "training_rows": current["training_row_count"], "training_groups": current["training_group_count"],
                  "validation_groups": current["validation_group_count"], "reference_training_rows": expected_reference_rows,
                  "epochs": current["hyperparams"]["n_epochs"], "optimizer_updates_per_epoch": current["optimizer_updates_per_epoch"],
                  "optimizer_updates_planned": current["optimizer_update_count"],
                  "optimizer_updates_through_selected_epoch": expected_updates * current["best_epoch"],
                  "newest_weight": current.get("newest_round_weight", 1), "delta_scale_w": current["delta_scale_w"],
                  "delta_scale_reference_w": current.get("delta_scale_reference_w", scale_rms),
                  "delta_scale_multiplier": current.get("delta_scale_multiplier", 1.0),
                  "all_row_power_minimum_epoch": current["selection_rule_minima"]["all_row_power_loss"]["epoch"],
                  "selection_changes_epoch_vs_power": current["best_epoch"] != current["selection_rule_minima"]["all_row_power_loss"]["epoch"],
                  **checks}
        records.append(record)
        histories.extend({"variant": variant, "round": number, "model_label": f"{variant}_round{number}", **row} for row in current["history"])
        models[number] = model
        if not all(checks.values()):
            failures.append({"round": number, "failed": [key for key, value in checks.items() if not value]})
    controls = {"all_checks_pass": not failures, "failed_checks": failures,
                "train_group_indices": train, "validation_group_indices": validation,
                "eligible_train_group_indices": eligible_train, "eligible_validation_group_indices": eligible_validation,
                "delta_scale_reference_recomputed_w": scale_rms,
                "max_selection_score_absolute_residual": max(abs(row["selection_score_residual"]) for row in records),
                "optimizer_updates_planned_total": sum(row["optimizer_updates_planned"] for row in records),
                "base_training_groups": len(eligible_train), "validation_groups": len(eligible_validation),
                "final_training_groups": records[-1]["training_groups"],
                "feedback_all_five_stable_groups": int(feedback_stability.sum())}
    return records, histories, models, controls


def comparison_controls(metadata):
    bases = {variant: torch.load(repo_path(meta["files"]["base_checkpoint"]), map_location="cpu", weights_only=True)
             for variant, meta in metadata.items()}
    left, right = metadata["stencil3"]["settings"], metadata["stencil2"]["settings"]
    a, b = copy.deepcopy(left), copy.deepcopy(right)
    for current in (a, b):
        current.pop("stencil", None)
        current["experiment"].pop("run_number", None)
        current["experiment"].pop("notes", None)
        current["objective"].pop("stability_policy", None)
        current["objective"].pop("cavity_length_m", None)
        for stage in ("base", "finetune"):
            for key in ("stability_policy", "cavity_length_m", "reference_checkpoint"):
                current["training"][stage].pop(key, None)
    checks = {
        "run3_run2_recorded_settings_match_except_stability_and_reference_identifiers": a == b,
        "initial_data_identical_across_runs": len({reference.sha256(repo_path(meta["files"]["base_data"])) for meta in metadata.values()}) == 1,
        "initial_samples_identical_across_runs": len({reference.sha256(repo_path(meta["files"]["initial_samples"])) for meta in metadata.values()}) == 1,
        "model_contract_identical_across_runs": all(all(payload[key] == bases["stencil2"][key] for key in CONTRACT_KEYS) for payload in bases.values()),
        "normalization_identical_across_runs": all(all(torch.equal(payload["state_dict"][key], bases["stencil2"]["state_dict"][key]) for key in ("input_mean", "input_scale")) for payload in bases.values()),
        "run3_response_scale_matches_run2": bases["stencil3"]["training_metadata"]["delta_scale_w"] == bases["stencil2"]["training_metadata"]["delta_scale_w"],
        "run3_saved_learned_weights_differ_from_reference": any(not torch.equal(bases["stencil3"]["state_dict"][key], bases["stencil2"]["state_dict"][key])
                                                            for key in bases["stencil3"]["state_dict"] if key not in ("input_mean", "input_scale")),
    }
    return {"all_checks_pass": all(checks.values()), "checks": checks,
            "fresh_initialization_evidence": "Driver preflight verified fresh seeded initialization before fitting; trained saved weights alone cannot prove initialization history.",
            "software": {variant: meta["software"] for variant, meta in metadata.items()},
            "recorded_git": {variant: meta["git"] for variant, meta in metadata.items()}}


def feedback_evolution(variant, models, groups, traced, flags):
    evolution, transfer = [], []
    for number in range(1, 41):
        current = groups[number - 1:number]
        for stage, index in (("pre", number - 1), ("post", number), ("final", 40)):
            prediction, accepted = prediction_for_policy(models[index], current, variant, "production", traced[number - 1:number], flags[number - 1:number])
            metrics = reference.metric_summary(current, prediction) if accepted.all() else {"groups": 0, "delta_mae": None, "nominal_power_mae": None}
            evolution.append({"variant": variant, "round": number, "stage": stage, "checkpoint_round": index,
                              "exposure": "new_unseen_feedback" if stage == "pre" else "own_feedback_replay_fit", **metrics})
        future = groups[number:]
        if future:
            prediction, accepted = prediction_for_policy(models[number], future, variant, "production", traced[number:], flags[number:])
            selected = [group for group, keep in zip(future, accepted) if keep]
            transfer.append({"variant": variant, "round": number, "exposure": "later_adaptive_feedback_not_yet_trained",
                             **reference.metric_summary(selected, prediction[accepted])})
    return evolution, transfer


def make_plots(output, metric_rows, checkpoint_rows, evolution):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"stencil1": "#6c5ce7", "stencil2": "#e67e22", "stencil3": "#009688"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    cohort = "initial_validation_stable"
    for ax, metric, title in zip(axes, ("nominal_power_mae", "delta_mae", "full_cost_mae"),
                                 ("Nominal power MAE [W]", "Signed response MAE [W]", "Full cost MAE")):
        for offset, variant in enumerate(VARIANTS):
            rows = [next(row for row in metric_rows if row["model_label"] == f"{variant}_{stage}" and row["cohort"] == cohort and row["policy"] == "production") for stage in ("base", "final")]
            ax.bar(np.arange(2) + (offset - 1) * .24, [row[metric] for row in rows], width=.24, color=colors[variant], label=variant)
        ax.set_xticks([0, 1], ["Base", "Final"])
        ax.set_title(title)
        ax.grid(axis="y", alpha=.2)
        if metric == "delta_mae":
            ax.axhline(rows[0]["zero_delta_mae"], color="black", ls=":", label="Zero-response baseline")
    axes[0].legend()
    axes[1].legend(fontsize=8)
    fig.suptitle("Shared all-five-stable selection holdout: 15 designs / 60 responses")
    fig.savefig(output / "shared_validation_metrics.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for variant in VARIANTS:
        rows = [row for row in checkpoint_rows if row["variant"] == variant]
        axes[0].plot([row["round"] for row in rows], [row["selected_nominal_power_mae"] for row in rows], label=variant, color=colors[variant])
        axes[1].plot([row["round"] for row in rows], [row["selected_fixed_q_delta_mae"] for row in rows], label=variant, color=colors[variant])
        rows = [row for row in evolution if row["variant"] == variant]
        for stage, style in (("pre", "--"), ("post", "-")):
            selected = [row for row in rows if row["stage"] == stage]
            axes[2].plot([row["round"] for row in selected], [row["delta_mae"] for row in selected], ls=style, label=f"{variant} {stage}", color=colors[variant], alpha=.85)
    for ax, title in zip(axes, ("Selected nominal MAE on own validation [W]", "Selected response MAE on own validation [W]", "New feedback response MAE pre/post [W]")):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Feedback round")
        ax.set_yscale("log")
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    fig.suptitle("Own validation populations differ: run3 15 stable designs; runs1/2 original 20")
    fig.savefig(output / "checkpoint_and_feedback_evolution.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="analysis/surrogate_diagnostics/outputs/stencil_run3_checkpoints")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = repo_path(args.output)
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Analysis output is not empty: {output}")
    metadata = {variant: json.loads(repo_path(f"MLP/stencil/data/run{number}/metadata.json").read_text())
                for number, variant in enumerate(VARIANTS, start=1)}
    source_paths = scaling.source_files(metadata) + [Path(__file__).resolve(), repo_path("utils/cavity_stability.py")]
    source_before = {str(path): reference.sha256(path) for path in source_paths}
    detector = metadata["stencil3"]["settings"]["objective"]["detector"]
    initial = reference.load_saved_groups(repo_path(metadata["stencil3"]["files"]["base_data"]), detector)
    feedback = {variant: [group for number in range(1, 41) for group in reference.load_saved_groups(
        repo_path(meta["files"]["round_data_template"].format(number)), detector, round_number=number)] for variant, meta in metadata.items()}
    controls, checkpoints, histories, all_models = {}, [], [], {}
    for variant, meta in metadata.items():
        records, history, models, control = audit_checkpoints(meta, initial, feedback[variant], variant)
        checkpoints.extend(records)
        histories.extend(history)
        all_models[variant], controls[variant] = models, control
    train, validation = controls["stencil3"]["train_group_indices"], controls["stencil3"]["validation_group_indices"]
    stable = group_stability(initial)
    cohorts = {"initial_all": initial,
               "initial_train": [initial[i] for i in train], "initial_validation": [initial[i] for i in validation],
               "initial_stable": [group for group, keep in zip(initial, stable) if keep],
               "initial_train_stable": [initial[i] for i in train if stable[i]],
               "initial_validation_stable": [initial[i] for i in validation if stable[i]],
               "initial_train_excluded": [initial[i] for i in train if not stable[i]],
               "initial_validation_excluded": [initial[i] for i in validation if not stable[i]]}
    cohorts.update({f"{variant}_feedback": groups for variant, groups in feedback.items()})
    for variant, groups in feedback.items():
        mask = group_stability(groups)
        cohorts[f"{variant}_feedback_stable"] = [group for group, keep in zip(groups, mask) if keep]
    trace_by_id = {}
    for groups in [initial, *feedback.values()]:
        traces, flags = reference.trace_production_features(groups)
        trace_by_id.update({group.group_id: (trace, flag) for group, trace, flag in zip(groups, traces, flags)})
    metric_rows, group_rows, delta_rows, support_rows = [], [], [], []
    for variant in VARIANTS:
        norm = all_models[variant][0]
        for cohort, groups in cohorts.items():
            if not groups:
                continue
            traces = np.stack([trace_by_id[group.group_id][0] for group in groups])
            flags = np.stack([trace_by_id[group.group_id][1] for group in groups])
            for stage, number in (("base", 0), ("final", 40)):
                for policy in ("raw", "production"):
                    row, current_groups, current_deltas = evaluate_cohort(all_models[variant][number], groups, variant, stage, cohort, policy, traces, flags)
                    metric_rows.append(row)
                    group_rows.extend(current_groups)
                    delta_rows.extend(current_deltas)
            inputs = np.stack([group.features[0, :2] for group in groups])
            normalized = (inputs - norm.input_mean.numpy()) / norm.input_scale.numpy()
            support_rows.append({"variant": variant, "cohort": cohort, "samples": len(inputs),
                                 "max_abs_normalized_feature": float(np.max(np.abs(normalized))),
                                 "ITM_min": float(inputs[:, 0].min()), "ITM_max": float(inputs[:, 0].max()),
                                 "ETM_min": float(inputs[:, 1].min()), "ETM_max": float(inputs[:, 1].max())})
    evolution, transfers = [], []
    for variant, groups in feedback.items():
        traced = np.stack([trace_by_id[group.group_id][0] for group in groups])
        flags = np.stack([trace_by_id[group.group_id][1] for group in groups])
        rows, transfer = feedback_evolution(variant, all_models[variant], groups, traced, flags)
        evolution.extend(rows)
        transfers.extend(transfer)
    data_counts, trace_summary, eligibility = {}, {}, []
    for name, groups in cohorts.items():
        if not groups:
            continue
        mask = group_stability(groups)
        flags = np.stack([trace_by_id[group.group_id][1] for group in groups])
        data_counts[name] = {"groups": len(groups), "rows": len(groups) * 5,
                             "all_five_stable_groups": int(mask.sum()),
                             "fixed_q_groups": sum(group.valid_fixed_q for group in groups),
                             "zero_power_rows": sum(int((group.powers == 0).sum()) for group in groups)}
        trace_summary[name] = {"valid_nominal_traces": int(flags[:, 0].sum()), "valid_all_five_traces": int(flags.all(1).sum()),
                               "saved_zero_power_but_valid_trace_rows": sum(int(((group.powers == 0) & flag).sum()) for group, flag in zip(groups, flags))}
    for group, keep in zip(initial, stable):
        gs = cavity_g(group.features[:, 0], group.features[:, 1])
        eligibility.append({"group_id": group.group_id, "group_index": group.group_index,
                            "split": "train" if group.group_index in train else "validation", "all_five_stable": bool(keep),
                            "nominal_g": float(gs[0]), "min_g": float(np.min(gs)), "max_g": float(np.max(gs)),
                            "zero_power_rows": int((group.powers == 0).sum()), "valid_fixed_q": group.valid_fixed_q})
    summary = {"schema_version": 1, "controls": controls, "comparison_controls": comparison_controls(metadata),
               "data_counts": data_counts, "trace_summary": trace_summary, "cohort_metrics": metric_rows,
               "primary_shared_validation_cohort": "initial_validation_stable",
               "checkpoint_count_per_variant": {variant: len(models) for variant, models in all_models.items()},
               "source_sha256": source_before,
               "source_hashes_before_and_after_equal": source_before == {str(path): reference.sha256(path) for path in source_paths},
               "notes": [
                   "No fitting, PSO or optical power solves were performed; production beam validity was traced independently of saved solve labels.",
                   "Main comparisons use identical 15 all-five-stable original-validation designs for all six models. This is a checkpoint-selection holdout, not an untouched test set.",
                   "Original 80/20 group split remains recorded; run3 fits/selects on its 63/15 stable intersection. The other 17/5 designs are outside the run3 domain.",
                   "Run3 raw outputs on excluded geometries are extrapolation diagnostics. Production rejection placeholders are never scored as zero-power predictions; metrics use accepted groups only, with requested and rejected counts explicit.",
                   "Full-original-split production metrics have different accepted populations and should not be compared across runs. Use the shared stable cohort instead.",
                   "Run3 freezes run2 normalization and response scales from the original unfiltered training split. Recomputing those statistics after stability filtering would describe a different experiment.",
                   "Reference row counts preserve optimizer updates despite fewer eligible groups. Equal optimizer update counts do not imply equal per-design exposure or identical optimization trajectories.",
                   "Own final feedback measures replay fit, while pre-update rows measure new adaptive feedback. Cross-run and future feedback are adaptively selected, not independent test sets.",
                   "Selection-score values use different validation populations in run3; run1 also uses a different response scale. Cross-run numerical score comparisons are not performance rankings.",
                   "Saved learned-weight differences prove run3 is not an identical reference checkpoint; initialization freshness is separately established by the recorded preparation preflight, not inferable from trained weights alone.",
               ]}
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("checkpoint_audit", checkpoints), ("training_history", histories),
                       ("cohort_metrics", metric_rows), ("cohort_groups", group_rows), ("cohort_deltas", delta_rows),
                       ("feedback_pre_post", evolution), ("feedback_transfer", transfers), ("support", support_rows),
                       ("initial_eligibility", eligibility)):
        write_csv(output / f"{name}.csv", rows)
    write_json(output / "summary.json", summary)
    make_plots(output, metric_rows, checkpoints, evolution)
    print(json.dumps({"output": str(output), "controls": controls,
                      "comparison_controls": summary["comparison_controls"],
                      "shared_validation": [row for row in metric_rows if row["cohort"] == "initial_validation_stable" and row["policy"] == "production"]}, indent=2))


if __name__ == "__main__":
    main()
