"""Read-only audit of stencil run2's response-scale experiment against run1.

Use the existing stencil audit primitives, independent beam traces, restricted
saved graph readers and weights-only checkpoint loads. No fitting, optimizer
search or optical power calculation is performed.
"""

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import stencil_checkpoint_audit as reference
from .dataset import repo_path, write_csv, write_json

sha256 = reference.sha256
load_saved_groups = reference.load_saved_groups
trace_production_features = reference.trace_production_features
metric_summary = reference.metric_summary
prediction_records = reference.prediction_records


def raw_predictions(model, groups, variant):
    return reference.raw_predictions(model, groups, "stencil1")


def production_predictions(model, groups, variant, features, flags):
    return reference.production_predictions(model, groups, "stencil1", features, flags)


def feedback_evolution(variant, models, groups, traced, flags):
    rows, transfer = reference.feedback_evolution("stencil1", models, groups, traced, flags)
    for row in rows + transfer:
        row["variant"] = variant
    return rows, transfer


def selection_components(model, current, groups):
    """Independently rebuild both selected objective components in float64."""
    features = torch.tensor(np.stack([group.features[0, :2] for group in groups]), dtype=torch.float64)
    if getattr(model, 'feature_mode', 'rocs_v1') == 'rocs_log_beam_radii_v1':
        from MLP.stencil.features import build_feature_batch
        batch = build_feature_batch(features.numpy())
        if not batch.valid.all():
            raise ValueError('Selection cohort includes unavailable beam features.')
        features = torch.tensor(batch.inputs, dtype=torch.float64)
    targets = torch.tensor([[math.log1p(group.powers[0])] for group in groups], dtype=torch.float64)
    deltas = torch.tensor(np.stack([group.deltas for group in groups]), dtype=torch.float64)
    criterion = reference.GroupedStencilLoss(current["loss_config"], current["delta_scale_w"])
    with torch.inference_mode():
        components = criterion.components(model(features), targets, deltas, torch.ones_like(deltas, dtype=torch.bool))
    return {name: float(values.mean()) for name, values in components.items()}


def scale_provenance_checks(current, base, expected_multiplier):
    """Check the frozen reference/effective convention, including legacy alpha=1."""
    multiplier = current.get("delta_scale_multiplier", 1.0)
    effective = current["delta_scale_w"]
    reference_scale = current.get("delta_scale_reference_w", effective / multiplier)
    base_alpha = base.get("delta_scale_multiplier", 1.0)
    base_reference = base.get("delta_scale_reference_w", base["delta_scale_w"] / base_alpha)
    saved_scores = current["best_validation_scores"]
    response_weight = current["loss_config"]["delta_weight"]
    selected_sum = saved_scores["validation_nominal_loss"] + response_weight * saved_scores["validation_delta_loss"]
    history_consistent = all(
        math.isclose(row["selection_score"], row["validation_nominal_loss"]
                     + response_weight * row["validation_delta_loss"], rel_tol=0, abs_tol=1e-12)
        and row["selection_score"] == row["validation_nominal_delta_loss"]
        for row in current["history"]
    )
    return {
        "expected_multiplier_matches": multiplier == expected_multiplier,
        "effective_scale_is_reference_times_multiplier": math.isclose(
            effective, reference_scale * multiplier, rel_tol=1e-12),
        "effective_scale_frozen": effective == base["delta_scale_w"],
        "reference_scale_frozen": reference_scale == base_reference,
        "multiplier_frozen": multiplier == base_alpha,
        "selected_score_components_match": math.isclose(
            selected_sum, current["best_selection_score"], rel_tol=0, abs_tol=1e-12),
        "history_score_components_match": history_consistent,
    }


def audit_checkpoints(metadata, groups, variant):
    records, histories, models, controls = reference.audit_checkpoints(metadata, groups, "stencil1")
    expected_multiplier = metadata["settings"]["training"]["base"].get("delta_scale_multiplier", 1.0)
    base = torch.load(repo_path(metadata["files"]["base_checkpoint"]), map_location="cpu", weights_only=True)
    validation = [groups[index] for index in controls["validation_group_indices"]]
    extra_failures = []
    for record in records:
        payload = torch.load(record["checkpoint"], map_location="cpu", weights_only=True)
        current = payload["training_metadata"]
        stage = "base" if record["round"] == 0 else "finetune"
        expected_params = metadata["settings"]["training"][stage]
        checks = scale_provenance_checks(current, base["training_metadata"], expected_multiplier)
        actual_params = {**current["hyperparams"], "delta_scale_multiplier": current["hyperparams"].get("delta_scale_multiplier", 1.0)}
        recorded_params = {**expected_params, "delta_scale_multiplier": expected_params.get("delta_scale_multiplier", 1.0)}
        checks.update({
            "hyperparams_match_run_metadata": actual_params == recorded_params,
            "model_contract_matches_base": all(payload[key] == base[key] for key in (
                "model_kind", "schema_version", "model_config", "feature_names", "output_names",
                "dtype", "response_units", "q_policy", "perturbation_fraction", "detector")),
            "group_counts_match": current["training_group_count"] == 80 + record["round"]
                and current["validation_group_count"] == 20,
            "newest_group_count_matches": record["round"] == 0 or (
                current["newest_round_group_count"] == 1 and current["newest_round_count"] == 5),
        })
        components = selection_components(models[record["round"]], current, validation)
        for component in ("nominal", "delta"):
            actual = components[f"{component}_loss"]
            expected = current["best_validation_scores"][f"validation_{component}_loss"]
            record[f"recomputed_{component}_loss"] = actual
            record[f"{component}_loss_residual"] = actual - expected
            checks[f"saved_weights_match_{component}_component"] = math.isclose(actual, expected, rel_tol=0, abs_tol=1e-10)
        record.update(checks)
        record["variant"] = variant
        record["model_label"] = f"{variant}_round{record['round']}"
        total = current["best_selection_score"]
        record["selected_delta_fraction"] = record["selected_weighted_delta_loss"] / total if total else None
        record["selected_nominal_power_mae"] = current["best_power_metrics"]["nominal_power_mae"]
        record["selected_fixed_q_delta_mae"] = current["best_power_metrics"]["fixed_q_delta_mae"]
        if not all(checks.values()):
            extra_failures.append({"round": record["round"], "failed": [key for key, value in checks.items() if not value]})
    for row in histories:
        row["variant"] = variant
        row["model_label"] = f"{variant}_round{row['round']}"
    controls["failed_checks"].extend(extra_failures)
    controls["all_checks_pass"] = controls["all_checks_pass"] and not extra_failures
    return records, histories, models, controls


def comparison_controls(metadata):
    """Identify recorded settings changes instead of assuming experiment isolation."""
    normalized = {}
    for variant, meta in metadata.items():
        settings = copy.deepcopy(meta["settings"])
        settings["experiment"].pop("run_number", None)
        settings["experiment"].pop("notes", None)
        for stage in ("base", "finetune"):
            settings["training"][stage].pop("delta_scale_multiplier", None)
        normalized[variant] = settings
    bases = {key: torch.load(repo_path(value["files"]["base_checkpoint"]), map_location="cpu", weights_only=True)
             for key, value in metadata.items()}
    left, right = bases["stencil2"], bases["stencil1"]
    checks = {
        "recorded_settings_match_except_multiplier_and_identifiers": normalized["stencil2"] == normalized["stencil1"],
        "initial_data_sha256_matches": sha256(repo_path(metadata["stencil2"]["files"]["base_data"])) == sha256(repo_path(metadata["stencil1"]["files"]["base_data"])),
        "initial_samples_sha256_matches": sha256(repo_path(metadata["stencil2"]["files"]["initial_samples"])) == sha256(repo_path(metadata["stencil1"]["files"]["initial_samples"])),
        "model_contract_matches": all(left[key] == right[key] for key in ("model_config", "feature_names", "output_names", "dtype", "response_units", "q_policy", "perturbation_fraction", "detector")),
        "normalization_matches": all(torch.equal(left["state_dict"][key], right["state_dict"][key]) for key in ("input_mean", "input_scale")),
    }
    return {"all_checks_pass": all(checks.values()), "checks": checks,
            "software": {key: value["software"] for key, value in metadata.items()},
            "recorded_git": {key: value["git"] for key, value in metadata.items()}}


def source_files(metadata):
    paths = [Path(__file__).resolve(), Path(reference.__file__).resolve()]
    paths.extend(repo_path(name) for name in (
        "MLP/stencil/model.py", "MLP/stencil/data.py", "MLP/stencil/losses.py",
        "MLP/stencil/training.py", "MLP/stencil/finetune.py", "MLP/stencil/checkpoint.py",
        "analysis/surrogate_diagnostics/saved_artifacts.py"))
    for meta in metadata.values():
        files = meta["files"]
        paths.extend(repo_path(files[key]) for key in ("base_data", "initial_samples", "base_checkpoint", "final_result"))
        paths.append(repo_path(files["data_directory"]) / "metadata.json")
        paths.extend(repo_path(files["round_data_template"].format(r)) for r in range(1, 41))
        paths.extend(repo_path(files["finetune_checkpoint_template"].format(r)) for r in range(1, 41))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="analysis/surrogate_diagnostics/outputs/stencil_run2_checkpoints")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate this audit's named evidence files.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = repo_path(args.output)
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Analysis output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "stencil2": json.loads(repo_path("MLP/stencil/data/run2/metadata.json").read_text()),
        "stencil1": json.loads(repo_path("MLP/stencil/data/run1/metadata.json").read_text()),
    }
    source_paths = source_files(metadata)
    source_before = {str(path): sha256(path) for path in source_paths}
    detector = metadata["stencil2"]["settings"]["objective"]["detector"]
    base_path = repo_path(metadata["stencil2"]["files"]["base_data"])
    reference_path = repo_path(metadata["stencil1"]["files"]["base_data"])
    if sha256(base_path) != sha256(reference_path):
        raise ValueError("Initial stencil/control datasets differ.")
    initial = load_saved_groups(base_path, detector)
    feedback = {variant: [group for r in range(1, 41) for group in load_saved_groups(
        repo_path(meta["files"]["round_data_template"].format(r)), detector, round_number=r)]
                for variant, meta in metadata.items()}
    controls, checkpoints, history, all_models = {}, [], [], {}
    for variant in metadata:
        records, histories, models, current_controls = audit_checkpoints(metadata[variant], initial, variant)
        checkpoints.extend(records)
        history.extend(histories)
        all_models[variant] = models
        controls[variant] = current_controls
    train = controls["stencil2"]["train_group_indices"]
    validation = controls["stencil2"]["validation_group_indices"]
    cohorts = {"initial_all": initial, "initial_train": [initial[i] for i in train],
               "initial_validation": [initial[i] for i in validation]}
    for name, groups in list(cohorts.items()):
        cohorts[name + "_fixed_q"] = [group for group in groups if group.valid_fixed_q]
    cohorts.update({"stencil1_feedback": feedback["stencil1"], "stencil2_feedback": feedback["stencil2"]})
    # Traces are cheap geometry/beam validity checks, never optical power solves.
    trace_by_id = {}
    initial_trace = trace_production_features(initial)
    for group, features, flags in zip(initial, *initial_trace):
        trace_by_id[group.group_id] = (features, flags)
    feedback_traces = {}
    for variant, groups in feedback.items():
        current_trace = trace_production_features(groups)
        feedback_traces[variant] = current_trace
        for group, features, flags in zip(groups, *current_trace):
            trace_by_id[group.group_id] = (features, flags)
    metric_rows, group_rows, delta_rows, support_rows = [], [], [], []
    for variant in metadata:
        model_norm = all_models[variant][0]
        for cohort, groups in cohorts.items():
            features = np.stack([trace_by_id[group.group_id][0] for group in groups])
            flags = np.stack([trace_by_id[group.group_id][1] for group in groups])
            for stage, number in (("base", 0), ("final", 40)):
                model = all_models[variant][number]
                for policy in ("raw", "production"):
                    prediction = (raw_predictions(model, groups, variant) if policy == "raw" else
                                  production_predictions(model, groups, variant, features, flags))
                    identifiers = {"model_label": f"{variant}_{stage}", "cohort": cohort, "policy": policy}
                    replay = stage == "final" and cohort == f"{variant}_feedback"
                    exposure = ("own_feedback_replay_fit" if replay else
                                "checkpoint_selection_holdout" if "validation" in cohort else
                                "initial_training_fit" if "train" in cohort else
                                "mixed_initial_training_and_selection_holdout" if cohort.startswith("initial") else
                                "adaptive_feedback_labels_not_trained_by_this_checkpoint")
                    metric_rows.append({**identifiers, "exposure": exposure, **metric_summary(groups, prediction)})
                    current_group_rows, current_delta_rows = prediction_records(groups, prediction, flags, identifiers)
                    group_rows.extend(current_group_rows)
                    delta_rows.extend(current_delta_rows)
            inputs = np.stack([group.features[0, :2] for group in groups])
            normalized = (inputs - model_norm.input_mean.numpy()) / model_norm.input_scale.numpy()
            support_rows.append({"variant": variant, "cohort": cohort, "samples": len(inputs),
                                 "max_abs_normalized_feature": float(np.max(np.abs(normalized))),
                                 "ITM_min": float(min(group.features[0, 0] for group in groups)),
                                 "ITM_max": float(max(group.features[0, 0] for group in groups)),
                                 "ETM_min": float(min(group.features[0, 1] for group in groups)),
                                 "ETM_max": float(max(group.features[0, 1] for group in groups))})
    evolution, transfers = [], []
    for variant in metadata:
        current, transfer = feedback_evolution(variant, all_models[variant], feedback[variant], *feedback_traces[variant])
        evolution.extend(current)
        transfers.extend(transfer)
    data_counts = {name: {"groups": len(groups), "rows": len(groups) * 5,
                          "fixed_q_groups": sum(group.valid_fixed_q for group in groups),
                          "nominal_q_valid_groups": sum(group.nominal_q_valid for group in groups),
                          "zero_power_rows": sum(int((group.powers == 0).sum()) for group in groups)}
                   for name, groups in cohorts.items()}
    trace_summary = {}
    for name, groups in cohorts.items():
        flags = np.stack([trace_by_id[group.group_id][1] for group in groups])
        trace_summary[name] = {
            "valid_nominal_traces": int(flags[:, 0].sum()), "valid_all_five_traces": int(flags.all(1).sum()),
            "saved_zero_nominal_q_but_valid_trace": int(sum(not group.nominal_q_valid and flag[0]
                                                            for group, flag in zip(groups, flags))),
            "saved_zero_power_but_valid_trace_rows": sum(int(((group.powers == 0) & flag).sum())
                                                         for group, flag in zip(groups, flags)),
        }
    summary = {"schema_version": 1, "controls": controls, "data_counts": data_counts,
               "trace_summary": trace_summary, "cohort_metrics": metric_rows,
               "checkpoint_count_per_variant": {variant: len(models) for variant, models in all_models.items()},
               "source_sha256": source_before,
               "source_hashes_before_and_after_equal": source_before == {str(path): sha256(path) for path in source_paths},
               "comparison_controls": comparison_controls(metadata),
               "notes": [
                   "No training, PSO, or optical power solve was performed. Production policy uses beam traces only.",
                   "Raw metrics evaluate saved graph features and all decoded heads without stability overrides.",
                   "Production metrics independently trace geometry and beam validity; saved zero-power labels are not used to force zero predictions.",
                   "Initial validation designs were excluded from gradients but repeatedly used for checkpoint selection.",
                   "Own final feedback metrics measure replay fit. All feedback cohorts were adaptively selected, including cross-run comparisons.",
                   "Both runs use float64 geometry-only stencil models, matching architecture, normalization population, and grouped update budgets; recorded settings differ only in scale multiplier and experiment identifiers.",
                   "Training budgets count all optimizer steps executed; steps through selected epoch describe retained checkpoint progress within each stage.",
                   "Both runs use float64 selection reconstruction on CPU; saved versus recomputed score residuals are reported without widening the tolerance.",
                   "All 82 checkpoints are audited; both runs record and match all available historical feedback hashes. Run1 legacy multiplier defaults to one.",
                   "Selection objective values are comparable only within a run: response scales differ by ten, so comparing numerical joint scores across runs is not a performance ranking.",
               ]}
    for name, rows in (("checkpoint_audit", checkpoints), ("training_history", history),
                       ("cohort_metrics", metric_rows), ("cohort_groups", group_rows),
                       ("cohort_deltas", delta_rows), ("feedback_pre_post", evolution),
                       ("feedback_transfer", transfers), ("support", support_rows)):
        write_csv(output / f"{name}.csv", rows)
    write_json(output / "summary.json", summary)
    print(json.dumps({"output": str(output), "controls": controls,
                      "selected_metrics": [r for r in metric_rows if r["policy"] == "production"
                                           and r["cohort"] in ("initial_validation_fixed_q", "stencil1_feedback", "stencil2_feedback")]}, indent=2))


if __name__ == "__main__":
    main()
