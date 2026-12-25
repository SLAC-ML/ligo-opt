"""Read-only audit of stencil run1 and its pointwise run8 control.

No training, optimizer search, or optical power solve is performed. Production
inference uses beam traces, independently of saved zero-power solve labels.
"""

import argparse
import copy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import h5py
import numpy as np
import torch

from MLP.checkpoint import load_checkpoint as load_pointwise
from MLP.data import _node_attribute
from MLP.losses import PowerPredictionLoss
from MLP.predictor import MLPPowerPredictor
from MLP.stencil.checkpoint import load_checkpoint as load_stencil
from MLP.stencil.data import _validate_group, initial_delta_scale
from MLP.stencil.losses import GroupedStencilLoss
from MLP.stencil.model import decode_outputs
from MLP.stencil.predictor import _TraceModels
from MLP.training import _nominal_delta_validation_losses
from utils.training_groups import split_design_indices
from .dataset import DIRECTIONS, repo_path, write_csv, write_json


@dataclass
class SavedGroup:
    group_id: str
    source: str
    group_index: int
    round: int
    features: np.ndarray
    powers: np.ndarray
    steps: np.ndarray
    valid_fixed_q: bool
    nominal_q_valid: bool

    @property
    def deltas(self):
        return self.powers[1:] - self.powers[0]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_saved_groups(path, detector, *, round_number=0):
    """Use an explicit restricted graph loader, then the production validator."""
    from .saved_artifacts import load_graph_bytes

    path = Path(path)
    groups = []
    with h5py.File(path, "r") as handle:
        keys = sorted(handle, key=lambda key: int(key.removeprefix("sim_")))
        if keys != [f"sim_{number}" for number in range(len(keys))] or len(keys) % 5:
            raise ValueError(f"Expected complete consecutive five-row groups: {path}")
        if int(handle.attrs.get("design_group_size", 5)) != 5:
            raise ValueError("This run audit requires complete five-row feedback groups.")
        for start in range(0, len(keys), 5):
            features, powers = [], []
            for key in keys[start:start + 5]:
                graph = load_graph_bytes(bytes(handle[key][()]))
                features.append([
                    _node_attribute(graph, "ITM.p1.i", "Rc"),
                    _node_attribute(graph, "ETM.p1.i", "Rc"),
                    _node_attribute(graph, "ITM.p1.i", "q_re"),
                    _node_attribute(graph, "ITM.p1.i", "q_im"),
                ])
                nodes = [node for node in graph.nodes if f"p_{node.replace('.', '_')}" == detector]
                if len(nodes) != 1:
                    raise ValueError(f"Missing detector {detector} in {path}:{key}")
                powers.append(_node_attribute(graph, nodes[0], "pd"))
            features = torch.tensor(features, dtype=torch.float64)
            powers = torch.tensor(powers, dtype=torch.float64)
            steps, nominal_valid, fixed = _validate_group(
                features, powers, 0.0033, f"{path}:design_{start // 5}",
            )
            groups.append(SavedGroup(
                group_id=f"{path}:design_{start // 5}", source=str(path),
                group_index=start // 5, round=round_number,
                features=features.numpy(), powers=powers.numpy(), steps=steps.numpy(),
                valid_fixed_q=bool(fixed.all()), nominal_q_valid=nominal_valid,
            ))
    return groups


def raw_predictions(model, groups, variant):
    if variant == "stencil1":
        from MLP.stencil.features import BEAM_MODE, ROC_MODE, build_feature_batch
        if getattr(model, 'feature_mode', ROC_MODE) == BEAM_MODE:
            batch = build_feature_batch(np.stack([group.features[0, :2] for group in groups]))
            powers = np.full((len(groups), 5), np.nan)
            with torch.inference_mode():
                if batch.valid.any():
                    z, delta = decode_outputs(model(torch.tensor(batch.inputs[batch.valid], dtype=torch.float64)))
                    p = z.expm1()
                    powers[batch.valid] = torch.cat((p, p + delta), 1).numpy()
            # Undefined/out-of-domain beam features are not zero-power predictions.
            return powers
        inputs = torch.tensor(np.stack([group.features[0, :2] for group in groups]), dtype=torch.float64)
        with torch.inference_mode():
            outputs = model(inputs)
            nominal, deltas = decode_outputs(outputs)
            nominal = nominal.expm1()
            powers = torch.cat((nominal, nominal + deltas), dim=1).numpy()
        return powers
    inputs = torch.tensor(np.stack([group.features for group in groups]), dtype=torch.float32)
    with torch.inference_mode():
        return model(inputs.reshape(-1, 4)).double().expm1().numpy().reshape(-1, 5)


def trace_production_features(groups):
    """Reconstruct the original nominal/fixed-beam policy without power solves.

    A saved q=0 may mean a stable lock failure. It does not automatically mean
    a predictor beam trace fails, so validity is traced independently here.
    """
    from utils.finesse_base import gnn_base_kat

    working = _TraceModels(gnn_base_kat)
    all_features, all_flags = [], []
    for group in groups:
        features, flags = [], []
        nominal_q = None
        for index, row in enumerate(group.features):
            kat = working.update(*row[:2], q=nominal_q if index else None)
            names, values = MLPPowerPredictor._beam_q_values(kat)
            q = complex(values[names.index("q_ITM_p1_i")])
            if index == 0:
                nominal_q = q
            features.append([*row[:2], q.real, q.imag])
            flags.append(q != 0)
        all_features.append(features)
        all_flags.append(flags)
    return np.asarray(all_features), np.asarray(all_flags, dtype=bool)


def production_predictions(model, groups, variant, traced_features, trace_flags):
    if variant == "stencil1":
        predictions = raw_predictions(model, groups, variant)
        if getattr(model, 'feature_mode', 'rocs_v1') == 'rocs_log_beam_radii_v1':
            predictions[~trace_flags.all(axis=1), :] = np.nan
            return predictions
        predictions[~trace_flags[:, 0], :] = 0
        for partner in range(1, 5):
            predictions[~trace_flags[:, partner], partner] = 0
        return predictions
    inputs = torch.tensor(traced_features.reshape(-1, 4), dtype=torch.float32)
    flags = trace_flags.reshape(-1)
    predictions = np.zeros(len(inputs), dtype=float)
    with torch.inference_mode():
        predictions[flags] = model(inputs[flags]).double().expm1().flatten().numpy()
    return predictions.reshape(-1, 5)


def full_costs(powers, steps):
    """Vectorized calc_cost, with invalid powers retained as infinite cost."""
    powers = np.asarray(powers, dtype=float)
    steps = np.asarray(steps, dtype=float)
    valid = (np.isfinite(powers).all(axis=1) & (powers >= 0).all(axis=1)
             & (powers[:, 0] > 0) & np.isfinite(steps).all(axis=1) & (steps > 0).all(axis=1))
    differences = powers[:, 1:] - powers[:, :1]
    sensitivities = np.sum(np.abs(differences) / np.repeat(steps, 2, axis=1), axis=1)
    costs = np.full(len(powers), np.inf)
    costs[valid] = 0.5 / powers[valid, 0] + 0.5 * sensitivities[valid]
    return sensitivities, costs, valid


def _mean(values):
    return float(np.mean(values)) if np.size(values) else None


def metric_summary(groups, predicted, *, sign_threshold=0.1):
    truth = np.stack([group.powers for group in groups])
    steps = np.stack([group.steps for group in groups])
    true_delta = truth[:, 1:] - truth[:, :1]
    predicted_delta = predicted[:, 1:] - predicted[:, :1]
    errors = predicted_delta - true_delta
    true_sensitivity, true_cost, true_valid = full_costs(truth, steps)
    predicted_sensitivity, predicted_cost, predicted_valid = full_costs(predicted, steps)
    eligible = true_valid & predicted_valid
    significant = np.abs(true_delta) > sign_threshold
    summary = {
        "groups": len(groups), "rows": len(groups) * 5,
        "power_mae": _mean(np.abs(predicted - truth)),
        "nominal_power_mae": _mean(np.abs(predicted[:, 0] - truth[:, 0])),
        "power_max_abs_error": float(np.max(np.abs(predicted - truth))),
        "delta_mae": _mean(np.abs(errors)), "zero_delta_mae": _mean(np.abs(true_delta)),
        "delta_max_abs_error": float(np.max(np.abs(errors))),
        "mean_abs_predicted_delta": _mean(np.abs(predicted_delta)),
        "delta_sign_count": int(significant.sum()),
        "delta_sign_accuracy": _mean(np.sign(predicted_delta[significant]) == np.sign(true_delta[significant])),
        "negative_predicted_power_count": int((predicted < 0).sum()),
        "true_valid_cost_count": int(true_valid.sum()),
        "predicted_invalid_cost_count": int((true_valid & ~predicted_valid).sum()),
        "both_invalid_cost_count": int((~true_valid & ~predicted_valid).sum()),
        "false_feasible_cost_count": int((~true_valid & predicted_valid).sum()),
        "full_cost_sample_count": int(eligible.sum()),
        "sensitivity_mae": _mean(np.abs(predicted_sensitivity[eligible] - true_sensitivity[eligible])),
        "full_cost_mae": _mean(np.abs(predicted_cost[eligible] - true_cost[eligible])),
        "full_cost_bias": _mean(predicted_cost[eligible] - true_cost[eligible]),
        "optimistic_cost_count": int((predicted_cost[eligible] < true_cost[eligible]).sum()),
        "delta_to_zero_ratio": float(np.mean(np.abs(errors)) / np.mean(np.abs(true_delta)))
            if np.mean(np.abs(true_delta)) > 0 else None,
    }
    for threshold, suffix in ((1e-4, "_1e4"),):
        selected = np.abs(true_delta) > threshold
        summary[f"delta_sign_count{suffix}"] = int(selected.sum())
        summary[f"delta_sign_accuracy{suffix}"] = _mean(
            np.sign(predicted_delta[selected]) == np.sign(true_delta[selected]))
    for axis, start in (("ITM", 0), ("ETM", 2)):
        true_pair = true_delta[:, start:start + 2]
        pred_pair = predicted_delta[:, start:start + 2]
        true_negative = (true_pair < 0).all(axis=1)
        pred_negative = (pred_pair < 0).all(axis=1)
        summary[f"true_both_negative_{axis}_count"] = int(true_negative.sum())
        summary[f"predicted_both_negative_{axis}_count"] = int(pred_negative.sum())
        summary[f"both_negative_{axis}_accuracy"] = _mean(true_negative == pred_negative)
        summary[f"odd_{axis}_mae"] = _mean(np.abs((pred_pair[:, 0] - pred_pair[:, 1]
                                                     - true_pair[:, 0] + true_pair[:, 1]) / 2))
        summary[f"even_{axis}_mae"] = _mean(np.abs((pred_pair.sum(axis=1) - true_pair.sum(axis=1)) / 2))
    return summary


def prediction_records(groups, predicted, trace_flags, identifiers):
    truth = np.stack([group.powers for group in groups])
    steps = np.stack([group.steps for group in groups])
    true_sensitivity, true_cost, _ = full_costs(truth, steps)
    pred_sensitivity, pred_cost, _ = full_costs(predicted, steps)
    group_rows, delta_rows = [], []
    for index, group in enumerate(groups):
        itm, etm = group.features[0, :2]
        true_delta, pred_delta = group.deltas, predicted[index, 1:] - predicted[index, 0]
        base = {**identifiers, "round": group.round, "group_index": group.group_index,
                "group_id": group.group_id, "ITM_Rc": float(itm), "ETM_Rc": float(etm),
                "valid_fixed_q": group.valid_fixed_q,
                "production_nominal_valid": bool(trace_flags[index, 0]),
                "g_factor": float((1 + 3994.47 / itm) * (1 - 3994.47 / etm))}
        group_rows.append({**base, "true_nominal_power": float(group.powers[0]),
                           "predicted_nominal_power": float(predicted[index, 0]),
                           "nominal_power_error": float(predicted[index, 0] - group.powers[0]),
                           "power_mae": float(np.mean(np.abs(predicted[index] - group.powers))),
                           "delta_mae": float(np.mean(np.abs(pred_delta - true_delta))),
                           "zero_delta_mae": float(np.mean(np.abs(true_delta))),
                           "true_sensitivity": float(true_sensitivity[index]),
                           "predicted_sensitivity": float(pred_sensitivity[index]),
                           "true_full_cost": float(true_cost[index]) if np.isfinite(true_cost[index]) else None,
                           "predicted_full_cost": float(pred_cost[index]) if np.isfinite(pred_cost[index]) else None,
                           "cost_error": float(pred_cost[index] - true_cost[index])
                               if np.isfinite(pred_cost[index]) and np.isfinite(true_cost[index]) else None})
        for direction, true, pred, tp, pp in zip(DIRECTIONS[1:], true_delta, pred_delta,
                                                group.powers[1:], predicted[index, 1:]):
            delta_rows.append({**base, "direction": direction, "true_delta": float(true),
                               "predicted_delta": float(pred), "delta_error": float(pred - true),
                               "true_power": float(tp), "predicted_power": float(pp)})
    return group_rows, delta_rows


def selection_score(model, payload, groups, variant, *, batch_size=None):
    metadata = payload["training_metadata"]
    if variant == "stencil1":
        from MLP.stencil.features import BEAM_MODE, build_feature_batch
        inputs = np.stack([group.features[0, :2] for group in groups])
        if getattr(model, 'feature_mode', None) == BEAM_MODE:
            batch = build_feature_batch(inputs, feature_config=metadata['feature_config'])
            if not batch.valid.all():
                raise ValueError('Selection cohort contains unavailable beam features.')
            inputs = batch.inputs
        x = torch.tensor(inputs, dtype=torch.float64, device=next(model.parameters()).device)
        targets = torch.tensor([[math.log1p(group.powers[0])] for group in groups], dtype=torch.float64)
        deltas = torch.tensor(np.stack([group.deltas for group in groups]), dtype=torch.float64)
        with torch.inference_mode():
            loss = GroupedStencilLoss(metadata["loss_config"], metadata["delta_scale_w"])
            return float(loss(model(x), targets, deltas, torch.ones_like(deltas, dtype=torch.bool)).mean())
    x = torch.tensor(np.stack([group.features for group in groups]), dtype=torch.float32).reshape(-1, 4)
    # Match PowerDataset: retain float64 log labels from the saved scalar power.
    y = torch.tensor([[math.log1p(power)] for group in groups for power in group.powers], dtype=torch.float64)
    nominal = torch.arange(len(groups)).repeat_interleave(5) * 5
    device = next(model.parameters()).device
    batch_size = metadata["hyperparams"]["batch_size"] if batch_size is None else batch_size
    with torch.inference_mode():
        predictions = torch.cat([model(batch.to(device)).cpu() for batch in x.split(batch_size)])
        scores = _nominal_delta_validation_losses(predictions, y, PowerPredictionLoss(metadata["loss_config"]),
                                                  nominal, torch.full((len(y),), 5), metadata["delta_scale_w"])
    return scores["validation_nominal_delta_loss"]


def audit_checkpoints(metadata, groups, variant):
    base = repo_path(metadata["files"]["base_checkpoint"])
    base_payload = torch.load(base, map_location="cpu", weights_only=True)
    base_meta = base_payload["training_metadata"]
    base_digest = sha256(base)
    base_data = repo_path(metadata["files"]["base_data"])
    base_data_digest = sha256(base_data)
    train_rows, val_rows = split_design_indices(500, seed=9302, group_size=5)
    train_groups = [row // 5 for row in train_rows[::5]]
    val_groups = [row // 5 for row in val_rows[::5]]
    x = torch.tensor(np.stack([group.features[0, :2] for group in groups])[train_groups], dtype=torch.float64)
    deltas = torch.tensor(np.stack([group.deltas for group in groups])[train_groups], dtype=torch.float64)
    # The scale floor belongs to the training-only reference RMS. Stencil
    # multiplier experiments apply alpha once after that floor; legacy saved
    # checkpoints predate alpha and therefore retain alpha=1.
    exact_rms = initial_delta_scale(
        deltas, torch.ones_like(deltas, dtype=torch.bool),
        floor_w=base_meta["loss_config"].get("delta_scale_floor_w", 1.0),
    )
    multiplier = base_meta.get("delta_scale_multiplier", 1.0)
    effective_scale = exact_rms * multiplier
    reference_scale = base_meta.get("delta_scale_reference_w", exact_rms)
    trainfeatures = torch.tensor(np.stack([group.features for group in groups])[train_groups],
                                 dtype=torch.float32).reshape(-1, 4)
    expected_mean = x.mean(0) if variant == "stencil1" else trainfeatures.mean(0)
    expected_scale = x.std(0, unbiased=False) if variant == "stencil1" else trainfeatures.std(0, unbiased=False)
    records, histories, models = [], [], {}
    all_checks = []
    for number in range(41):
        path = base if number == 0 else repo_path(metadata["files"]["finetune_checkpoint_template"].format(number))
        model, payload = (load_stencil if variant == "stencil1" else load_pointwise)(path, device="cpu")
        current = payload["training_metadata"]
        checks = {
            "round_matches": current.get("current_round") == number,
            "base_data_hash_matches": current.get("base_data_sha256") == base_data_digest,
            "train_split_matches": current.get("train_indices") == train_rows,
            "validation_split_matches": current.get("validation_indices") == val_rows,
            "frozen_mean_matches": torch.equal(payload["state_dict"]["input_mean"], base_payload["state_dict"]["input_mean"]),
            "frozen_scale_matches": torch.equal(payload["state_dict"]["input_scale"], base_payload["state_dict"]["input_scale"]),
            "normalization_mean_matches_training": torch.allclose(model.input_mean, expected_mean, rtol=0, atol=1e-10 if variant == "stencil1" else 1e-3),
            "normalization_scale_matches_training": torch.allclose(model.input_scale, expected_scale, rtol=0, atol=1e-10 if variant == "stencil1" else 1e-3),
            "delta_scale_matches_training_rms": math.isclose(current["delta_scale_w"], effective_scale, rel_tol=1e-12),
            "delta_scale_reference_matches_training_rms": math.isclose(
                current.get("delta_scale_reference_w", exact_rms), exact_rms, rel_tol=1e-12),
            "delta_scale_multiplier_frozen": current.get("delta_scale_multiplier", 1.0) == multiplier,
            "delta_scale_multiplier_matches_hyperparams": current["hyperparams"].get("delta_scale_multiplier", 1.0) == multiplier,
            "delta_scale_reference_frozen": current.get("delta_scale_reference_w", exact_rms) == reference_scale,
            "loss_config_matches": current["loss_config"] == base_meta["loss_config"],
            "selection_matches": current["checkpoint_selection"] == "nominal_delta_loss",
            "row_count_matches": current["training_row_count"] == 400 + number * 5,
            "validation_count_matches": current["validation_row_count"] == 100,
            "split_seed_matches": current["split_seed"] == 9302,
            "group_split_matches": variant != "stencil1" or (
                current["train_group_indices"] == train_groups
                and current["validation_group_indices"] == val_groups),
            "perturbation_fraction_matches": current.get("perturbation_fraction", 0.0033) == 0.0033,
        }
        minimum = current["selection_rule_minima"]["nominal_delta_loss"]
        checks["best_epoch_matches_minimum"] = current["best_epoch"] == minimum["epoch"]
        checks["best_score_matches_minimum"] = current["best_selection_score"] == minimum["score"]
        selected_groups = [groups[index] for index in val_groups]
        cpu_score = selection_score(model, payload, selected_groups, variant)
        # Original scalar fitting used CUDA float32 forwards in 32-row batches,
        # followed by CPU float64 loss calculations. Reproduce that arithmetic
        # and report independent CPU drift rather than widening its tolerance.
        score_device = "cuda" if variant == "pointwise8" and torch.cuda.is_available() else "cpu"
        score_model = copy.deepcopy(model).to(score_device) if score_device == "cuda" else model
        score = selection_score(score_model, payload, selected_groups, variant)
        tolerance = 1e-12 if score_device == "cuda" else 1e-10 if variant == "stencil1" else 1e-5
        checks["saved_weights_match_selection_score"] = math.isclose(
            score, current["best_selection_score"], rel_tol=0, abs_tol=tolerance)
        if number:
            checks["base_checkpoint_hash_matches"] = current["base_checkpoint_sha256"] == base_digest
            previous = base if number == 1 else repo_path(metadata["files"]["finetune_checkpoint_template"].format(number - 1))
            checks["previous_filename_matches"] = current["previous_checkpoint_filename"] == previous.name
            checks["replay_rounds_match"] = current["replay_rounds"] == list(range(1, number))
            checks["newest_weight_matches"] = current["newest_round_weight"] == 100
            if "round_data_sha256" in current:
                checks["round_hashes_match"] = all(
                    current["round_data_sha256"][str(r)] == sha256(repo_path(metadata["files"]["round_data_template"].format(r)))
                    for r in range(1, number + 1))
            checks["round_counts_match"] = current["round_data_counts"] == {str(r): 5 for r in range(1, number + 1)}
        expected_updates = math.ceil((400 + 5 * number) / 32)
        if variant == "stencil1":
            checks["dtype_matches"] = all(value.dtype == torch.float64 for value in payload["state_dict"].values())
            checks["update_budget_matches"] = current["optimizer_updates_per_epoch"] == expected_updates
            checks["total_update_budget_matches"] = current["optimizer_update_count"] == expected_updates * current["hyperparams"]["n_epochs"]
        else:
            checks["dtype_matches"] = all(value.dtype == torch.float32 for value in payload["state_dict"].values())
        all_checks.append(checks)
        record = {
            "variant": variant, "round": number, "model_label": f"{variant}_round{number}",
            "checkpoint": str(path), "checkpoint_sha256": sha256(path),
            "best_epoch": current["best_epoch"], "best_selection_score": current["best_selection_score"],
            "recomputed_selection_score": score, "selection_score_residual": score - current["best_selection_score"],
            "selection_reconstruction_device": score_device,
            "selection_reconstruction_batch_size": len(val_groups) if variant == "stencil1" else current["hyperparams"]["batch_size"],
            "selection_score_absolute_tolerance": tolerance,
            "cpu_batched_selection_score": cpu_score,
            "cpu_batched_selection_score_residual": cpu_score - current["best_selection_score"],
            "cpu_whole_split_selection_score": selection_score(model, payload, selected_groups, variant, batch_size=100),
            "best_epoch_in_sampled_history": any(row["epoch"] == current["best_epoch"] for row in current["history"]),
            "sampled_history_score_gap_above_best": min(
                (row["selection_score"] - current["best_selection_score"] for row in current["history"]
                 if row["epoch"] != current["best_epoch"]), default=None),
            "all_row_power_minimum_epoch": current["selection_rule_minima"]["all_row_power_loss"]["epoch"],
            "selection_changes_epoch_vs_power": current["best_epoch"] != current["selection_rule_minima"]["all_row_power_loss"]["epoch"],
            "training_rows": 400 + 5 * number, "training_groups": 80 + number,
            "validation_groups": 20, "epochs": current["hyperparams"]["n_epochs"],
            "optimizer_updates_per_epoch": expected_updates,
            "optimizer_updates_planned": expected_updates * current["hyperparams"]["n_epochs"],
            "optimizer_updates_through_selected_epoch": expected_updates * current["best_epoch"],
            "newest_weight": current.get("newest_round_weight", 1),
            "round_data_hashes_recorded": "round_data_sha256" in current,
            "delta_scale_w": current["delta_scale_w"],
            "delta_scale_reference_w": current.get("delta_scale_reference_w", exact_rms),
            "delta_scale_multiplier": current.get("delta_scale_multiplier", 1.0),
            "selected_nominal_loss": current["best_validation_scores"]["validation_nominal_loss"],
            "selected_delta_loss": current["best_validation_scores"]["validation_delta_loss"],
            "selected_weighted_delta_loss": current["loss_config"]["delta_weight"] * current["best_validation_scores"]["validation_delta_loss"],
            **checks,
        }
        records.append(record)
        for row in current["history"]:
            histories.append({"variant": variant, "round": number,
                              "model_label": f"{variant}_round{number}", **row})
        models[number] = model
    controls = {"all_checks_pass": all(all(checks.values()) for checks in all_checks),
                "failed_checks": [{"round": i, "failed": [key for key, value in checks.items() if not value]}
                                  for i, checks in enumerate(all_checks) if not all(checks.values())],
                "delta_scale_recomputed_w": exact_rms,
                "delta_scale_reference_recomputed_w": exact_rms,
                "delta_scale_effective_recomputed_w": effective_scale,
                "delta_scale_multiplier": multiplier,
                "train_group_indices": train_groups,
                "validation_group_indices": val_groups,
                "normalization_expected_mean": expected_mean.tolist(),
                "normalization_expected_scale": expected_scale.tolist()}
    controls.update({
        "selection_reconstruction_devices": sorted({row["selection_reconstruction_device"] for row in records}),
        "max_selection_score_absolute_residual": max(abs(row["selection_score_residual"]) for row in records),
        "max_cpu_batched_selection_score_absolute_residual": max(abs(row["cpu_batched_selection_score_residual"]) for row in records),
        "max_cpu_whole_split_selection_score_absolute_residual": max(abs(row["cpu_whole_split_selection_score"] - row["best_selection_score"]) for row in records),
        "minimum_sampled_history_score_gap_above_best": min(row["sampled_history_score_gap_above_best"] for row in records),
        "historical_round_hashes_recorded": all(row["round_data_hashes_recorded"] for row in records[1:]),
    })
    return records, histories, models, controls


def feedback_evolution(variant, models, groups, traced, flags):
    rows, transfer = [], []
    for number in range(1, 41):
        current = [groups[number - 1]]
        for stage, index in (("pre", number - 1), ("post", number), ("final", 40)):
            prediction = production_predictions(models[index], current, variant,
                                                traced[number - 1:number], flags[number - 1:number])
            metrics = metric_summary(current, prediction)
            rows.append({"variant": variant, "round": number, "stage": stage,
                         "checkpoint_round": index,
                         "exposure": "new_unseen_feedback" if stage == "pre" else "own_feedback_replay_fit",
                         **metrics})
        future = groups[number:]
        if future:
            prediction = production_predictions(models[number], future, variant, traced[number:], flags[number:])
            transfer.append({"variant": variant, "round": number,
                             "exposure": "later_adaptive_feedback_not_yet_trained",
                             **metric_summary(future, prediction)})
    return rows, transfer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="analysis/surrogate_diagnostics/outputs/stencil_run1_checkpoints")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate this audit's named evidence files.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = repo_path(args.output)
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Analysis output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "stencil1": json.loads(repo_path("MLP/stencil/data/run1/metadata.json").read_text()),
        "pointwise8": json.loads(repo_path("MLP/data/run8/metadata.json").read_text()),
    }
    detector = metadata["stencil1"]["settings"]["objective"]["detector"]
    base_path = repo_path(metadata["stencil1"]["files"]["base_data"])
    reference_path = repo_path(metadata["pointwise8"]["files"]["base_data"])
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
    train = controls["stencil1"]["train_group_indices"]
    validation = controls["stencil1"]["validation_group_indices"]
    cohorts = {"initial_all": initial, "initial_train": [initial[i] for i in train],
               "initial_validation": [initial[i] for i in validation]}
    for name, groups in list(cohorts.items()):
        cohorts[name + "_fixed_q"] = [group for group in groups if group.valid_fixed_q]
    cohorts.update({"stencil1_feedback": feedback["stencil1"], "pointwise8_feedback": feedback["pointwise8"]})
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
            inputs = (np.stack([group.features[0, :2] for group in groups]) if variant == "stencil1" else
                      np.stack([group.features for group in groups]).reshape(-1, 4))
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
    source_paths = [Path(__file__).resolve(), base_path, reference_path]
    for variant, meta in metadata.items():
        source_paths.extend(repo_path(meta["files"]["round_data_template"].format(r)) for r in range(1, 41))
        source_paths.extend([repo_path(meta["files"]["base_checkpoint"]),
                             repo_path(meta["files"]["data_directory"]) / "metadata.json"])
        source_paths.extend(repo_path(meta["files"]["finetune_checkpoint_template"].format(r)) for r in range(1, 41))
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
               "source_sha256": {str(path): sha256(path) for path in source_paths},
               "notes": [
                   "No training, PSO, or optical power solve was performed. Production policy uses beam traces only.",
                   "Raw metrics evaluate saved graph features and all decoded heads without stability overrides.",
                   "Production metrics independently trace geometry and beam validity; saved zero-power labels are not used to force zero predictions.",
                   "Initial validation designs were excluded from gradients but repeatedly used for checkpoint selection.",
                   "Own final feedback metrics measure replay fit. All feedback cohorts were adaptively selected, including cross-run comparisons.",
                   "The representation comparison also changes float32/float64 precision, input count, normalization population, and grouped batching; no isolated architecture claim is made.",
                   "Training budgets count all optimizer steps executed; steps through selected epoch describe retained checkpoint progress within each stage.",
                   "Pointwise selection reconstruction uses original CUDA float32 forwards in 32-row batches when available; independent CPU score drift is retained separately. Stencil float64 reconstruction uses CPU.",
                   "Legacy pointwise8 checkpoints do not record historical feedback hashes; stencil checkpoints record and match every historical feedback HDF5 hash.",
               ]}
    for name, rows in (("checkpoint_audit", checkpoints), ("training_history", history),
                       ("cohort_metrics", metric_rows), ("cohort_groups", group_rows),
                       ("cohort_deltas", delta_rows), ("feedback_pre_post", evolution),
                       ("feedback_transfer", transfers), ("support", support_rows)):
        write_csv(output / f"{name}.csv", rows)
    write_json(output / "summary.json", summary)
    print(json.dumps({"output": str(output), "controls": controls,
                      "selected_metrics": [r for r in metric_rows if r["policy"] == "production"
                                           and r["cohort"] in ("initial_validation_fixed_q", "stencil1_feedback", "pointwise8_feedback")]}, indent=2))


if __name__ == "__main__":
    main()
