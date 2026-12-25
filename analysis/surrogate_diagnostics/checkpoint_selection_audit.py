"""Audit saved checkpoint choices without retraining or running optical models.

Power-loss minima and nominal/delta minima are compared within the *same*
saved training history. This does not construct an alternative feedback chain:
unchosen epoch weights were not saved, and subsequent PSO samples are adaptive.
"""

import argparse
import json
from pathlib import Path

import torch

from MLP.checkpoint import load_checkpoint
from .dataset import fingerprints, repo_path, write_csv, write_json
from .training_audit import _load_run


def _selection_row(run, round_number, path, metadata):
    """Keep historical power loss distinct from the actual selection score."""
    history = metadata["history"]
    power = min(history, key=lambda row: row.get("validation_power_loss", row["validation_loss"]))
    nominal_rows = [row for row in history if "validation_nominal_delta_loss" in row]
    nominal = min(nominal_rows, key=lambda row: row["validation_nominal_delta_loss"]) if nominal_rows else None
    rule = metadata.get("checkpoint_selection", "all_row_power_loss")
    selected = next(row for row in history if row["epoch"] == metadata["best_epoch"])
    expected = nominal if rule == "nominal_delta_loss" else power
    if expected is None:
        raise ValueError("Selected nominal/delta rule has no nominal/delta history.")
    minimum = metadata.get("selection_rule_minima", {})
    for name, row, key in (("all_row_power_loss", power, "validation_loss"),
                           ("nominal_delta_loss", nominal, "validation_nominal_delta_loss")):
        if name in minimum and (row is None or minimum[name]["epoch"] != row["epoch"]
                                or minimum[name]["score"] != row[key]):
            raise ValueError("Recorded checkpoint-rule minimum disagrees with history.")
    score_key = "validation_nominal_delta_loss" if rule == "nominal_delta_loss" else "validation_loss"
    best_score = metadata.get("best_selection_score", metadata["best_validation_loss"])
    consistent = (metadata["best_epoch"] == expected["epoch"]
                  and best_score == selected[score_key]
                  and metadata["best_validation_loss"] == selected["validation_loss"])
    if not consistent:
        raise ValueError("Saved checkpoint metadata disagrees with its selection rule.")
    loss_config = metadata.get("loss_config") or {}
    hyperparam_loss = (metadata.get("hyperparams") or {}).get("loss") or {}
    delta_weight = loss_config.get("delta_weight", hyperparam_loss.get("delta_weight", 1.0))
    delta_weight = 1.0 if delta_weight is None else float(delta_weight)
    raw_delta_loss = selected.get("validation_delta_loss")
    weighted_delta_loss = delta_weight * raw_delta_loss if raw_delta_loss is not None else None
    combined_loss = selected.get("validation_nominal_delta_loss")
    return {
        "run": run, "round": round_number, "checkpoint": str(path),
        "checkpoint_selection": rule, "best_epoch": metadata["best_epoch"],
        "power_best_epoch": power["epoch"],
        "nominal_delta_best_epoch": nominal["epoch"] if nominal else None,
        "different_rule_winner": (power["epoch"] != nominal["epoch"]) if nominal else None,
        "selected_epoch_matches_rule": consistent,
        "best_selection_score": best_score,
        "selected_validation_power_loss": selected["validation_loss"],
        "selected_validation_nominal_loss": selected.get("validation_nominal_loss"),
        "selected_validation_delta_loss": selected.get("validation_delta_loss"),
        "selected_validation_nominal_delta_loss": selected.get("validation_nominal_delta_loss"),
        "delta_weight": delta_weight,
        "selected_weighted_delta_loss": weighted_delta_loss,
        "selected_delta_fraction": (weighted_delta_loss / combined_loss)
        if weighted_delta_loss is not None and combined_loss else None,
        "selected_validation_nominal_power_mae": selected.get("nominal_power_mae"),
        "selected_validation_delta_mae": selected.get("delta_mae"),
        "delta_scale_w": metadata.get("delta_scale_w"),
        "history_rows": len(history),
        "validation_mode": metadata["validation_mode"],
        "training_row_count": metadata["training_row_count"],
    }


def _without_selection(settings):
    return {key: value for key, value in settings.items() if key != "checkpoint_selection"}


def _without_delta_weight(settings):
    """Compare settings while retaining every loss choice except its delta weight."""
    return {key: ({name: item for name, item in value.items() if name != "delta_weight"}
                  if key == "loss" else value)
            for key, value in settings.items()}


def _pso_seed_note(target_settings, reference_settings):
    """Describe the saved PSO controls without applying old-run assumptions."""
    controls = [settings["pso"] for settings in (reference_settings, target_settings)]
    if all(control.get("seed") is not None for control in controls):
        same_schedule = all(controls[0].get(key) == controls[1].get(key)
                            for key in ("seed", "round_seed_rule", "round_seeds", "rng"))
        return ("Both runs record a PSO seed and round seed schedule; "
                + ("the recorded schedules match." if same_schedule
                   else "the recorded schedules differ."))
    if any(control.get("seed") is not None for control in controls):
        return ("Only one run records an explicit PSO seed; this is not a matched-seed comparison. "
                "The initial-data sampling seed is a separate control.")
    return ("Neither run records an explicit PSO seed. The initial-data sampling seed "
            "does not establish a repeatable PSO trajectory.")


def _weight_rule_row(run, round_number, metadata, reference_weight):
    """Rank saved epochs under two weights without inventing alternate training."""
    history = [row for row in metadata["history"]
               if "validation_nominal_loss" in row and "validation_delta_loss" in row]
    if not history:
        return None
    config = metadata.get("loss_config") or (metadata.get("hyperparams") or {}).get("loss") or {}
    target_weight = config.get("delta_weight", 1.0)
    target_weight = 1.0 if target_weight is None else float(target_weight)
    reference = min(history, key=lambda row: row["validation_nominal_loss"]
                    + reference_weight * row["validation_delta_loss"])
    target = min(history, key=lambda row: row["validation_nominal_loss"]
                 + target_weight * row["validation_delta_loss"])
    result = {
        "run": run, "round": round_number,
        "reference_delta_weight": reference_weight, "target_delta_weight": target_weight,
        "saved_best_epoch": metadata["best_epoch"],
        "reference_weight_best_epoch": reference["epoch"],
        "target_weight_best_epoch": target["epoch"],
        "different_weight_winner": reference["epoch"] != target["epoch"],
        "target_weight_minimum_matches_saved_epoch": target["epoch"] == metadata["best_epoch"],
    }
    for label, row in (("reference_weight_choice", reference), ("target_weight_choice", target)):
        for key in ("validation_loss", "validation_nominal_loss", "validation_delta_loss",
                    "nominal_power_mae", "delta_mae", "delta_sign_accuracy", "perturbation_cost_mae"):
            result[f"{label}_{key}"] = row.get(key)
        result[f"{label}_reference_weight_score"] = (
            row["validation_nominal_loss"] + reference_weight * row["validation_delta_loss"])
        result[f"{label}_target_weight_score"] = (
            row["validation_nominal_loss"] + target_weight * row["validation_delta_loss"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=int, default=5)
    parser.add_argument("--reference-run", type=int, default=4)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.run == args.reference_run:
        raise ValueError("Target and reference runs must differ.")
    output = repo_path(args.output)
    if output.exists():
        raise FileExistsError(f"Audit output already exists: {output}")
    torch.set_num_threads(1)
    target, reference = _load_run(args.run), _load_run(args.reference_run)
    rows, paths, models, metadata_by_stage, sample_paths = [], [Path(__file__).resolve()], {}, {}, {}
    for run in (reference, target):
        manifest = json.loads(run["manifest_path"].read_text())
        paths.extend([run["manifest_path"], Path(run["groups"][0].source)])
        sample_paths[run["run"]] = repo_path(manifest["files"]["initial_samples"])
        paths.append(sample_paths[run["run"]])
        for number in range(manifest["settings"]["experiment"]["planned_rounds"] + 1):
            path = run["checkpoint"] if number == 0 else repo_path(
                manifest["files"]["finetune_checkpoint_template"].format(number))
            if number == 0:
                model, payload = run["model"], run["payload"]
            else:
                model, payload = load_checkpoint(path, device="cpu")
            paths.append(path)
            rows.append(_selection_row(run["run"], number, path, payload["training_metadata"]))
            models[(run["run"], number)] = model.state_dict()
            metadata_by_stage[(run["run"], number)] = payload["training_metadata"]
    tm, rm = (run["payload"]["training_metadata"] for run in (target, reference))
    th, rh = tm["history"], rm["history"]
    common_keys = sorted(set.intersection(*(set(row) for row in th + rh)))
    history_equal = len(th) == len(rh) and all(
        {key: a[key] for key in common_keys} == {key: b[key] for key in common_keys}
        for a, b in zip(th, rh))
    equal_stages = []
    for number in range(len(rows) // 2):
        target_state, reference_state = models[(args.run, number)], models[(args.reference_run, number)]
        if target_state.keys() == reference_state.keys() and all(
                torch.equal(target_state[key], reference_state[key]) for key in target_state):
            equal_stages.append(number)
    tsettings, rsettings = (json.loads(run["manifest_path"].read_text())["settings"]
                           for run in (target, reference))
    target_rows = [row for row in rows if row["run"] == args.run]
    reference_weight = next(row["delta_weight"] for row in rows
                            if row["run"] == args.reference_run and row["round"] == 0)
    weight_rows = [_weight_rule_row(args.run, row["round"],
                   metadata_by_stage[(args.run, row["round"])], reference_weight)
                   for row in target_rows]
    weight_rows = [row for row in weight_rows if row is not None]
    weight_changed = [row for row in weight_rows if row["different_weight_winner"]]
    changed = [row["round"] for row in target_rows if row["different_rule_winner"]]
    same = [row["round"] for row in target_rows if not row["different_rule_winner"]]
    changed_metrics = []
    for row in target_rows:
        if not row["different_rule_winner"]:
            continue
        history = metadata_by_stage[(args.run, row["round"])]["history"]
        old = next(item for item in history if item["epoch"] == row["power_best_epoch"])
        new = next(item for item in history if item["epoch"] == row["nominal_delta_best_epoch"])
        item = {"round": row["round"], "power_best_epoch": old["epoch"],
                "nominal_delta_best_epoch": new["epoch"]}
        for key in ("validation_power_loss", "validation_nominal_loss", "validation_delta_loss",
                    "validation_nominal_delta_loss", "power_mae", "nominal_power_mae", "delta_mae",
                    "delta_sign_accuracy", "perturbation_cost_mae"):
            item[f"power_choice_{key}"] = old[key]
            item[f"nominal_delta_choice_{key}"] = new[key]
        changed_metrics.append(item)
    source_hashes = fingerprints(paths)
    sample_hashes = {f"run{number}": {str(path): source_hashes[str(path)]}
                     for number, path in sample_paths.items()}
    result = {
        "target_run": args.run, "reference_run": args.reference_run,
        "controls": {
            "same_initial_data_sha256": tm["base_data_sha256"] == rm["base_data_sha256"],
            "same_initial_samples_sha256": source_hashes[str(sample_paths[args.run])] ==
                                           source_hashes[str(sample_paths[args.reference_run])],
            "initial_data_sha256": {f"run{run['run']}": run["payload"]["training_metadata"]["base_data_sha256"]
                                    for run in (reference, target)},
            "same_initial_features": len(target["groups"]) == len(reference["groups"]) and all(
                torch.equal(a.x, b.x) for a, b in zip(target["groups"], reference["groups"])),
            "same_initial_labels": len(target["groups"]) == len(reference["groups"]) and all(
                torch.equal(a.y, b.y) for a, b in zip(target["groups"], reference["groups"])),
            "same_train_indices": tm["train_indices"] == rm["train_indices"],
            "same_validation_indices": tm["validation_indices"] == rm["validation_indices"],
            "same_split_seed": tm["split_seed"] == rm["split_seed"],
            "same_delta_scale_w": tm["delta_scale_w"] == rm["delta_scale_w"],
            "same_base_hyperparams_except_selection": _without_selection(tm["hyperparams"]) == _without_selection(rm["hyperparams"]),
            "same_base_settings_except_selection": _without_selection(tsettings["training"]["base"]) == _without_selection(rsettings["training"]["base"]),
            "same_finetune_settings_except_selection": _without_selection(tsettings["training"]["finetune"]) == _without_selection(rsettings["training"]["finetune"]),
            "same_base_hyperparams_except_delta_weight": _without_delta_weight(tm["hyperparams"]) == _without_delta_weight(rm["hyperparams"]),
            "same_base_settings_except_delta_weight": _without_delta_weight(tsettings["training"]["base"]) == _without_delta_weight(rsettings["training"]["base"]),
            "same_finetune_settings_except_delta_weight": _without_delta_weight(tsettings["training"]["finetune"]) == _without_delta_weight(rsettings["training"]["finetune"]),
            "base_delta_weights": {f"run{number}": next(row["delta_weight"] for row in rows
                                   if row["run"] == number and row["round"] == 0)
                                   for number in (args.reference_run, args.run)},
            "same_checkpoint_selection": tm.get("checkpoint_selection", "all_row_power_loss") == rm.get("checkpoint_selection", "all_row_power_loss"),
            "same_pso_settings": tsettings["pso"] == rsettings["pso"],
            "same_objective_settings": tsettings["objective"] == rsettings["objective"],
            "same_model_architecture": tsettings["mlp"] == rsettings["mlp"],
            "pso_seed_recorded": tsettings["pso"].get("seed") is not None,
        },
        "base_equivalence": {
            "shared_history_fields": common_keys,
            "history_rows": len(th), "shared_history_fields_exact_match": history_equal,
            "state_dict_exact_match": 0 in equal_stages,
            "same_model_state_rounds": equal_stages,
        },
        "target_selection": {
            "checkpoint_count": len(target_rows),
            "base_different_winner": 0 in changed,
            "different_winner_rounds": changed, "same_winner_rounds": same,
            "fine_tune_different_winner_count": sum(number > 0 for number in changed),
            "metadata_consistent": all(row["selected_epoch_matches_rule"] for row in target_rows),
            "changed_nominal_loss_improvement_count": sum(
                row["nominal_delta_choice_validation_nominal_loss"] < row["power_choice_validation_nominal_loss"]
                for row in changed_metrics),
            "changed_delta_loss_improvement_count": sum(
                row["nominal_delta_choice_validation_delta_loss"] < row["power_choice_validation_delta_loss"]
                for row in changed_metrics),
            "changed_delta_mae_improvement_count": sum(
                row["nominal_delta_choice_delta_mae"] < row["power_choice_delta_mae"]
                for row in changed_metrics),
        },
        "weighting_selection_summary": {
            "reference_delta_weight": reference_weight,
            "target_delta_weights": sorted({row["target_delta_weight"] for row in weight_rows}),
            "checkpoint_count": len(weight_rows),
            "different_weight_winner_rounds": [row["round"] for row in weight_changed],
            "fine_tune_different_weight_winner_count": sum(row["round"] > 0 for row in weight_changed),
            "base_different_weight_winner": any(row["round"] == 0 for row in weight_changed),
            "target_minima_match_saved_epochs": all(row["target_weight_minimum_matches_saved_epoch"]
                                                    for row in weight_rows),
            "changed_raw_delta_loss_improvement_count": sum(
                row["target_weight_choice_validation_delta_loss"] < row["reference_weight_choice_validation_delta_loss"]
                for row in weight_changed),
            "changed_delta_mae_improvement_count": sum(
                row["target_weight_choice_delta_mae"] < row["reference_weight_choice_delta_mae"]
                for row in weight_changed if row["target_weight_choice_delta_mae"] is not None
                and row["reference_weight_choice_delta_mae"] is not None),
        },
        "checkpoints": rows,
        "changed_winner_metrics": changed_metrics,
        "notes": [
            "Round 0 is base training; rounds 1-40 are feedback fine-tuning.",
            "An alternative-rule minimum in a saved history is a local counterfactual choice only; its weights were not saved and it is not a complete alternative feedback replay.",
            "Older histories may omit nominal/delta validation scores; unavailable minima and components are null.",
            "Weight-rule minima only rerank epochs within the target training trajectory; changing the training weight also changes gradients and cannot be reconstructed this way.",
            "Base histories share initial data controls; different training weights can change their trajectories. Later trajectories also depend on adaptively sampled feedback geometries.",
            _pso_seed_note(tsettings, rsettings),
        ],
        "source_sha256": source_hashes,
    }
    # Preserve the historical run5 report API while supporting later target runs.
    result[f"run{args.run}_selection"] = result["target_selection"]
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "selection_audit.json", result)
    write_csv(output / "checkpoints.csv", rows)
    write_csv(output / "changed_winners.csv", changed_metrics)
    write_csv(output / "weight_rule_minima.csv", weight_rows)
    write_json(output / "initial_sample_hashes.json", sample_hashes)
    print(json.dumps({key: result[key] for key in ("controls", "base_equivalence", "target_selection", "weighting_selection_summary")}, indent=2))


if __name__ == "__main__":
    main()
