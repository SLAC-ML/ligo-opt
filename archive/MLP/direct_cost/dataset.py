"""Read the fixed stencil-run4 initial data as one full-cost label per design.

Preparation never simulates, traces a beam, writes source files, or constructs a
trained network.  Only the original checkpoint's split and normalization buffers
are used; all fitted direct-cost weights are initialized elsewhere.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch

from MLP.stencil.data import DIRECTION_NAMES, StencilDataset
from utils.cavity_stability import cavity_g, stable_stencil_mask
from utils.training_groups import split_design_indices


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCES = {
    "base_data": "MLP/stencil/data/run4/base_500.h5",
    "supplemental_training_data": "MLP/stencil/data/run4/initial_extra_train_85.h5",
    "role_manifest": "MLP/stencil/experiments/run4/manifest.json",
    "reference_checkpoint": "MLP/stencil/models/run4/base_500_stencil.pt",
    "initial_samples": "MLP/stencil/data/run4/initial_samples.csv",
}
EXPECTED_SHA256 = {
    "base_data": "66af0fc0f0122d9119e69436ab6f732308eb45ea530150564eae603758dd721d",
    "supplemental_training_data": "8e661bdf5f6bfa6abc3f855e07ca45abcd95b25833a14393db867ad0cfd41b18",
    "role_manifest": "9389014af5a3d0b008bac9f2f9362c93ede0ff5521ea41a4165a52bb45fa45b4",
    "initial_samples": "675972b6b00ecbc2a8e6b9aa27e72cc9ff5a2467465a76b6e8f4f29515e63a8f",
}
PERTURBATION_FRACTION = 0.0033
CAVITY_LENGTH_M = 3994.47
SPLIT_SEED = 9302


def file_sha256(path):
    """Hash a source without changing it."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def costs_from_powers(powers, roc_steps_m):
    """Full costs for nominal,I+,I-,E+,E- powers and four actual step sizes.

    Zero partner powers match ``utils.calc`` semantics.  The fixed preparation
    separately rejects them, because this run must contain no failed labels.
    """
    powers = np.asarray(powers, dtype=np.float64)
    steps = np.asarray(roc_steps_m, dtype=np.float64)
    if powers.ndim != 2 or powers.shape[1] != 5:
        raise ValueError("Powers must have shape (n_designs, 5).")
    if steps.shape != (len(powers), 4):
        raise ValueError("ROC steps must have shape (n_designs, 4).")
    if (not np.isfinite(powers).all() or np.any(powers < 0)
            or np.any(powers[:, 0] <= 0)):
        raise ValueError("Powers must be finite/nonnegative and nominal powers positive.")
    if not np.isfinite(steps).all() or np.any(steps <= 0):
        raise ValueError("ROC step magnitudes must be positive and finite.")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        result = 0.5 / powers[:, 0] + 0.5 * np.sum(
            np.abs(powers[:, 1:] - powers[:, :1]) / steps, axis=1,
        )
    if not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError("Every full-cost label must be positive and finite.")
    return result


def standardize_log_cost(train_cost, validation_cost):
    """Fit log-target mean/population scale using training costs exclusively."""
    training = np.asarray(train_cost, dtype=np.float64)
    validation = np.asarray(validation_cost, dtype=np.float64)
    if training.ndim != 1 or validation.ndim != 1 or not len(training):
        raise ValueError("Cost arrays must be one-dimensional, with nonempty training data.")
    if (not np.isfinite(training).all() or not np.isfinite(validation).all()
            or np.any(training <= 0) or np.any(validation <= 0)):
        raise ValueError("Log targets require positive finite costs.")
    train_log, validation_log = np.log(training), np.log(validation)
    mean, scale = float(train_log.mean()), float(train_log.std(ddof=0))
    if scale == 0:
        scale = 1.0
    return (train_log - mean) / scale, (validation_log - mean) / scale, mean, scale


def _paths_and_hashes(config, repo_root):
    sources = {**DEFAULT_SOURCES, **config.get("sources", {})}
    unknown = set(sources) - set(DEFAULT_SOURCES)
    if unknown:
        raise ValueError(f"Unknown direct-cost source keys: {sorted(unknown)}")
    paths = {}
    for name, value in sources.items():
        path = Path(value).expanduser()
        paths[name] = (path if path.is_absolute() else repo_root / path).resolve()
        if not paths[name].is_file():
            raise FileNotFoundError(f"Missing direct-cost source {name}: {paths[name]}")
    hashes = {name: file_sha256(path) for name, path in paths.items()}
    expected = dict(EXPECTED_SHA256)
    # Additional expectations may pin the source checkpoint; frozen data hashes
    # cannot be overridden to silently turn this into a different experiment.
    for name, value in config.get("expected_sha256", {}).items():
        if name not in paths:
            raise ValueError(f"Unknown expected source hash: {name}")
        if name in expected and value != expected[name]:
            raise ValueError(f"The fixed run4 source expectation cannot change: {name}")
        expected[name] = value
    for name, value in expected.items():
        if hashes[name] != value:
            raise ValueError(f"Source integrity check failed for {name}: {paths[name]}")
    return paths, hashes


def _source_records(dataset, indices, role, source_kind, sample_ids):
    records, inputs, powers_all, steps_all = [], [], [], []
    for index in indices:
        features = dataset.row_features[index].numpy()
        powers = dataset.row_powers[index].numpy()
        if (features.shape != (5, 4) or powers.shape != (5,)
                or not np.isfinite(features).all() or not np.isfinite(powers).all()
                or np.any(powers <= 0) or not bool(dataset.nominal_q_valid[index])
                or not bool(dataset.fixed_q_valid[index].all())):
            raise ValueError(f"Eligible initial design contains a failed/invalid label: {dataset.group_ids[index]}")
        rocs = features[:, :2]
        steps = np.abs(np.asarray([
            rocs[1, 0] - rocs[0, 0], rocs[2, 0] - rocs[0, 0],
            rocs[3, 1] - rocs[0, 1], rocs[4, 1] - rocs[0, 1],
        ]))
        g = cavity_g(rocs[:, 0], rocs[:, 1], CAVITY_LENGTH_M)
        if not np.all(np.isfinite(g) & (g > 0) & (g < 1)):
            raise ValueError(f"Eligible saved stencil contains an unstable geometry: {dataset.group_ids[index]}")
        records.append({
            "design_id": dataset.group_ids[index],
            "source_path": dataset.provenance[index]["file"],
            "source_design_index": int(index),
            "source_kind": source_kind,
            "original_sample_id": sample_ids[index],
            "split_role": role,
            "input_rocs_m": rocs[0].tolist(),
            "row_keys": dataset.provenance[index]["row_keys"],
            "powers_w": powers.tolist(),
            "roc_steps_m": steps.tolist(),
            "g_values": np.asarray(g).tolist(),
        })
        inputs.append(rocs[0])
        powers_all.append(powers)
        steps_all.append(steps)
    inputs, powers_all, steps_all = map(np.asarray, (inputs, powers_all, steps_all))
    return records, inputs, powers_all, steps_all


def _verify_reference_cost(powers, steps, inputs, costs, detector):
    """Check the target against calc_cost with all CSV recording disabled."""
    from utils import calc

    names = [[detector]] * 3
    reference = []
    with patch.multiple(calc, COST_MODE="full", RECORD_FULL_COST=False,
                        FULL_POWER_WEIGHT=0.5, FULL_PERTURBATION_WEIGHT=0.5):
        for row, roc, target in zip(powers, inputs, costs):
            # calc_cost uses one intended magnitude per mirror; saved float64
            # subtraction may differ at rounding precision between +/- rows.
            delta = np.abs(roc) * PERTURBATION_FRACTION
            itm = [[row[1]], [row[0]], [row[2]]]
            etm = [[row[3]], [row[0]], [row[4]]]
            value = calc.calc_cost(None, itm, etm, names, names, delta, detector,
                                   stability_policy="all_five", nominal_rocs=roc,
                                   cavity_length_m=CAVITY_LENGTH_M,
                                   perturbation_fraction=PERTURBATION_FRACTION)
            if not np.isclose(value, target, rtol=1e-11, atol=1e-14):
                raise ValueError("Saved-label full cost disagrees with utils.calc.calc_cost.")
            reference.append(value)
    return float(np.max(np.abs(np.asarray(reference) - costs)))


def prepare_data(config=None, *, repo_root=None):
    """Return fixed NumPy arrays and JSON-safe provenance, with no output writes.

    ``config`` is the complete run JSON. Optional ``sources`` maps the names in
    DEFAULT_SOURCES to paths; optional ``expected_sha256`` adds source pins.
    ``run_name`` and ``training.updates_per_epoch`` label the new fit's
    provenance without changing any source split, label, or normalization.
    Arrays ``train_inputs/validation_inputs`` are raw nominal ROCs. ``*_y`` are
    one-dimensional standardized log-cost targets.  Models own normalization.
    """
    config = {} if config is None else config
    run_name = config.get("run_name", "direct_cost_run1")
    updates_per_epoch = config.get("training", {}).get("updates_per_epoch", 13)
    if not isinstance(run_name, str) or not run_name:
        raise ValueError("Direct-cost run_name must be a nonempty string.")
    if (isinstance(updates_per_epoch, bool) or not isinstance(updates_per_epoch, int)
            or updates_per_epoch < 1):
        raise ValueError("Optimizer updates per epoch must be a positive integer.")
    repo_root = REPO_ROOT if repo_root is None else Path(repo_root).resolve()
    paths, hashes = _paths_and_hashes(config, repo_root)
    role_manifest = json.loads(paths["role_manifest"].read_text())
    payload = torch.load(paths["reference_checkpoint"], map_location="cpu", weights_only=True)
    metadata = payload["training_metadata"]
    required_metadata = {
        "base_data_sha256": hashes["base_data"],
        "supplemental_training_sha256": hashes["supplemental_training_data"],
        "supplemental_manifest_sha256": hashes["role_manifest"],
        "split_seed": SPLIT_SEED, "current_round": 0,
        "base_data_count": 500, "base_group_size": 5,
        "training_group_count": 80, "validation_group_count": 15,
        "stability_policy": "all_five", "cavity_length_m": CAVITY_LENGTH_M,
        "perturbation_fraction": PERTURBATION_FRACTION,
        "reference_training_row_count": 400,
    }
    for name, expected in required_metadata.items():
        if metadata.get(name) != expected:
            raise ValueError(f"Run4 source checkpoint metadata mismatch: {name}")
    if payload["model_config"] != {
        "input_size": 2, "hidden_sizes": [64, 64], "output_size": 5,
        "perturbation_fraction": PERTURBATION_FRACTION, "dtype": "float64",
    }:
        raise ValueError("Preprocessing source must be the two-ROC run4 base model.")
    detector = payload["detector"]
    if detector != "p_ITM_p2_i":
        raise ValueError("Run4 source detector changed.")
    base = StencilDataset(paths["base_data"], detector=detector,
                          perturbation_fraction=PERTURBATION_FRACTION)
    supplement = StencilDataset(paths["supplemental_training_data"], detector=detector,
                                perturbation_fraction=PERTURBATION_FRACTION)
    if (len(base) != 100 or len(supplement) != 17
            or not bool((base.group_sizes == 5).all())
            or not bool((supplement.group_sizes == 5).all())):
        raise ValueError("Run4 requires exactly 100 original and 17 supplemental five-row designs.")
    train_rows, val_rows = split_design_indices(500, seed=SPLIT_SEED, group_size=5)
    original_train = [int(row // 5) for row in train_rows[::5]]
    original_val = [int(row // 5) for row in val_rows[::5]]
    mask = stable_stencil_mask(base.x.numpy(), PERTURBATION_FRACTION, CAVITY_LENGTH_M)
    train_indices = [index for index in original_train if mask[index]]
    val_indices = [index for index in original_val if mask[index]]
    for name, value in (("train_indices", train_rows), ("validation_indices", val_rows),
                        ("train_group_indices", original_train),
                        ("validation_group_indices", original_val),
                        ("eligible_train_group_indices", train_indices),
                        ("eligible_validation_group_indices", val_indices)):
        if metadata.get(name) != value:
            raise ValueError(f"Saved run4 split/order disagrees with reconstructed original split: {name}")
    for name, value in (("original_training_group_indices", original_train),
                        ("original_validation_group_indices", original_val),
                        ("eligible_training_group_indices", train_indices),
                        ("eligible_validation_group_indices", val_indices)):
        if role_manifest.get(name) != value:
            raise ValueError(f"Preassigned role manifest disagrees with original split: {name}")
    if len(train_indices) != 63 or len(val_indices) != 15:
        raise ValueError("The original all-five-stable split must retain 63 training and 15 validation designs.")
    original_train_inputs = base.x[original_train]
    expected_mean = original_train_inputs.mean(0)
    expected_scale = original_train_inputs.std(0, unbiased=False)
    input_mean = payload["state_dict"]["input_mean"]
    input_scale = payload["state_dict"]["input_scale"]
    if (input_mean.dtype != torch.float64 or input_scale.dtype != torch.float64
            or not torch.equal(input_mean, expected_mean)
            or not torch.equal(input_scale, expected_scale)
            or not bool(torch.isfinite(input_scale).all())
            or not bool((input_scale > 0).all())):
        raise ValueError("Frozen run4 input normalization disagrees with the original unfiltered 80-design split.")

    planned_train = [row for row in role_manifest["designs"] if row["role"] == "training"]
    planned_evaluation = [row for row in role_manifest["designs"] if row["role"] == "evaluation"]
    planned_rocs = np.asarray([[row["itm_roc_m"], row["etm_roc_m"]] for row in planned_train])
    if len(planned_train) != 17 or len(planned_evaluation) != 5:
        raise ValueError("Preassigned roles must contain 17 training and five reserved evaluation designs.")
    if not np.allclose(supplement.x.numpy(), planned_rocs, rtol=0, atol=1e-9):
        raise ValueError("Supplemental initial geometries disagree with their preassigned training roles/order.")
    with h5py.File(paths["supplemental_training_data"], "r") as handle:
        if (handle.attrs.get("supplementation_role") != "training"
                or handle.attrs.get("replenishment_manifest_sha256") != hashes["role_manifest"]
                or handle.attrs.get("original_base_data_sha256") != hashes["base_data"]):
            raise ValueError("Supplemental source attributes disagree with the frozen training-role manifest.")
    protected = np.vstack([base.x.numpy(), np.asarray([
        [row["itm_roc_m"], row["etm_roc_m"]] for row in planned_evaluation
    ])])
    sx = supplement.x.numpy()
    if np.isclose(sx[:, None], protected[None], rtol=0, atol=1e-9).all(2).any():
        raise ValueError("Supplemental training overlaps an original or reserved evaluation design.")
    duplicates = np.isclose(sx[:, None], sx[None], rtol=0, atol=1e-9).all(2)
    np.fill_diagonal(duplicates, False)
    if duplicates.any():
        raise ValueError("Supplemental training contains duplicate designs.")

    with paths["initial_samples"].open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    if len(csv_rows) != 500:
        raise ValueError("Original sample manifest must describe all 500 saved rows.")
    for index, row in enumerate(csv_rows):
        actual = base.row_features[index // 5][index % 5, :2].numpy()
        if (row["h5_key"] != f"sim_{index}"
                or row["sample_type"] != ("design", *DIRECTION_NAMES)[index % 5]
                or not np.allclose(actual, [float(row["itm_roc_m"]), float(row["etm_roc_m"])],
                                   rtol=0, atol=1e-9)):
            raise ValueError("Original sample IDs/geometries disagree with saved initial data.")
    original_ids = [csv_rows[index * 5]["design_id"] for index in range(100)]
    tr = _source_records(base, train_indices, "training", "original_initial", original_ids)
    extra = _source_records(supplement, list(range(17)), "training", "supplemental_initial",
                            [row["design_id"] for row in planned_train])
    va = _source_records(base, val_indices, "validation", "original_initial", original_ids)
    train_records = tr[0] + extra[0]
    train_inputs, train_powers, train_steps = [np.concatenate([tr[i], extra[i]]) for i in range(1, 4)]
    validation_records, validation_inputs, validation_powers, validation_steps = va
    train_cost = costs_from_powers(train_powers, train_steps)
    validation_cost = costs_from_powers(validation_powers, validation_steps)
    train_y, validation_y, target_mean, target_scale = standardize_log_cost(train_cost, validation_cost)
    reference_error = _verify_reference_cost(
        np.concatenate([train_powers, validation_powers]),
        np.concatenate([train_steps, validation_steps]),
        np.concatenate([train_inputs, validation_inputs]),
        np.concatenate([train_cost, validation_cost]), detector,
    )
    for records, costs, standardized in ((train_records, train_cost, train_y),
                                          (validation_records, validation_cost, validation_y)):
        for record, cost, y in zip(records, costs, standardized):
            record.update(cost=float(cost), log_cost=float(np.log(cost)), standardized_log_cost=float(y))
    for name, path in paths.items():
        if file_sha256(path) != hashes[name]:
            raise ValueError(f"Source changed during read-only preparation: {name}")
    manifest = {
        "schema_version": 1,
        "experiment": f"{run_name}_from_stencil_run4_initial",
        "sources": {name: {"path": str(path), "sha256": hashes[name]} for name, path in paths.items()},
        "detector": detector, "split_seed": SPLIT_SEED,
        "stability_policy": "all_five", "cavity_length_m": CAVITY_LENGTH_M,
        "perturbation_fraction": PERTURBATION_FRACTION,
        "training_design_count": 80, "validation_design_count": 15,
        "original_training_design_count": 63, "supplemental_training_design_count": 17,
        "source_power_label_count": 475,
        "excluded_original_training_design_count": 17,
        "excluded_original_validation_design_count": 5,
        "original_training_group_indices": original_train,
        "original_validation_group_indices": original_val,
        "eligible_original_training_group_indices": train_indices,
        "eligible_original_validation_group_indices": val_indices,
        "training_design_ids": [row["design_id"] for row in train_records],
        "validation_design_ids": [row["design_id"] for row in validation_records],
        "reserved_evaluation_design_ids": [row["design_id"] for row in planned_evaluation],
        "input_normalization_policy": "frozen_run4_original_unfiltered_training_split",
        "input_mean": input_mean.tolist(), "input_scale": input_scale.tolist(),
        "target_transform": "(log(cost)-training_log_mean)/training_log_population_std",
        "target_mean": target_mean, "target_scale": target_scale,
        "cost_definition": "0.5/P0 + 0.5*sum(abs(P_partner-P0)/actual_saved_ROC_step)",
        "cost_weights": {"inverse_nominal_power": 0.5, "perturbation_sensitivity": 0.5},
        "reference_cost_max_absolute_difference": reference_error,
        "reference_training_row_count": 400,
        "optimizer_updates_per_epoch": updates_per_epoch,
        "train_cost_range": [float(train_cost.min()), float(train_cost.max())],
        "validation_cost_range": [float(validation_cost.min()), float(validation_cost.max())],
        "power_simulations_performed_during_preparation": 0,
        "beam_traces_performed_during_preparation": 0,
        "evaluation_labels_opened_during_preparation": False,
        "trained_weights_reused": False,
    }
    return {
        "train_inputs": train_inputs, "validation_inputs": validation_inputs,
        "train_x": train_inputs, "validation_x": validation_inputs,
        "train_cost": train_cost, "validation_cost": validation_cost,
        "train_y": train_y, "validation_y": validation_y,
        "train_powers": train_powers, "validation_powers": validation_powers,
        "train_steps": train_steps, "validation_steps": validation_steps,
        "input_mean": input_mean.numpy().copy(), "input_scale": input_scale.numpy().copy(),
        "target_mean": target_mean, "target_scale": target_scale,
        "train_records": train_records, "validation_records": validation_records,
        "manifest": manifest,
    }
