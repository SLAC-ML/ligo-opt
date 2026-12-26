"""Read-only stencil labels for the independent Gaussian-process experiment.

The fixed initial cohort is reconstructed from the original run4 HDF5 sources
and reference split metadata, not from a previously prepared target archive.
The shared source verifier reads NN metadata but never loads trained weights.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
from pathlib import Path

import numpy as np

from archive.MLP.direct_cost.dataset import (
    CAVITY_LENGTH_M, PERTURBATION_FRACTION, file_sha256,
    prepare_data as _verified_run4_data,
)
from MLP.stencil.data import StencilDataset
from utils.cavity_stability import stable_stencil_mask


OUTPUT_NAMES = ("z0", "a_ITM", "b_ITM", "a_ETM", "b_ETM")
POWER_NAMES = ("nominal", "ITM_plus", "ITM_minus", "ETM_plus", "ETM_minus")


@dataclass(frozen=True)
class StencilData:
    """One row per nominal design; targets retain their physical units.

    ``targets`` are z0=log1p(P0), aI, bI, aE, bE. A false target mask means
    unavailable supervision, represented by NaN rather than a fabricated zero.
    Missing partner powers are NaN; saved failed powers may remain zero.
    ``steps`` contains positive ITM and ETM ROC perturbation magnitudes.
    """

    x: np.ndarray
    targets: np.ndarray
    mask: np.ndarray
    powers: np.ndarray
    steps: np.ndarray
    ids: tuple

    def __post_init__(self):
        for name in ("x", "targets", "powers", "steps"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=np.float64))
        mask = np.asarray(self.mask)
        if mask.dtype != np.bool_:
            raise ValueError("Stencil target mask must have boolean dtype.")
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "ids", tuple(str(value) for value in self.ids))
        count = len(self.x)
        for name, shape in (("x", (count, 2)), ("targets", (count, 5)),
                            ("mask", (count, 5)), ("powers", (count, 5)),
                            ("steps", (count, 2))):
            if getattr(self, name).shape != shape:
                raise ValueError(f"Stencil {name} must have shape {shape}.")
        if len(self.ids) != count or len(set(self.ids)) != count:
            raise ValueError("Stencil IDs must be unique and match the design count.")
        if not np.isfinite(self.x).all() or not np.isfinite(self.steps).all() or np.any(self.steps <= 0):
            raise ValueError("Stencil ROCs must be finite and steps positive/finite.")
        if not np.isfinite(self.targets[self.mask]).all():
            raise ValueError("Every observed GP target must be finite.")
        if np.any(np.isinf(self.powers)) or np.any(self.powers[np.isfinite(self.powers)] < 0):
            raise ValueError("Saved powers must be nonnegative; missing powers use NaN.")

    def __len__(self):
        return len(self.x)


def targets_from_powers(powers, *, nominal_valid=None, partner_valid=None):
    """Derive five targets without supervising missing/failed partners.

    Both signs of a mirror's response must be observed to identify its a,b
    pair. Valid zero partner powers are physical labels; caller-supplied trace
    validity distinguishes them from failed-solve placeholders.
    """
    powers = np.asarray(powers, dtype=np.float64)
    if powers.ndim != 2 or powers.shape[1] != 5:
        raise ValueError("Powers must have shape (N,5).")
    count = len(powers)
    nominal = np.isfinite(powers[:, 0]) & (powers[:, 0] > 0)
    partners = np.isfinite(powers[:, 1:]) & (powers[:, 1:] >= 0)
    if nominal_valid is not None:
        provided = np.asarray(nominal_valid, dtype=bool)
        if provided.shape != (count,):
            raise ValueError("Nominal validity must have shape (N,).")
        nominal &= provided
    if partner_valid is not None:
        provided = np.asarray(partner_valid, dtype=bool)
        if provided.shape != (count, 4):
            raise ValueError("Partner validity must have shape (N,4).")
        partners &= provided
    values = np.full((count, 5), np.nan, dtype=np.float64)
    mask = np.zeros((count, 5), dtype=bool)
    mask[:, 0] = nominal
    values[nominal, 0] = np.log1p(powers[nominal, 0])
    for partner_start, output_start in ((1, 1), (3, 3)):
        valid = nominal & partners[:, partner_start - 1:partner_start + 1].all(axis=1)
        positive = powers[valid, partner_start] - powers[valid, 0]
        negative = powers[valid, partner_start + 1] - powers[valid, 0]
        values[valid, output_start] = .5 * (positive - negative)
        values[valid, output_start + 1] = .5 * (positive + negative)
        mask[valid, output_start:output_start + 2] = True
    return values, mask


def decode_targets(targets):
    """Decode any array ending in five targets into five unclipped powers."""
    targets = np.asarray(targets, dtype=np.float64)
    if targets.ndim < 1 or targets.shape[-1] != 5:
        raise ValueError("Stencil outputs must end in five targets.")
    with np.errstate(over="ignore", invalid="ignore"):
        nominal = np.expm1(targets[..., 0])
        responses = np.stack((targets[..., 2] + targets[..., 1],
                              targets[..., 2] - targets[..., 1],
                              targets[..., 4] + targets[..., 3],
                              targets[..., 4] - targets[..., 3]), axis=-1)
        return np.concatenate((nominal[..., None], nominal[..., None] + responses), axis=-1)


def concatenate_data(parts):
    """Combine initial and feedback observations without changing masks."""
    parts = list(parts)
    if not parts:
        raise ValueError("At least one stencil dataset is required.")
    return StencilData(*(np.concatenate([getattr(part, name) for part in parts], axis=0)
                         for name in ("x", "targets", "mask", "powers", "steps")),
                       ids=tuple(value for part in parts for value in part.ids))


def prepare_initial_data(config=None, *, repo_root=None, output_dir=None):
    """Return (80-design train, 15-design validation, provenance manifest).

    Only original source HDF5 and its split/role references are opened. No
    validation design, reserved evaluation label, online row, or NN weight is
    added to training. Optional persistence writes exclusively new GP files.
    """
    config = {} if config is None else dict(config)
    source = _verified_run4_data(config, repo_root=repo_root)
    cohorts = []
    for role in ("train", "validation"):
        powers = source[f"{role}_powers"]
        values, mask = targets_from_powers(powers)
        actual_steps = source[f"{role}_steps"]
        intended_steps = np.abs(source[f"{role}_inputs"]) * PERTURBATION_FRACTION
        if not np.allclose(actual_steps, np.repeat(intended_steps, 2, axis=1), rtol=1e-11, atol=1e-10):
            raise ValueError("Saved ROC steps disagree with the fixed stencil fraction.")
        if not mask.all():
            raise ValueError("The fixed initial GP cohort must have all five valid targets.")
        cohorts.append(StencilData(source[f"{role}_inputs"], values, mask, powers,
                                   intended_steps,
                                   tuple(row["design_id"] for row in source[f"{role}_records"])))
    train, validation = cohorts
    reference = source["manifest"]
    manifest = {
        "schema_version": 1, "model_kind": "stencil_gp",
        "experiment": config.get("run_name", "stencil_gp_run1"),
        "sources": reference["sources"], "detector": reference["detector"],
        "split_seed": reference["split_seed"],
        "training_design_count": len(train), "validation_design_count": len(validation),
        "original_training_design_count": 63, "supplemental_training_design_count": 17,
        "source_power_label_count": int(train.powers.size + validation.powers.size),
        "training_design_ids": list(train.ids), "validation_design_ids": list(validation.ids),
        "training_records": source["train_records"],
        "validation_records": source["validation_records"],
        "output_names": list(OUTPUT_NAMES), "input_representation": "raw_nominal_rocs_m",
        "target_definition": "z0=log1p(P0); a_m=(dP_m+ - dP_m-)/2; b_m=(dP_m+ + dP_m-)/2",
        "target_units": ["log1p_W", "W", "W", "W", "W"],
        "target_standardization": "per_output_initial_training_only_owned_by_GP_model",
        "stability_policy": "all_five", "cavity_length_m": CAVITY_LENGTH_M,
        "perturbation_fraction": PERTURBATION_FRACTION,
        "excluded_original_training_design_count": 17,
        "excluded_original_validation_design_count": 5,
        "reserved_evaluation_design_ids": reference["reserved_evaluation_design_ids"],
        "original_training_group_indices": reference["original_training_group_indices"],
        "original_validation_group_indices": reference["original_validation_group_indices"],
        "eligible_original_training_group_indices": reference["eligible_original_training_group_indices"],
        "eligible_original_validation_group_indices": reference["eligible_original_validation_group_indices"],
        "trained_weights_reused": False, "evaluation_labels_opened_during_preparation": False,
        "power_simulations_performed_during_preparation": 0,
        "beam_traces_performed_during_preparation": 0,
        "source_reference_cost_max_absolute_difference": reference["reference_cost_max_absolute_difference"],
    }
    if output_dir is not None:
        save_prepared_data(output_dir, train, validation, manifest)
    return train, validation, manifest


# A concise alias for callers familiar with the direct-cost preparation API.
prepare_data = prepare_initial_data


def save_prepared_data(output_dir, train, validation, manifest):
    """Persist a new archive/manifest; never overwrite an existing experiment."""
    directory = Path(output_dir)
    archive_path, manifest_path = directory / "initial_data.npz", directory / "manifest.json"
    if archive_path.exists() or manifest_path.exists():
        raise FileExistsError(f"Prepared GP data already exist in {directory}")
    arrays = {}
    for role, data in (("train", train), ("validation", validation)):
        for name in ("x", "targets", "mask", "powers", "steps"):
            arrays[f"{role}_{name}"] = getattr(data, name)
        arrays[f"{role}_ids"] = np.asarray(data.ids, dtype=str)
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    text = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    directory.mkdir(parents=True, exist_ok=True)
    with archive_path.open("xb") as handle:
        handle.write(stream.getvalue())
    with manifest_path.open("x") as handle:
        handle.write(text)
    return {"data": archive_path, "manifest": manifest_path}


def load_feedback(path, *, detector="p_ITM_p2_i", perturbation_fraction=PERTURBATION_FRACTION,
                  cavity_length_m=CAVITY_LENGTH_M):
    """Read feedback without turning absent or failed powers into responses.

    All-five geometric stability is applied even to nominal-only observations.
    A complete stencil is retained only when its nominal and all four partner
    solves have valid q, positive nominal and nonnegative partner powers. Failed complete groups are wholly
    excluded; a successful singleton supplies its nominal target alone.
    """
    path = Path(path).resolve()
    before = file_sha256(path)
    source = StencilDataset(path, detector=detector, perturbation_fraction=perturbation_fraction)
    eligible = stable_stencil_mask(source.x.numpy(), perturbation_fraction, cavity_length_m)
    powers = np.full((len(source), 5), np.nan, dtype=np.float64)
    for index, row in enumerate(source.row_powers):
        powers[index, :len(row)] = row.numpy()
    targets, mask = targets_from_powers(powers, nominal_valid=source.nominal_q_valid.numpy(),
                                       partner_valid=source.fixed_q_valid.numpy())
    complete = source.group_sizes.numpy() == 5
    native_valid = (source.nominal_q_valid.numpy()
                    & (~complete | source.fixed_q_valid.numpy().all(axis=1)))
    power_valid = (np.isfinite(powers[:, 0]) & (powers[:, 0] > 0)
                   & (~complete | (np.isfinite(powers).all(axis=1) & (powers >= 0).all(axis=1))))
    retained = eligible & native_valid & power_valid & mask.any(axis=1)
    indices = np.flatnonzero(retained)
    data = StencilData(source.x.numpy()[indices], targets[indices], mask[indices], powers[indices],
                       source.step_sizes.numpy()[indices],
                       tuple(source.group_ids[index] for index in indices))
    if file_sha256(path) != before:
        raise ValueError("Feedback source changed during read-only loading.")
    excluded = []
    for index in np.flatnonzero(~retained):
        reasons = []
        if not eligible[index]:
            reasons.append("unstable_geometry")
        if not native_valid[index]:
            reasons.append("failed_nominal_or_fixed_q_partner")
        if not power_valid[index]:
            reasons.append("invalid_or_nonpositive_nominal_power")
        if not mask[index].any():
            reasons.append("no_valid_target")
        excluded.append({"design_id": source.group_ids[index], "reasons": reasons})
    manifest = {
        "source": {"path": str(path), "sha256": before},
        "requested_design_count": len(source), "retained_design_count": len(data),
        "unstable_geometry_design_count": int((~eligible).sum()),
        "stable_without_valid_target_count": int((eligible & ~mask.any(axis=1)).sum()),
        "failed_native_design_count": int((~native_valid).sum()),
        "stable_failed_design_count": int((eligible & (~native_valid | ~power_valid)).sum()),
        "excluded_designs": excluded,
        "target_observation_counts": dict(zip(OUTPUT_NAMES, map(int, data.mask.sum(axis=0)))),
        "nominal_only_design_count": int(((source.group_sizes.numpy() == 1) & retained).sum()),
        "response_policy": "reject_whole_failed_complete_stencil; successful_singletons_nominal_only",
        "stability_policy": "all_five", "cavity_length_m": float(cavity_length_m),
        "perturbation_fraction": float(perturbation_fraction),
    }
    return data, manifest
