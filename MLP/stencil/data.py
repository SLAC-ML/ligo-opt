"""Assemble one complete nominal/perturbation neighborhood per design.

The existing HDF5 graphs are trusted local simulation outputs. Unlike the
scalar dataset, this loader reads geometry in float64 before grouping it, so
small saved ROC differences are not lost through an intermediate float32 cast.
"""

import math
from numbers import Integral
from pathlib import Path
import pickle
import re

import h5py
import torch
from torch.utils.data import Dataset

from MLP.data import DEFAULT_DETECTOR, _node_attribute
from .model import FEATURE_NAMES, DEFAULT_PERTURBATION_FRACTION


DIRECTION_NAMES = ("ITM_plus", "ITM_minus", "ETM_plus", "ETM_minus")


def initial_delta_scale(deltas, delta_mask, floor_w=1.0):
    """Fit one RMS response scale from original training designs only."""
    if (isinstance(floor_w, bool) or not isinstance(floor_w, (int, float))
            or not math.isfinite(floor_w) or floor_w <= 0):
        raise ValueError("The delta scale floor must be finite and positive.")
    differences = torch.as_tensor(deltas, dtype=torch.float64)
    mask = torch.as_tensor(delta_mask)
    if (differences.ndim != 2 or differences.shape[1] != 4 or mask.shape != differences.shape
            or mask.dtype != torch.bool):
        raise ValueError("Delta scale requires [N, 4] differences and a boolean mask.")
    if not mask.any():
        raise ValueError("Delta supervision requires initial training perturbations.")
    selected = differences[mask]
    if not torch.isfinite(selected).all():
        raise ValueError("Delta scale requires finite training differences.")
    rms = selected.square().mean().sqrt().item()
    if not math.isfinite(rms):
        raise FloatingPointError("Initial stencil delta scale became non-finite.")
    return max(float(floor_w), rms)


def _read_graph(handle, key, path, detector):
    try:
        entry = handle[key]
        if not isinstance(entry, h5py.Dataset) or entry.shape != ():
            raise ValueError("Expected a scalar serialized simulation graph.")
        graph = pickle.loads(bytes(entry[()]))
        features = torch.tensor([
            _node_attribute(graph, "ITM.p1.i", "Rc"),
            _node_attribute(graph, "ETM.p1.i", "Rc"),
            _node_attribute(graph, "ITM.p1.i", "q_re"),
            _node_attribute(graph, "ITM.p1.i", "q_im"),
        ], dtype=torch.float64)
        nodes = [node for node in graph.nodes if f"p_{node.replace('.', '_')}" == detector]
        if len(nodes) != 1:
            raise ValueError(f"Graph does not have a unique detector {detector!r}.")
        power = _node_attribute(graph, nodes[0], "pd")
        if power < 0:
            raise ValueError("Stencil detector powers must be nonnegative.")
        return features, power
    except (ValueError, TypeError, KeyError, pickle.UnpicklingError) as exc:
        raise ValueError(f"Invalid stencil sample {path}:{key}: {exc}") from exc


def _validate_group(features, powers, fraction, description):
    """Check order, signed step magnitudes, and the fixed nominal beam policy."""
    nominal = features[0]
    steps = nominal[:2].abs() * fraction
    if (steps <= 0).any():
        raise ValueError(f"{description}: nominal ROCs must be nonzero.")
    nominal_q_valid = bool(nominal[2:].abs().sum() > 0)
    if ((features[:, 2:].abs().sum(dim=1) == 0) & (powers != 0)).any():
        raise ValueError(f"{description}: a zero-q simulation must have zero power.")
    if len(features) == 1:
        return steps, nominal_q_valid, torch.zeros(4, dtype=torch.bool)
    expected = nominal[:2].expand(5, 2).clone()
    expected[1, 0] += steps[0]
    expected[2, 0] -= steps[0]
    expected[3, 1] += steps[1]
    expected[4, 1] -= steps[1]
    if not torch.allclose(features[:, :2], expected, rtol=1e-10, atol=1e-8):
        raise ValueError(
            f"{description}: expected nominal, ITM+, ITM-, ETM+, ETM- at "
            f"the fixed ROC perturbation fraction {fraction}."
        )
    partner_q_valid = features[1:, 2:].abs().sum(dim=1) > 0
    fixed_q_valid = partner_q_valid & nominal_q_valid
    if nominal_q_valid and partner_q_valid.any():
        expected_q = nominal[2:].expand(int(partner_q_valid.sum()), 2)
        if not torch.allclose(features[1:, 2:][partner_q_valid], expected_q,
                              rtol=1e-10, atol=1e-8):
            raise ValueError(f"{description}: nonzero partner q must equal the nominal q.")
    # A failed trace saves q=0 and power=0. Never silently accept an apparently
    # usable optical response with a missing beam parameter.
    return steps, nominal_q_valid, fixed_q_valid


class StencilDataset(Dataset):
    """Read five-row groups, or nominal-only feedback, without splitting designs.

    ``y``/``nominal_targets`` are [N,1] log1p powers. ``deltas`` are [N,4]
    signed watt differences. A singleton has a zero response mask. Complete
    five-row groups retain all original response labels, including failed
    traces, matching the scalar nominal/delta experiment's training data.

    Initial groups with q0=0 use the simulator's independent-beam fallback for
    partners. They remain in training for comparability; ``nominal_q_valid``
    and ``fixed_q_valid`` expose this distinction for diagnostics. Inference
    rejects an invalid nominal cavity before evaluating the network.
    """

    def __init__(self, data_files, detector=DEFAULT_DETECTOR,
                 perturbation_fraction=DEFAULT_PERTURBATION_FRACTION):
        if isinstance(data_files, (str, Path)):
            data_files = [data_files]
        self.data_files = [Path(path) for path in data_files]
        if not self.data_files:
            raise ValueError("At least one stencil data file is required.")
        if len({path.resolve() for path in self.data_files}) != len(self.data_files):
            raise ValueError("Stencil data files must be unique.")
        if not isinstance(detector, str) or not detector.startswith("p_"):
            raise ValueError("detector must be a per-node power detector name.")
        if (isinstance(perturbation_fraction, bool)
                or not isinstance(perturbation_fraction, (float, int))
                or not math.isfinite(perturbation_fraction)
                or not 0 < perturbation_fraction < 1):
            raise ValueError("perturbation_fraction must be finite and between zero and one.")
        self.detector = detector
        self.perturbation_fraction = float(perturbation_fraction)
        self.provenance, self.group_ids, self.row_indices = [], [], []
        self.row_features, self.row_powers = [], []
        self.source_group_sizes = {}
        inputs, targets, powers0, differences, masks = [], [], [], [], []
        steps_all, sizes, nominal_valid, fixed_valid = [], [], [], []
        self.raw_row_count = 0
        for path in self.data_files:
            with h5py.File(path, "r") as handle:
                keys = list(handle.keys())
                if (not keys or any(re.fullmatch(r"sim_\d+", key) is None for key in keys)):
                    raise ValueError(f"{path}: expected nonempty sim_<number> graph entries.")
                keys.sort(key=lambda key: int(key.removeprefix("sim_")))
                if keys != [f"sim_{index}" for index in range(len(keys))]:
                    raise ValueError(f"{path}: simulation row indices must be consecutive from zero.")
                declared_size = handle.attrs.get("design_group_size", 1 if len(keys) == 1 else 5)
                if (not isinstance(declared_size, Integral) or declared_size not in (1, 5)
                        or isinstance(declared_size, bool)):
                    raise ValueError(f"{path}: stencil data require group size 5 or nominal-only size 1.")
                group_size = int(declared_size)
                if len(keys) % group_size:
                    raise ValueError(f"{path}: incomplete stencil design group.")
                declared_fraction = handle.attrs.get("roc_perturbation_fraction", self.perturbation_fraction)
                if not math.isclose(float(declared_fraction), self.perturbation_fraction,
                                    rel_tol=1e-12, abs_tol=0):
                    raise ValueError(f"{path}: perturbation fraction disagrees with the model contract.")
                self.source_group_sizes[str(path)] = group_size
                for start in range(0, len(keys), group_size):
                    group_keys = keys[start:start + group_size]
                    rows = [_read_graph(handle, key, path, detector) for key in group_keys]
                    features = torch.stack([row[0] for row in rows])
                    powers = torch.tensor([row[1] for row in rows], dtype=torch.float64)
                    description = f"{path}:design_{start // group_size}"
                    steps, q_valid, partner_fixed = _validate_group(
                        features, powers, self.perturbation_fraction, description,
                    )
                    inputs.append(features[0, :2])
                    targets.append([math.log1p(powers[0].item())])
                    powers0.append(powers[:1])
                    differences.append(powers[1:] - powers[0] if group_size == 5
                                       else torch.zeros(4, dtype=torch.float64))
                    masks.append(torch.full((4,), group_size == 5, dtype=torch.bool))
                    steps_all.append(steps)
                    sizes.append(group_size)
                    nominal_valid.append(q_valid)
                    fixed_valid.append(partner_fixed)
                    row_ids = tuple(range(self.raw_row_count + start,
                                          self.raw_row_count + start + group_size))
                    self.row_indices.append(row_ids)
                    self.group_ids.append(description)
                    self.provenance.append({
                        "file": str(path), "design_index": start // group_size,
                        "row_keys": list(group_keys), "row_indices": list(row_ids),
                        "nominal_q_valid": q_valid,
                        "q_policy": "fixed_nominal" if q_valid else "failed_nominal_fallback",
                    })
                    self.row_features.append(features)
                    self.row_powers.append(powers)
                self.raw_row_count += len(keys)
        self.x = torch.stack(inputs)
        self.y = torch.tensor(targets, dtype=torch.float64)
        self.nominal_targets = self.y
        self.nominal_power = torch.stack(powers0)
        self.deltas = torch.stack(differences)
        self.delta_mask = torch.stack(masks)
        self.step_sizes = torch.stack(steps_all)
        self.group_sizes = torch.tensor(sizes, dtype=torch.long)
        self.nominal_q_valid = torch.tensor(nominal_valid, dtype=torch.bool)
        self.fixed_q_valid = torch.stack(fixed_valid)

    def __len__(self):
        return len(self.x)

    def network_inputs(self, indices=None, *, feature_mode='rocs_v1', feature_config=None):
        """Selected NN features; ``x`` remains the original two-ROC geometry."""
        from .features import build_feature_batch
        indices = list(range(len(self))) if indices is None else list(indices)
        batch = build_feature_batch(self.x[indices].numpy(), feature_mode=feature_mode,
                                    feature_config=feature_config)
        if not batch.valid.all():
            raise ValueError(f'Required selected features are unavailable: {batch.diagnostics}')
        return torch.tensor(batch.inputs, dtype=torch.float64)

    def __getitem__(self, index):
        return (self.x[index], self.y[index], self.deltas[index],
                self.delta_mask[index], self.step_sizes[index])
