"""Fixed dropout draws and their continuous beam-cost minima."""

from copy import deepcopy
import hashlib

import numpy as np
import torch
from torch import nn

from algorithm import SteppablePSO
from utils.beam_cost import beam_width_cost
from utils.cavity_stability import cavity_g
from .model import BEAM_RADII_OUTPUT_MODE, StencilMLP


PSO_SETTINGS = {"pop": 20, "w": 0.9, "c1": 2.0, "c2": 0.4}


class BeamDropoutBank:
    """One trained model snapshot with one fixed mask per layer and draw."""

    def __init__(self, model, *, n_samples=64, seed):
        if not isinstance(model, StencilMLP) or model.output_mode != BEAM_RADII_OUTPUT_MODE:
            raise ValueError("Beam dropout requires a StencilMLP with the beam_radii output mode.")
        if model.dropout_p <= 0:
            raise ValueError("Beam dropout requires a checkpoint trained with positive dropout.")
        if any(value.dtype != torch.float64 for value in model.state_dict().values()):
            raise ValueError("Beam dropout requires float64 weights and normalization.")
        if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 2:
            raise ValueError("n_samples must be an integer of at least 2.")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
            raise ValueError("Dropout seed must be an integer in [0, 2**63).")

        self.n_samples = n_samples
        self.seed = seed
        self.dropout_p = model.dropout_p
        self._model = deepcopy(model)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        keep_probability = 1.0 - self.dropout_p
        masks = tuple(
            (torch.rand((n_samples, width), dtype=torch.float64, generator=generator)
             >= self.dropout_p).to(dtype=torch.float64) / keep_probability
            for width in model.config["hidden_sizes"]
        )
        digest = hashlib.sha256()
        for mask in masks:
            digest.update(mask.numpy().astype("<f8", copy=False).tobytes(order="C"))
        self.mask_sha256 = digest.hexdigest()
        self._masks = tuple(mask.to(device=model.input_mean.device) for mask in masks)

    @property
    def masks(self):
        """Return independent CPU copies of the inverted-dropout masks."""
        return tuple(mask.cpu().clone() for mask in self._masks)

    @torch.inference_mode()
    def _predict(self, rocs, *, draw=None):
        model = self._model
        inputs = torch.tensor(rocs, dtype=torch.float64, device=model.input_mean.device)
        hidden = (inputs - model.input_mean) / model.input_scale
        masks = iter(self._masks)
        for layer in model.backbone:
            hidden = layer(hidden)
            if isinstance(layer, nn.SiLU):
                mask = next(masks)
                if draw is None:
                    hidden = hidden * mask[:, None, :]
                else:
                    hidden = hidden * mask[draw]
        return model.beam_radius_head(hidden).cpu().numpy()

    def predict_log_radii(self, rocs):
        """Return log radii shaped [draw, design, mirror] in ITM, ETM order."""
        points = np.asarray(rocs, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("Beam dropout requires finite ROC coordinates of shape [N, 2].")
        return self._predict(points)


def _draw_costs(bank, draw, points, cavity_length_m):
    g = cavity_g(points[:, 0], points[:, 1], length_m=cavity_length_m)
    valid_indices = np.flatnonzero((g > 0) & (g < 1))
    costs = np.full(len(points), np.inf)
    if valid_indices.size:
        logs = bank._predict(points[valid_indices], draw=draw)
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            radii = np.exp(logs)
            valid = (np.isfinite(radii) & (radii > 0)).all(axis=1)
            if valid.any():
                values = beam_width_cost(*radii[valid].T)
                costs[valid_indices[valid]] = np.where(np.isfinite(values), values, np.inf)
    return costs


def find_minima(bank, lower, upper, *, seed, cavity_length_m, iterations=100, pso_settings=None):
    """Return the best stable ROC pair for each fixed draw using the same PSO seed."""
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if (lower.shape != (2,) or upper.shape != (2,) or not np.isfinite([lower, upper]).all()
            or not (lower < upper).all()):
        raise ValueError("PSO requires two finite, ordered ROC bounds.")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("PSO seed must be an integer in [0, 2**32).")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("PSO iterations must be a positive integer.")
    settings = PSO_SETTINGS if pso_settings is None else {**PSO_SETTINGS, **pso_settings}
    minima = np.empty((bank.n_samples, 2))
    rng = np.random.get_state()
    try:
        for draw in range(bank.n_samples):
            def objective(points):
                return _draw_costs(bank, draw, points, cavity_length_m)

            objective.mode = "vectorization"
            np.random.seed(seed)
            swarm = SteppablePSO(func=objective, n_dim=2, lb=lower, ub=upper,
                                 max_iter=iterations, **settings)
            swarm.update_pbest()
            swarm.update_gbest()
            for _ in range(iterations):
                swarm.step()
            if not np.isfinite(swarm.gbest_y).all():
                raise RuntimeError(f"No finite beam-cost minimum for dropout draw {draw}.")
            minima[draw] = swarm.gbest_x
    finally:
        np.random.set_state(rng)
    return minima
