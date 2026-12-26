"""Decode five latent stencil quantities without clipping physical powers."""

import numpy as np
import torch

from utils.cavity_stability import stable_stencil_mask


def decode_targets(targets):
    """Return nominal, I+, I-, E+, E- powers for arrays ending in five heads."""
    values = np.asarray(targets, dtype=np.float64)
    if values.ndim < 1 or values.shape[-1] != 5:
        raise ValueError("Stencil targets must end in five outputs.")
    z0, ai, bi, ae, be = np.moveaxis(values, -1, 0)
    with np.errstate(over="ignore", invalid="ignore"):
        nominal = np.expm1(z0)
        return np.stack((nominal, nominal + (bi + ai), nominal + (bi - ai),
                         nominal + (be + ae), nominal + (be - ae)), axis=-1)


def full_costs(powers, steps, *, power_weight=0.5, perturbation_weight=0.5):
    """Vectorized utils.calc full objective, with no logging or finite clipping.

    Leading sample dimensions are supported. A nonphysical sample costs infinity;
    callers must not drop it when computing expected improvement.
    """
    values, steps = np.asarray(powers, dtype=np.float64), np.asarray(steps, dtype=np.float64)
    if values.ndim < 2 or values.shape[-1] != 5 or steps.ndim < 1 or steps.shape[-1:] != (2,):
        raise ValueError("Expected powers[...,N,5] and steps[...,N,2].")
    if not all(np.isfinite(v) and v >= 0 for v in (power_weight, perturbation_weight)):
        raise ValueError("Physical cost weights must be finite and nonnegative.")
    try:
        denominator = np.broadcast_to(np.repeat(steps, 2, axis=-1), (*values.shape[:-1], 4))
    except ValueError as exc:
        raise ValueError("ROC steps do not broadcast to the powers.") from exc
    valid = (np.isfinite(values).all(axis=-1) & (values >= 0).all(axis=-1)
             & (values[..., 0] > 0) & np.isfinite(denominator).all(axis=-1)
             & (denominator > 0).all(axis=-1))
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        cost = (power_weight / values[..., 0]
                + perturbation_weight * np.sum(
                    np.abs(values[..., 1:] - values[..., :1]) / denominator, axis=-1))
    return np.where(valid & np.isfinite(cost), cost, np.inf)


def decode_targets_torch(targets):
    """Decode on the input tensor's device, preserving its floating dtype."""
    if not isinstance(targets, torch.Tensor) or targets.ndim < 1 or targets.shape[-1] != 5:
        raise ValueError("Stencil targets must be tensors ending in five outputs.")
    z0, ai, bi, ae, be = targets.movedim(-1, 0)
    nominal = torch.expm1(z0)
    return torch.stack((nominal, nominal + (bi + ai), nominal + (bi - ai),
                        nominal + (be + ae), nominal + (be - ae)), dim=-1)


def full_costs_torch(powers, steps, *, power_weight=0.5, perturbation_weight=0.5):
    """Device-resident equivalent of :func:`full_costs`, including invalid draws."""
    if not isinstance(powers, torch.Tensor):
        raise ValueError("Powers must be a tensor.")
    values = powers
    steps = torch.as_tensor(steps, dtype=values.dtype, device=values.device)
    if values.ndim < 2 or values.shape[-1] != 5 or steps.ndim < 1 or steps.shape[-1:] != (2,):
        raise ValueError("Expected powers[...,N,5] and steps[...,N,2].")
    if not all(np.isfinite(v) and v >= 0 for v in (power_weight, perturbation_weight)):
        raise ValueError("Physical cost weights must be finite and nonnegative.")
    try:
        denominator = torch.broadcast_to(torch.repeat_interleave(steps, 2, dim=-1),
                                         (*values.shape[:-1], 4))
    except RuntimeError as exc:
        raise ValueError("ROC steps do not broadcast to the powers.") from exc
    valid = (torch.isfinite(values).all(dim=-1) & (values >= 0).all(dim=-1)
             & (values[..., 0] > 0) & torch.isfinite(denominator).all(dim=-1)
             & (denominator > 0).all(dim=-1))
    costs = (power_weight / values[..., 0]
             + perturbation_weight * torch.sum(
                 torch.abs(values[..., 1:] - values[..., :1]) / denominator, dim=-1))
    return torch.where(valid & torch.isfinite(costs), costs, torch.inf)


class GPStencilPredictor:
    """Expose independent latent GP marginals and the correlated decoded stencil."""

    def __init__(self, model, *, fraction=0.0033, length_m=3994.47,
                 power_weight=0.5, perturbation_weight=0.5):
        stable_stencil_mask(np.empty((0, 2)), fraction, length_m)
        self.model, self.fraction, self.length_m = model, float(fraction), float(length_m)
        self.power_weight, self.perturbation_weight = power_weight, perturbation_weight

    @property
    def uses_torch(self):
        return callable(getattr(self.model, "predict_torch", None))

    @staticmethod
    def _numpy_result(result):
        return {key: value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value
                for key, value in result.items()}

    @torch.no_grad()
    def predict_torch(self, inputs):
        """Apply the existing stability guard before inference on the GP device."""
        if not self.uses_torch:
            raise TypeError("The model does not provide a Torch posterior.")
        x = np.asarray(inputs.detach().cpu().numpy() if isinstance(inputs, torch.Tensor)
                       else inputs, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
            raise ValueError("Predictor inputs must be finite ROC pairs [N,2].")
        eligible_numpy = stable_stencil_mask(x, self.fraction, self.length_m)
        device = self.model.device
        eligible = torch.as_tensor(eligible_numpy, dtype=torch.bool, device=device)
        mean = torch.full((len(x), 5), torch.nan, dtype=torch.float64, device=device)
        std = torch.full_like(mean, torch.nan)
        if eligible_numpy.any():
            mean[eligible], std[eligible] = self.model.predict_torch(x[eligible_numpy])
        powers = decode_targets_torch(mean)
        steps = torch.as_tensor(np.abs(x) * self.fraction, dtype=torch.float64, device=device)
        costs = full_costs_torch(powers, steps, power_weight=self.power_weight,
                                 perturbation_weight=self.perturbation_weight)
        return {"mean": mean, "std": std, "powers": powers, "steps": steps,
                "eligible": eligible, "cost_at_mean_targets": costs}

    def predict(self, inputs):
        if self.uses_torch:
            return self._numpy_result(self.predict_torch(inputs))
        x = np.asarray(inputs, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
            raise ValueError("Predictor inputs must be finite ROC pairs [N,2].")
        eligible = stable_stencil_mask(x, self.fraction, self.length_m)
        mean, std = np.full((len(x), 5), np.nan), np.full((len(x), 5), np.nan)
        if eligible.any():
            mean[eligible], std[eligible] = self.model.predict(x[eligible])
        powers = decode_targets(mean)
        steps = np.abs(x) * self.fraction
        cost = full_costs(powers, steps, power_weight=self.power_weight,
                          perturbation_weight=self.perturbation_weight)
        return {"mean": mean, "std": std, "powers": powers, "steps": steps,
                "eligible": eligible, "cost_at_mean_targets": cost}

    def posterior_costs(self, inputs, base_normals):
        """Use fixed standard-normal draws, shared across candidate evaluations.

        This is a collection of q=1 marginal acquisition estimates, not a joint
        sampled function over all candidate geometries.
        """
        if self.uses_torch:
            return self._numpy_result(self.posterior_costs_torch(inputs, base_normals))
        normals = np.asarray(base_normals, dtype=np.float64)
        if normals.ndim != 2 or normals.shape[1] != 5 or not np.isfinite(normals).all():
            raise ValueError("Base normal draws must be finite [samples,5].")
        result = self.predict(inputs)
        with np.errstate(invalid="ignore", over="ignore"):
            targets = result["mean"][None] + result["std"][None] * normals[:, None, :]
        samples = decode_targets(targets)
        costs = full_costs(samples, result["steps"], power_weight=self.power_weight,
                           perturbation_weight=self.perturbation_weight)
        costs[:, ~result["eligible"]] = np.inf
        result["cost_samples"] = costs
        return result

    @torch.no_grad()
    def posterior_costs_torch(self, inputs, base_normals):
        """Keep latent sampling, stencil decoding, and all cost samples on device."""
        normals = torch.as_tensor(base_normals, dtype=torch.float64, device=self.model.device)
        if normals.ndim != 2 or normals.shape[1] != 5 or not torch.isfinite(normals).all():
            raise ValueError("Base normal draws must be finite [samples,5].")
        result = self.predict_torch(inputs)
        targets = result["mean"][None] + result["std"][None] * normals[:, None, :]
        samples = decode_targets_torch(targets)
        costs = full_costs_torch(samples, result["steps"], power_weight=self.power_weight,
                                 perturbation_weight=self.perturbation_weight)
        costs[:, ~result["eligible"]] = torch.inf
        result["cost_samples"] = costs
        return result
