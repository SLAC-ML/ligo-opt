"""The original nominal/difference objective applied to direct response heads."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from MLP.losses import (
    DEFAULT_LOSS_CONFIG as SCALAR_LOSS_CONFIG,
    PowerPredictionLoss,
    resolve_loss_config as resolve_scalar_loss_config,
)
from .model import decode_outputs


DEFAULT_LOSS_CONFIG = {**SCALAR_LOSS_CONFIG, "supervision": "nominal_delta", "delta_weight": 10.0}


def resolve_loss_config(overrides=None):
    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError("Stencil loss settings must be a dictionary.")
    config = resolve_scalar_loss_config({**DEFAULT_LOSS_CONFIG,
                                         **({} if overrides is None else overrides)})
    if config["supervision"] != "nominal_delta":
        raise ValueError("The stencil model requires nominal_delta supervision.")
    return config


class GroupedStencilLoss(nn.Module):
    """One nominal criterion plus lambda times four scaled signed errors.

    Missing partners, as in nominal-only failed feedback, contribute no delta
    loss. Complete groups always use mean(four directions), exactly matching
    the scalar model's five-row nominal/delta objective before sample weights.
    """

    def __init__(self, config=None, delta_scale_w=1.0):
        super().__init__()
        self.config = resolve_loss_config(config)
        if (isinstance(delta_scale_w, bool) or not isinstance(delta_scale_w, (float, int))
                or not math.isfinite(delta_scale_w) or delta_scale_w <= 0):
            raise ValueError("delta_scale_w must be finite and positive.")
        self.delta_scale_w = float(delta_scale_w)
        self.nominal_criterion = PowerPredictionLoss(self.config)

    def components(self, outputs, nominal_targets, deltas, delta_mask):
        nominal_prediction, predicted_deltas = decode_outputs(outputs)
        if nominal_targets.shape != nominal_prediction.shape:
            raise ValueError("Nominal targets must have shape [N, 1].")
        if deltas.shape != predicted_deltas.shape or delta_mask.shape != deltas.shape:
            raise ValueError("Difference targets and masks must have shape [N, 4].")
        if delta_mask.dtype != torch.bool:
            raise ValueError("Difference masks must be boolean tensors.")
        values = (outputs, nominal_targets, deltas)
        if any(not value.is_floating_point() for value in values):
            raise ValueError("Stencil predictions and targets must be floating-point tensors.")
        if any(value.device != outputs.device for value in (*values, delta_mask)):
            raise ValueError("Stencil predictions, targets, and masks must share one device.")
        if any(not torch.isfinite(value).all() for value in values):
            raise FloatingPointError("Stencil predictions and targets must be finite.")
        nominal_loss = self.nominal_criterion(nominal_prediction, nominal_targets)
        # where() makes a missing response produce neither error nor gradient.
        errors = torch.where(delta_mask, predicted_deltas - deltas, 0.0) / self.delta_scale_w
        directional = F.smooth_l1_loss(errors, torch.zeros_like(errors), reduction="none")
        delta_loss = directional.mean(dim=1)
        total = nominal_loss + self.config["delta_weight"] * delta_loss
        return {"nominal_loss": nominal_loss, "delta_loss": delta_loss, "total_loss": total}

    def forward(self, outputs, nominal_targets, deltas, delta_mask):
        return self.components(outputs, nominal_targets, deltas, delta_mask)["total_loss"]
