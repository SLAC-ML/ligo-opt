"""The stencil ROC backbone with a scalar, standardized log-cost head."""

import math

import torch
from torch import nn


class DirectCostMLP(nn.Module):
    """Predict standardized log cost; decode with training-only target statistics.

    Geometry normalization is supplied explicitly so the run4 buffers can be
    reused without importing any trained stencil weights. The head is linear:
    standardized log costs can have either sign.
    """

    def __init__(self, input_mean, input_scale, target_mean, target_scale,
                 hidden_sizes=(64, 64)):
        super().__init__()
        widths = list(hidden_sizes)
        if not widths or any(isinstance(w, bool) or not isinstance(w, int) or w < 1
                             for w in widths):
            raise ValueError("hidden_sizes must contain positive integers.")
        mean = torch.as_tensor(input_mean, dtype=torch.float64).detach().cpu().clone()
        scale = torch.as_tensor(input_scale, dtype=torch.float64).detach().cpu().clone()
        if (mean.shape != (2,) or scale.shape != (2,)
                or not torch.isfinite(mean).all() or not torch.isfinite(scale).all()
                or not (scale > 0).all()):
            raise ValueError("Input normalization requires finite two-element buffers and positive scales.")
        if (not math.isfinite(float(target_mean))
                or not math.isfinite(float(target_scale)) or float(target_scale) <= 0):
            raise ValueError("Target normalization requires a finite mean and positive scale.")
        self.config = {"input_size": 2, "hidden_sizes": widths,
                       "output_size": 1, "dtype": "float64",
                       "target": "standardized_log_full_cost"}
        self.register_buffer("input_mean", mean)
        self.register_buffer("input_scale", scale)
        self.register_buffer("target_mean", torch.tensor(float(target_mean), dtype=torch.float64))
        self.register_buffer("target_scale", torch.tensor(float(target_scale), dtype=torch.float64))
        layers = []
        previous = 2
        for width in widths:
            layers.extend((nn.Linear(previous, width, dtype=torch.float64), nn.SiLU()))
            previous = width
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(previous, 1, dtype=torch.float64)

    def forward(self, inputs):
        if (not isinstance(inputs, torch.Tensor) or inputs.ndim != 2
                or inputs.shape[1] != 2 or not inputs.is_floating_point()):
            raise ValueError("DirectCostMLP expects a floating-point [N, 2] tensor.")
        inputs = inputs.to(dtype=torch.float64)
        return self.head(self.backbone((inputs - self.input_mean) / self.input_scale)).squeeze(-1)

    def predict_log_cost(self, inputs):
        return self.target_mean + self.target_scale * self(inputs)

    def predict_cost(self, inputs):
        # Preserve nonfinite predictions so evaluation can count them explicitly.
        return torch.exp(self.predict_log_cost(inputs))
