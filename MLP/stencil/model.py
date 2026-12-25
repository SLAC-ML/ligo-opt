"""Predict the fixed ROC power stencil or the two nominal mirror radii."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from .features import ROC_MODE, feature_names


FEATURE_NAMES = ("ITM_Rc", "ETM_Rc")
OUTPUT_NAMES = ("nominal_log1p_power", "ITM_odd_w", "ITM_even_w",
                "ETM_odd_w", "ETM_even_w")
POWER_STENCIL_OUTPUT_MODE = "power_stencil"
BEAM_RADII_OUTPUT_MODE = "beam_radii"
BEAM_RADII_OUTPUT_NAMES = ("log_w_ITM_over_1m", "log_w_ETM_over_1m")
DEFAULT_PERTURBATION_FRACTION = 0.0033
DEFAULT_MODEL_CONFIG = {
    "input_size": 2,
    "hidden_sizes": [64, 64],
    "output_size": 5,
    "perturbation_fraction": DEFAULT_PERTURBATION_FRACTION,
    "dtype": "float64",
}


def decode_outputs(outputs):
    """Return ``(nominal_log_power[N,1], signed_deltas[N,4])``.

The signed difference order is ITM+, ITM-, ETM+, ETM-. Odd/even
components are finite-step responses in watts, rather than derivatives.
This exact linear decoding does not assume a locally quadratic power curve.
"""
    if (not isinstance(outputs, torch.Tensor) or outputs.ndim != 2
            or outputs.shape[1] != 5 or not outputs.is_floating_point()):
        raise ValueError("Stencil outputs must be a floating-point [N, 5] tensor.")
    z0, a_i, b_i, a_e, b_e = outputs.split(1, dim=1)
    return z0, torch.cat((b_i + a_i, b_i - a_i, b_e + a_e, b_e - a_e), dim=1)


def encode_deltas(deltas):
    """Convert four signed differences to ``[aI,bI,aE,bE]`` in watts."""
    if (not isinstance(deltas, torch.Tensor) or deltas.ndim != 2
            or deltas.shape[1] != 4 or not deltas.is_floating_point()):
        raise ValueError("Stencil differences must be a floating-point [N, 4] tensor.")
    i_plus, i_minus, e_plus, e_minus = deltas.split(1, dim=1)
    return torch.cat(((i_plus - i_minus) / 2, (i_plus + i_minus) / 2,
                      (e_plus - e_minus) / 2, (e_plus + e_minus) / 2), dim=1)


class StencilMLP(nn.Module):
    """Share a ROC backbone between power-stencil and nominal-radius models.

The nominal beam is implicit in the nominal-cavity preparation policy. This
model does not accept arbitrary input q or arbitrary perturbation step sizes.
All trainable values, normalization buffers, and calculations use float64.
"""

    def __init__(self, input_size=2, hidden_sizes=None, output_size=5,
                 perturbation_fraction=DEFAULT_PERTURBATION_FRACTION,
                 dtype="float64", feature_mode=ROC_MODE, dropout_p=0.0,
                 output_mode=POWER_STENCIL_OUTPUT_MODE):
        super().__init__()
        if output_mode not in (POWER_STENCIL_OUTPUT_MODE, BEAM_RADII_OUTPUT_MODE):
            raise ValueError(f'Unknown stencil output mode: {output_mode!r}')
        if input_size != len(feature_names(feature_mode)):
            raise ValueError('Stencil input size must match feature mode.')
        if output_mode == BEAM_RADII_OUTPUT_MODE:
            if feature_mode != ROC_MODE or output_size != len(BEAM_RADII_OUTPUT_NAMES):
                raise ValueError('Beam radii require ROC-only inputs and output_size=2.')
        elif output_size != len(OUTPUT_NAMES):
            raise ValueError('Power stencil requires output_size=5.')
        self.feature_mode = feature_mode
        self.output_mode = output_mode
        if dtype != "float64":
            raise ValueError("StencilMLP requires dtype='float64'.")
        if (isinstance(dropout_p, bool) or not isinstance(dropout_p, (int, float))
                or not math.isfinite(dropout_p) or not 0 <= dropout_p < 1):
            raise ValueError('dropout_p must be finite and satisfy 0 <= dropout_p < 1.')
        self.dropout_p = float(dropout_p)
        widths = list([64, 64] if hidden_sizes is None else hidden_sizes)
        if not widths or any(isinstance(w, bool) or not isinstance(w, int) or w < 1
                             for w in widths):
            raise ValueError("hidden_sizes must contain positive integers.")
        if (isinstance(perturbation_fraction, bool)
                or not isinstance(perturbation_fraction, (float, int))
                or not math.isfinite(perturbation_fraction)
                or perturbation_fraction <= 0 or perturbation_fraction >= 1):
            raise ValueError("perturbation_fraction must be finite and between zero and one.")
        self.config = {
            "input_size": input_size, "hidden_sizes": widths, "output_size": output_size,
            "perturbation_fraction": float(perturbation_fraction), "dtype": dtype,
        }
        if feature_mode != ROC_MODE:
            self.config['feature_mode'] = feature_mode
        if output_mode != POWER_STENCIL_OUTPUT_MODE:
            self.config['output_mode'] = output_mode
        if self.dropout_p:
            self.config['dropout_p'] = self.dropout_p
        self.register_buffer("input_mean", torch.zeros(input_size, dtype=torch.float64))
        self.register_buffer("input_scale", torch.ones(input_size, dtype=torch.float64))
        layers = []
        previous = input_size
        for width in widths:
            layers.extend((nn.Linear(previous, width, dtype=torch.float64), nn.SiLU()))
            previous = width
        self.backbone = nn.Sequential(*layers)
        # Separate parameter-free modules preserve all historical backbone keys.
        self.hidden_dropout = nn.ModuleList(nn.Dropout(self.dropout_p) for _ in widths)
        if output_mode == BEAM_RADII_OUTPUT_MODE:
            self.beam_radius_head = nn.Linear(previous, output_size, dtype=torch.float64)
        else:
            self.nominal_head = nn.Linear(previous, 1, dtype=torch.float64)
            self.response_head = nn.Linear(previous, 4, dtype=torch.float64)

    @torch.no_grad()
    def set_normalization(self, training_inputs):
        """Fit geometry statistics using the original training designs only."""
        values = torch.as_tensor(training_inputs, dtype=torch.float64,
                                 device=self.input_mean.device)
        if values.ndim != 2 or values.shape[1] != self.config['input_size'] or not len(values):
            raise ValueError(f"Stencil normalization requires nonempty [N, {self.config['input_size']}] inputs.")
        if not torch.isfinite(values).all():
            raise ValueError("Stencil normalization inputs must be finite.")
        self.input_mean.copy_(values.mean(dim=0))
        scale = values.std(dim=0, unbiased=False)
        self.input_scale.copy_(torch.where(scale > 0, scale, torch.ones_like(scale)))

    def forward(self, inputs):
        if (not isinstance(inputs, torch.Tensor) or inputs.ndim != 2
                or inputs.shape[1] != self.config['input_size'] or not inputs.is_floating_point()):
            raise ValueError(f"StencilMLP expects floating-point [N, {self.config['input_size']}] feature inputs.")
        # A caller may provide float32 values, but arithmetic never falls back
        # to float32 and the saved training data preserve full ROC precision.
        inputs = inputs.to(dtype=torch.float64)
        hidden = (inputs - self.input_mean) / self.input_scale
        dropout_index = 0
        for layer in self.backbone:
            hidden = layer(hidden)
            if isinstance(layer, nn.SiLU):
                hidden = self.hidden_dropout[dropout_index](hidden)
                dropout_index += 1
        if self.output_mode == BEAM_RADII_OUTPUT_MODE:
            return self.beam_radius_head(hidden)
        return torch.cat((F.softplus(self.nominal_head(hidden)), self.response_head(hidden)), dim=1)

    def predict_components(self, inputs):
        return decode_outputs(self(inputs))

    def predict_beam_radii(self, inputs):
        """Return positive nominal beam radii in metres, ordered ITM then ETM."""
        if self.output_mode != BEAM_RADII_OUTPUT_MODE:
            raise ValueError('Beam-radius prediction requires the beam_radii output mode.')
        return self(inputs).exp()


def build_stencil_predictor(config=None):
    """Construct this variant without changing the scalar model builder."""
    if config is not None and not isinstance(config, dict):
        raise ValueError("Stencil model configuration must be a dictionary.")
    settings = {**DEFAULT_MODEL_CONFIG, **({} if config is None else config)}
    unknown = set(settings) - (set(DEFAULT_MODEL_CONFIG) | {'feature_mode', 'dropout_p', 'output_mode'})
    if unknown:
        raise ValueError(f"Unknown stencil model settings: {sorted(unknown)}")
    return StencilMLP(**settings)
