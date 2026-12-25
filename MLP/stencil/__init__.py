"""Geometry-to-fixed-neighborhood surrogate, isolated from the scalar MLP.

Training, checkpoints, and outputs for this variant live below this package.
The scalar ``MLP`` modules retain their existing public interfaces.
"""

from .data import StencilDataset, initial_delta_scale
from .model import StencilMLP, build_stencil_predictor, decode_outputs
from .checkpoint import load_checkpoint, save_checkpoint

__all__ = [
    "StencilDataset", "StencilMLP", "build_stencil_predictor", "decode_outputs",
    "initial_delta_scale", "load_checkpoint", "save_checkpoint",
]
