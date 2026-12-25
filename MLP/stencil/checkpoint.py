"""Independent versioned checkpoints for the geometry-only stencil variant."""

import math
from pathlib import Path

import torch

from .model import (
    BEAM_RADII_OUTPUT_MODE, BEAM_RADII_OUTPUT_NAMES, OUTPUT_NAMES,
    POWER_STENCIL_OUTPUT_MODE, StencilMLP, build_stencil_predictor,
)
from .features import ROC_MODE, BEAM_MODE, feature_names, validate_feature_config, config_hash


SCHEMA_VERSION = 1
BEAM_FEATURE_SCHEMA_VERSION = 2
BEAM_RADII_SCHEMA_VERSION = 3
MODEL_KIND = "stencil"


def save_checkpoint(path, model, detector=None, training_metadata=None):
    if not isinstance(model, StencilMLP):
        raise ValueError("Stencil checkpoints require a StencilMLP model.")
    predicts_radii = model.output_mode == BEAM_RADII_OUTPUT_MODE
    if predicts_radii and detector is not None:
        raise ValueError("Beam-radius checkpoints do not take a power detector.")
    if not predicts_radii and (not isinstance(detector, str) or not detector.startswith("p_")):
        raise ValueError("Stencil checkpoint detector must be a power detector name.")
    if training_metadata is not None and not isinstance(training_metadata, dict):
        raise ValueError("Stencil training metadata must be a dictionary.")
    if any(value.is_floating_point() and value.dtype != torch.float64
           for value in model.state_dict().values()):
        raise ValueError("Stencil model weights and buffers must all use float64.")
    payload = {
        "model_kind": MODEL_KIND,
        "model_config": dict(model.config),
        "feature_names": list(feature_names(model.feature_mode)),
        "dtype": "float64",
        "q_policy": "nominal_cavity_eigenmode",
        "detector": detector,
        "state_dict": {name: value.detach().cpu().clone()
                       for name, value in model.state_dict().items()},
        "training_metadata": {} if training_metadata is None else dict(training_metadata),
    }
    if predicts_radii:
        payload.update(schema_version=BEAM_RADII_SCHEMA_VERSION,
                       output_names=list(BEAM_RADII_OUTPUT_NAMES),
                       radius_units="m", log_radius_reference_m=1.0)
    else:
        payload.update(schema_version=SCHEMA_VERSION, output_names=list(OUTPUT_NAMES),
                       response_units="W", perturbation_fraction=model.config['perturbation_fraction'])
    if model.feature_mode == BEAM_MODE:
        config = validate_feature_config(payload['training_metadata'].get('feature_config'))
        if (payload['training_metadata'].get('stability_policy') != 'all_five'
                or model.config['perturbation_fraction'] != config['perturbation_fraction']
                or payload['training_metadata'].get('cavity_length_m') != config['cavity_length_m']):
            raise ValueError('Beam checkpoints require all-five stability.')
        payload.update(schema_version=BEAM_FEATURE_SCHEMA_VERSION,
                       feature_mode=BEAM_MODE, feature_config=config,
                       feature_config_sha256=config_hash(config))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    payload = torch.load(path, map_location=device, weights_only=True)
    if (not isinstance(payload, dict) or payload.get("model_kind") != MODEL_KIND
            or payload.get("schema_version") not in
            (SCHEMA_VERSION, BEAM_FEATURE_SCHEMA_VERSION, BEAM_RADII_SCHEMA_VERSION)):
        raise ValueError("Unsupported stencil checkpoint; expected model_kind='stencil', schema 1, 2, or 3.")
    schema = payload['schema_version']
    predicts_radii = schema == BEAM_RADII_SCHEMA_VERSION
    required = {"model_config", "feature_names", "output_names", "dtype",
                "q_policy", "detector", "state_dict", "training_metadata"}
    required |= ({"radius_units", "log_radius_reference_m"} if predicts_radii
                 else {"response_units", "perturbation_fraction"})
    if not required.issubset(payload):
        raise ValueError(f"Stencil checkpoint is missing fields: {sorted(required - set(payload))}")
    if not isinstance(payload['training_metadata'], dict):
        raise ValueError('Stencil training_metadata must be a dictionary.')
    model_config = payload['model_config']
    if not isinstance(model_config, dict):
        raise ValueError('Stencil model_config must be a dictionary.')
    mode = model_config.get('feature_mode', ROC_MODE)
    expected_features = BEAM_MODE if schema == BEAM_FEATURE_SCHEMA_VERSION else ROC_MODE
    if mode != expected_features:
        raise ValueError('Checkpoint schema and feature mode disagree.')
    output_mode = model_config.get('output_mode', POWER_STENCIL_OUTPUT_MODE)
    expected_output = BEAM_RADII_OUTPUT_MODE if predicts_radii else POWER_STENCIL_OUTPUT_MODE
    if output_mode != expected_output:
        raise ValueError('Checkpoint schema and output mode disagree.')
    if schema == BEAM_FEATURE_SCHEMA_VERSION:
        config = validate_feature_config(payload.get('feature_config'))
        if (payload.get('feature_mode') != BEAM_MODE or payload.get('feature_config_sha256') != config_hash(config)
                or payload['training_metadata'].get('feature_config') != config
                or payload['training_metadata'].get('feature_config_sha256') != config_hash(config)
                or payload['training_metadata'].get('stability_policy') != 'all_five'
                or payload['perturbation_fraction'] != config['perturbation_fraction']
                or payload['training_metadata'].get('cavity_length_m') != config['cavity_length_m']):
            raise ValueError('Checkpoint feature contract is inconsistent.')
    outputs = BEAM_RADII_OUTPUT_NAMES if predicts_radii else OUTPUT_NAMES
    if payload["feature_names"] != list(feature_names(mode)) or payload["output_names"] != list(outputs):
        raise ValueError("Stencil checkpoint feature or output order is incompatible.")
    if payload["dtype"] != "float64" or payload["q_policy"] != "nominal_cavity_eigenmode":
        raise ValueError("Stencil checkpoint has incompatible precision or q policy.")
    detector = payload["detector"]
    if predicts_radii:
        reference = payload["log_radius_reference_m"]
        if (detector is not None or payload["radius_units"] != "m"
                or isinstance(reference, bool) or reference != 1.0):
            raise ValueError("Stencil checkpoint has an incompatible beam-radius contract.")
    else:
        if payload["response_units"] != "W":
            raise ValueError("Stencil checkpoint has incompatible response units.")
        if not isinstance(detector, str) or not detector.startswith("p_"):
            raise ValueError("Stencil checkpoint has an invalid detector name.")
        fraction = payload["perturbation_fraction"]
        config_fraction = model_config.get("perturbation_fraction")
        if (isinstance(fraction, bool) or not isinstance(fraction, (float, int))
                or not math.isfinite(fraction) or fraction != config_fraction):
            raise ValueError("Stencil checkpoint contains inconsistent perturbation fractions.")
    state = payload["state_dict"]
    if not isinstance(state, dict) or any(
        not isinstance(value, torch.Tensor)
        or value.dtype != torch.float64 or not torch.isfinite(value).all()
        for value in state.values()
    ):
        raise ValueError("Stencil checkpoint weights must be finite float64 tensors.")
    model = build_stencil_predictor(model_config).to(device)
    model.load_state_dict(state)
    if mode == BEAM_MODE and (
            model.input_mean.tolist() != payload['training_metadata'].get('frozen_input_mean')
            or model.input_scale.tolist() != payload['training_metadata'].get('frozen_input_scale')):
        raise ValueError('Checkpoint normalization differs from frozen feature metadata.')
    if (not torch.isfinite(model.input_mean).all() or not torch.isfinite(model.input_scale).all()
            or (model.input_scale <= 0).any()):
        raise ValueError("Stencil checkpoint has invalid input normalization statistics.")
    model.eval()
    return model, payload
