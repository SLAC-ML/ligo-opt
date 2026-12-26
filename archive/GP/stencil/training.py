"""Public fitting entry point for the exact stencil GP."""

import numpy as np

from .model import DEFAULT_INPUT_BOUNDS, GPStencilModel, resolve_device, validate_config


def fit_model(X, Y, mask=None, *, input_bounds=None, config=None,
              model=None, seed=9302, refit=True, device=None):
    """Fit initial labels or update a warm-started model with all accumulated labels.

    Callers must pass training data only. Normalization is frozen by the first
    fit, including after a checkpoint reload. Validation is never conditioning
    data and never enters likelihood optimization.
    """
    if model is None:
        model = GPStencilModel(input_bounds=DEFAULT_INPUT_BOUNDS if input_bounds is None else input_bounds,
                               config=config, device="auto" if device is None else device)
    elif not isinstance(model, GPStencilModel):
        raise ValueError("model must be a GPStencilModel.")
    elif config is not None and model.config != validate_config(config):
        raise ValueError("Cannot change GP configuration while warm-starting a fitted model.")
    if device is not None and resolve_device(device) != model.device:
        raise ValueError("Cannot change device while warm-starting; reload the checkpoint on the desired device.")
    if input_bounds is not None and not np.array_equal(np.asarray(input_bounds), model.input_bounds):
        raise ValueError("Cannot change fixed input bounds while updating a fitted GP.")
    summary = model.fit(X, Y, mask, refit=refit, seed=seed)
    return model, summary
