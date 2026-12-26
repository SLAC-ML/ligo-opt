"""Portable, atomic GP checkpoints including their conditioning observations.

No pickle is used: numerical arrays are stored in NPZ and contract/config/
metadata in a UTF-8 JSON scalar. Loading always validates schema and rebuilds
the posterior without refitting hyperparameters or normalization.
"""

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .model import FEATURE_NAMES, OUTPUT_NAMES, GPStencilModel


SCHEMA_VERSION = 1
MODEL_KIND = "gp_stencil"


def save_checkpoint(path, model, metadata=None, *, overwrite=False):
    """Atomically save a fitted GP; existing artifacts require explicit overwrite."""
    if not isinstance(model, GPStencilModel) or not model.is_fitted:
        raise ValueError("Only fitted GPStencilModel instances can be checkpointed.")
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError("GP checkpoint metadata must be a dictionary.")
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing GP checkpoint: {path}")
    payload = {"schema_version": SCHEMA_VERSION, "model_kind": MODEL_KIND,
               "feature_names": list(FEATURE_NAMES), "output_names": list(OUTPUT_NAMES),
               "dtype": "float64", "response_units": "W",
               "target_transform": "log1p_nominal_power_and_odd_even_responses",
               "backend": model.backend_metadata,
               "config": deepcopy(model.config), "metadata": {} if metadata is None else deepcopy(metadata),
               "fit_summary": deepcopy(model.fit_summary)}
    encoded = json.dumps(payload, allow_nan=False, sort_keys=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False)
    temporary_path = Path(handle.name)
    try:
        with handle:
            np.savez_compressed(handle, payload_json=np.array(encoded), X=model.X, Y=model.Y,
                                mask=model.mask, input_bounds=model.input_bounds,
                                target_mean=model.target_mean, target_scale=model.target_scale,
                                log_parameters=model.log_parameters)
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary_path, path)
        else:
            # Link is atomic and cannot replace an artifact created after the
            # initial existence check; the temporary file lives on this FS.
            os.link(temporary_path, path)
            temporary_path.unlink()
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return path


def load_checkpoint(path, device="auto"):
    """Return (model, metadata), reproducing the saved latent posterior exactly."""
    required = {"payload_json", "X", "Y", "mask", "input_bounds", "target_mean",
                "target_scale", "log_parameters"}
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != required:
            raise ValueError("GP checkpoint has missing or unexpected fields.")
        if archive["payload_json"].shape != ():
            raise ValueError("GP checkpoint payload must be a JSON scalar.")
        payload = json.loads(str(archive["payload_json"].item()))
        if (not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION
                or payload.get("model_kind") != MODEL_KIND
                or payload.get("feature_names") != list(FEATURE_NAMES)
                or payload.get("output_names") != list(OUTPUT_NAMES)
                or payload.get("dtype") != "float64" or payload.get("response_units") != "W"
                or payload.get("target_transform") != "log1p_nominal_power_and_odd_even_responses"
                or not isinstance(payload.get("metadata"), dict)
                or not isinstance(payload.get("fit_summary"), dict)
                or not isinstance(payload.get("config"), dict)):
            raise ValueError("Unsupported or incompatible GP stencil checkpoint contract.")
        arrays = {name: archive[name].copy() for name in required - {"payload_json"}}
    if any(arrays[name].dtype != np.float64 for name in required - {"payload_json", "mask"}):
        raise ValueError("GP checkpoint numerical arrays must use float64.")
    if arrays["mask"].dtype != np.bool_:
        raise ValueError("GP checkpoint mask must be boolean.")
    model = GPStencilModel(input_bounds=arrays["input_bounds"], config=payload["config"], device=device)
    model.target_mean = arrays["target_mean"]
    model.target_scale = arrays["target_scale"]
    model.log_parameters = arrays["log_parameters"]
    model.fit(arrays["X"], arrays["Y"], arrays["mask"], refit=False)
    model.fit_summary = {**payload["fit_summary"], **model.backend_metadata}
    return model, deepcopy(payload["metadata"])
