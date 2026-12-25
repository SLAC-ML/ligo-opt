"""Fixed-budget scalar-cost training, with no simulator, PSO, or online loop."""

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from .model import DirectCostMLP


CHECKPOINT_TYPE = "direct_cost_mlp"


def resolve_device(device="auto"):
    """Use CUDA when available; fail explicitly for an unavailable requested GPU."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = torch.device(device)
    if result.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this Python process.")
    if result.type not in {"cpu", "cuda"}:
        raise ValueError("This float64 experiment supports CPU and CUDA devices.")
    return result


def design_batches(n_designs, updates_per_epoch, generator):
    """Use one ordered full batch, or shuffle designs into smaller batches."""
    if (isinstance(n_designs, bool) or not isinstance(n_designs, int) or n_designs < 1
            or isinstance(updates_per_epoch, bool) or not isinstance(updates_per_epoch, int)
            or not 1 <= updates_per_epoch <= n_designs):
        raise ValueError("Require 1 <= updates_per_epoch <= n_designs, both integers.")
    if updates_per_epoch == 1:
        # Every training design contributes at the same weights; no shuffle.
        return (torch.arange(n_designs),)
    return torch.tensor_split(torch.randperm(n_designs, generator=generator), updates_per_epoch)


def predict_costs(model, inputs, device=None):
    destination = next(model.parameters()).device if device is None else torch.device(device)
    values = torch.as_tensor(np.asarray(inputs), dtype=torch.float64, device=destination)
    model.eval()
    with torch.no_grad():
        return model.predict_cost(values).detach().cpu().numpy()


def load_model(path, device="cpu"):
    """Load this experiment's own trusted checkpoint and all frozen buffers."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("checkpoint_type") != CHECKPOINT_TYPE or payload.get("version") != 1:
        raise ValueError("This is not a supported direct-cost checkpoint.")
    norm = payload["normalization"]
    model = DirectCostMLP(**norm, hidden_sizes=payload["model_config"]["hidden_sizes"])
    if model.config != payload["model_config"]:
        raise ValueError("Checkpoint model configuration is inconsistent.")
    model.load_state_dict(payload["model_state"], strict=True)
    # Duplicate normalization metadata is checked, rather than silently ignored.
    for name, value in norm.items():
        expected = torch.as_tensor(value, dtype=torch.float64)
        if not torch.equal(getattr(model, name), expected):
            raise ValueError(f"Checkpoint normalization disagrees for {name}.")
    model.to(resolve_device(device)).eval()
    return model


def _settings(settings, n_designs):
    result = {"epochs": 1000, "updates_per_epoch": 13, "learning_rate": 1e-3,
              "weight_decay": 1e-4, "hidden_sizes": [64, 64], "print_interval": 50}
    unknown = set(settings) - set(result)
    if unknown:
        raise ValueError(f"Unknown direct-cost training settings: {sorted(unknown)}")
    result.update(settings)
    for name in ("epochs", "updates_per_epoch", "print_interval"):
        value = result[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if result["updates_per_epoch"] > n_designs:
        raise ValueError("Cannot have more nonempty batches than training designs.")
    for name in ("learning_rate", "weight_decay"):
        value = result[name]
        if (isinstance(value, bool) or not isinstance(value, (float, int))
                or not math.isfinite(value) or value < 0
                or (name == "learning_rate" and value == 0)):
            raise ValueError(f"Invalid {name}.")
    return result


def _relative_mae(prediction, target, target_scale):
    with np.errstate(over="ignore", invalid="ignore"):
        relative = np.abs(np.expm1((prediction - target) * target_scale))
    return float(relative.mean()) if np.isfinite(relative).all() else None


def fit_model(data, settings, *, seed, output_dir, device="cpu",
              selection="validation", run_kind="main"):
    """Fit fresh weights and save the best split loss, never consulting a grid.

    ``selection='training'`` is reserved for the separate unregularized capacity
    probe. Full-split loss is recomputed after each epoch for checkpoint choice.
    """
    if selection not in {"validation", "training"}:
        raise ValueError("selection must be validation or training.")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32).")
    train_x = np.asarray(data["train_inputs"], dtype=np.float64)
    validation_x = np.asarray(data["validation_inputs"], dtype=np.float64)
    train_y = np.asarray(data["train_y"], dtype=np.float64)
    validation_y = np.asarray(data["validation_y"], dtype=np.float64)
    for role, x, y in (("training", train_x, train_y),
                       ("validation", validation_x, validation_y)):
        if (x.ndim != 2 or x.shape != (len(x), 2) or y.shape != (len(x),)
                or not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError(f"Invalid {role} tensors.")
    params = _settings(settings, len(train_x))
    if selection == "training" and (run_kind != "capacity_probe" or params["weight_decay"] != 0):
        raise ValueError("Training-based selection requires a zero-weight-decay capacity_probe.")
    if run_kind == "main" and selection != "validation":
        raise ValueError("Main models must use validation checkpoint selection.")
    output_dir = Path(output_dir)
    outputs = {name: output_dir / name for name in ("best.pt", "history.csv", "history.json", "run.json")}
    for path in outputs.values():
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite training output: {path}")
    destination = resolve_device(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if destination.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        return _fit(data, params, seed, output_dir, outputs, destination, selection,
                    run_kind, train_x, validation_x, train_y, validation_y)
    finally:
        torch.use_deterministic_algorithms(previous_determinism, warn_only=previous_warn_only)


def _fit(data, params, seed, output_dir, outputs, device, selection, run_kind,
         train_x, validation_x, train_y, validation_y):
    normalization = {name: np.asarray(data[name]).tolist()
                     for name in ("input_mean", "input_scale", "target_mean", "target_scale")}
    model = DirectCostMLP(**normalization, hidden_sizes=params["hidden_sizes"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"],
                                 weight_decay=params["weight_decay"])
    generator = torch.Generator(device="cpu").manual_seed(seed)
    tx = torch.as_tensor(train_x, dtype=torch.float64, device=device)
    vx = torch.as_tensor(validation_x, dtype=torch.float64, device=device)
    ty = torch.as_tensor(train_y, dtype=torch.float64, device=device)
    vy = torch.as_tensor(validation_y, dtype=torch.float64, device=device)
    target_scale = float(data["target_scale"])
    criterion = f"{selection}_standardized_log_cost_mse"
    full_batch = params["updates_per_epoch"] == 1
    quotient, remainder = divmod(len(tx), params["updates_per_epoch"])
    metadata = {
        "seed": seed, "run_kind": run_kind, "selection": selection,
        "checkpoint_criterion": criterion, "settings": params,
        "training_design_count": len(tx), "validation_design_count": len(vx),
        "normalization": normalization, "source_manifest": data.get("manifest", {}),
        "device": str(device), "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__), "deterministic_algorithms": True,
        "cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "fresh_weights": True, "grid_used_for_selection": False,
        "batching": "full_batch" if full_batch else "mini_batch",
        "designs_per_update": len(tx) if full_batch else None,
        "batch_design_counts": [quotient + (index < remainder)
                                for index in range(params["updates_per_epoch"])],
        "shuffle_training_designs": not full_batch,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    history, best_score, best_epoch = [], math.inf, None
    print(f"{run_kind} seed {seed}: {metadata['batching']}; "
          f"{metadata['batch_design_counts']} designs per update; "
          f"{params['updates_per_epoch']} update(s) per epoch.", flush=True)
    started = time.perf_counter()
    with outputs["history.csv"].open("w", newline="") as stream:
        writer = None
        for epoch in range(1, params["epochs"] + 1):
            model.train()
            online_loss = 0.0
            for indices in design_batches(len(tx), params["updates_per_epoch"], generator):
                indices = indices.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = torch.mean((model(tx[indices]) - ty[indices]) ** 2)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite batch loss at epoch {epoch}.")
                loss.backward()
                optimizer.step()
                online_loss += float(loss.detach()) * len(indices) / len(tx)
            model.eval()
            with torch.no_grad():
                tp, vp = model(tx), model(vx)
                train_loss = float(torch.mean((tp - ty) ** 2))
                validation_loss = float(torch.mean((vp - vy) ** 2))
                train_cost, validation_cost = model.predict_cost(tx), model.predict_cost(vx)
                invalid_train = int((~torch.isfinite(train_cost) | (train_cost <= 0)).sum())
                invalid_validation = int((~torch.isfinite(validation_cost) | (validation_cost <= 0)).sum())
            if not math.isfinite(train_loss) or not math.isfinite(validation_loss):
                raise FloatingPointError(f"Nonfinite full-split loss at epoch {epoch}.")
            row = {
                "epoch": epoch, "optimizer_steps": epoch * params["updates_per_epoch"],
                "training_loss": train_loss, "validation_loss": validation_loss,
                "training_log_mse": train_loss * target_scale**2,
                "validation_log_mse": validation_loss * target_scale**2,
                "online_training_loss": online_loss,
                "train_relative_mae": _relative_mae(tp.cpu().numpy(), train_y, target_scale),
                "validation_relative_mae": _relative_mae(vp.cpu().numpy(), validation_y, target_scale),
                "training_invalid_cost_count": invalid_train,
                "validation_invalid_cost_count": invalid_validation,
            }
            history.append(row)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            score = validation_loss if selection == "validation" else train_loss
            if score < best_score:
                best_score, best_epoch = score, epoch
                payload = {
                    "checkpoint_type": CHECKPOINT_TYPE, "version": 1,
                    "model_config": model.config, "normalization": normalization,
                    "model_state": {key: value.detach().cpu().clone()
                                    for key, value in model.state_dict().items()},
                    "metadata": {**metadata, "best_epoch": epoch, "best_score": score,
                                 "optimizer_steps": row["optimizer_steps"]},
                }
                temporary = outputs["best.pt"].with_suffix(".pt.tmp")
                torch.save(payload, temporary)
                temporary.replace(outputs["best.pt"])
            if epoch == 1 or epoch == params["epochs"] or epoch % params["print_interval"] == 0:
                print(f"{run_kind} seed {seed}, epoch {epoch}/{params['epochs']}: "
                      f"train log-MSE {row['training_log_mse']:.6g}; "
                      f"validation log-MSE {row['validation_log_mse']:.6g}; "
                      f"best {selection} epoch {best_epoch}", flush=True)
    metadata.update(best_epoch=best_epoch, best_score=best_score,
                    completed_epochs=params["epochs"],
                    completed_optimizer_steps=params["epochs"] * params["updates_per_epoch"],
                    wall_time_seconds=time.perf_counter() - started,
                    checkpoint_path=str(outputs["best.pt"].resolve()),
                    checkpoint_sha256=hashlib.sha256(outputs["best.pt"].read_bytes()).hexdigest())
    outputs["history.json"].write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
    outputs["run.json"].write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return {**metadata, "model": load_model(outputs["best.pt"], device=device),
            "history": history}
