#!/usr/bin/env python
"""Prepare, train, and report the isolated direct-cost MLP diagnostic.

Use the repository's ligoopt interpreter; this entry point never calls Finesse,
PSO, beam tracing, or the BAX/online-data loop.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from archive.MLP.direct_cost.dataset import prepare_data
from archive.MLP.direct_cost.evaluation import evaluate_run, load_grid_benchmark
from archive.MLP.direct_cost.training import fit_model, load_model, predict_costs, resolve_device


DEFAULT_CONFIG = REPO_ROOT / "archive/MLP/direct_cost/configs/run2.json"


def _path(value):
    result = Path(value).expanduser()
    return (result if result.is_absolute() else REPO_ROOT / result).resolve()


def _write_json_once(path, payload):
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists():
        if json.loads(path.read_text()) != payload:
            raise FileExistsError(f"Existing prepared artifact belongs to different inputs/settings: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def load_config(path):
    config = json.loads(Path(path).read_text())
    expected_keys = {"version", "run_name", "sources", "expected_sha256", "seeds",
                     "training", "capacity_probe", "runtime", "paths"}
    if set(config) != expected_keys or config["version"] != 1:
        raise ValueError("Unsupported or incomplete direct-cost run configuration.")
    seeds = config["seeds"]
    if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds)
            or any(isinstance(seed, bool) or not isinstance(seed, int)
                   or not 0 <= seed < 2**32 for seed in seeds)):
        raise ValueError("seeds must be a nonempty list of distinct integer seeds.")
    if set(config["paths"]) != {"data_dir", "models_dir", "output_dir", "report_md", "report_html", "grid"}:
        raise ValueError("The run paths do not match the supported experiment layout.")
    if set(config["runtime"]) != {"device", "cpu_threads"}:
        raise ValueError("Runtime requires device and cpu_threads.")
    threads = config["runtime"]["cpu_threads"]
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("cpu_threads must be a positive integer.")
    probe = config["capacity_probe"]
    if set(probe) != {"enabled", "seed", "epochs"} or not isinstance(probe["enabled"], bool):
        raise ValueError("Capacity probe configuration is invalid.")
    if not isinstance(probe["epochs"], int) or isinstance(probe["epochs"], bool) or probe["epochs"] < 1:
        raise ValueError("Capacity probe epochs must be a positive integer.")
    if (isinstance(probe["seed"], bool) or not isinstance(probe["seed"], int)
            or not 0 <= probe["seed"] < 2**32):
        raise ValueError("Capacity probe seed is invalid.")
    return config


def prepare_run(config):
    data = prepare_data(config, repo_root=REPO_ROOT)
    grid = load_grid_benchmark(path=_path(config["paths"]["grid"]))
    if grid["shape"] != (50, 50) or int(grid["stable_mask"].sum()) != 1946 or int(grid["core_mask"].sum()) != 697:
        raise ValueError("The saved run4 benchmark domain/counts have changed.")
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    data_dir = _path(config["paths"]["data_dir"])
    frozen = {"configuration_sha256": digest, "config": config,
              "source_manifest": data["manifest"],
              "benchmark": {"source": grid["source"], "source_sha256": grid["source_sha256"],
                            "stable_count": 1946, "low_cost_count": 697}}
    _write_json_once(data_dir / "manifest.json", frozen)
    _write_json_once(data_dir / "run_config.json", config)
    archive = {name: np.asarray(data[name]) for name in (
        "train_inputs", "validation_inputs", "train_cost", "validation_cost",
        "train_y", "validation_y", "input_mean", "input_scale", "target_mean", "target_scale")}
    target_path = data_dir / "targets.npz"
    if target_path.exists():
        with np.load(target_path, allow_pickle=False) as previous:
            if set(previous.files) != set(archive) or any(
                    not np.array_equal(previous[name], value) for name, value in archive.items()):
                raise FileExistsError(f"Prepared targets differ from saved targets: {target_path}")
    else:
        np.savez_compressed(target_path, **archive)
    records_path = data_dir / "targets.csv"
    if not records_path.exists():
        records = data["train_records"] + data["validation_records"]
        with records_path.open("w", newline="") as stream:
            fields = list(records[0])
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for record in records:
                writer.writerow({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                                 for key, value in record.items()})
    print(f"Prepared {len(data['train_inputs'])} training and {len(data['validation_inputs'])} validation designs; "
          "saved labels, source hashes, split, and preprocessing verified.", flush=True)
    print(f"Targets and provenance: {data_dir}", flush=True)
    return data, grid


def _completed_fit(data, settings, seed, output_dir, device, selection, run_kind):
    metadata_path = output_dir / "run.json"
    if not metadata_path.is_file():
        raise FileExistsError(f"A partial fit already exists at {output_dir}. Preserve it and use a new output directory.")
    result = json.loads(metadata_path.read_text())
    required = {"seed": seed, "run_kind": run_kind, "selection": selection,
                "settings": settings, "source_manifest": data["manifest"],
                "completed_epochs": settings["epochs"],
                "completed_optimizer_steps": settings["epochs"] * settings["updates_per_epoch"]}
    if any(result.get(name) != value for name, value in required.items()):
        raise ValueError(f"Saved fit settings or sources do not match this run: {metadata_path}")
    checkpoint = output_dir / "best.pt"
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != result.get("checkpoint_sha256"):
        raise ValueError(f"The selected checkpoint changed after training: {checkpoint}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    checkpoint_metadata = payload.get("metadata", {})
    checkpoint_required = {name: value for name, value in required.items()
                           if name not in {"completed_epochs", "completed_optimizer_steps"}}
    checkpoint_required.update(best_epoch=result["best_epoch"], best_score=result["best_score"])
    if any(checkpoint_metadata.get(name) != value for name, value in checkpoint_required.items()):
        raise ValueError(f"Selected checkpoint metadata does not match its completed fit: {checkpoint}")
    result["model"] = load_model(checkpoint, device=device)
    result["checkpoint_path"] = str(checkpoint)
    result["history"] = json.loads((output_dir / "history.json").read_text())
    if len(result["history"]) != settings["epochs"]:
        raise ValueError(f"Saved fit history is incomplete: {output_dir}")
    score_key = "validation_loss" if selection == "validation" else "training_loss"
    best = min(result["history"], key=lambda row: row[score_key])
    if best["epoch"] != result["best_epoch"] or best[score_key] != result["best_score"]:
        raise ValueError(f"Selected checkpoint disagrees with the recorded loss history: {output_dir}")
    split = "validation" if selection == "validation" else "train"
    with torch.no_grad():
        inputs = torch.as_tensor(data[f"{split}_inputs"], dtype=torch.float64, device=device)
        targets = torch.as_tensor(data[f"{split}_y"], dtype=torch.float64, device=device)
        actual_score = float(torch.mean((result["model"](inputs) - targets) ** 2))
    if not np.isclose(actual_score, result["best_score"], rtol=1e-10, atol=1e-12):
        raise ValueError(f"Reloaded checkpoint loss disagrees with the recorded selection score: {checkpoint}")
    return result


def _fit_or_load(data, settings, seed, output_dir, device, selection, run_kind, *, resume, analyze_only):
    if analyze_only or (resume and output_dir.exists()):
        print(f"Loading completed {run_kind} seed {seed}: {output_dir}", flush=True)
        return _completed_fit(data, settings, seed, output_dir, device, selection, run_kind)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Fit output already exists; use --resume for completed fits: {output_dir}")
    return fit_model(data, settings, seed=seed, output_dir=output_dir, device=device,
                     selection=selection, run_kind=run_kind)


def predict_stable_grid(model, grid):
    """Apply the frozen all-five gate before inference, preserving infinite costs."""
    stable = np.asarray(grid["stable_mask"], dtype=bool).ravel()
    prediction = np.full(len(stable), np.inf, dtype=np.float64)
    prediction[stable] = predict_costs(model, np.asarray(grid["inputs"])[stable])
    return prediction.reshape(grid["shape"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", help="auto (CUDA when available), cpu, cuda, or cuda:N")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Validate and save initial targets; do not train.")
    mode.add_argument("--analyze-only", action="store_true", help="Regenerate reports from completed fits.")
    parser.add_argument("--resume", action="store_true", help="Reuse verified completed fits; partial fits are preserved.")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    torch.set_num_threads(config["runtime"]["cpu_threads"])
    data, grid = prepare_run(config)
    if args.prepare_only:
        print("Preparation complete. No training or simulation was run.", flush=True)
        return 0
    device = resolve_device(args.device or config["runtime"]["device"])
    print(f"Direct-cost run {config['run_name']}; device {device}; "
          f"{len(config['seeds'])} main seeds; no simulations or online data.", flush=True)
    print(f"Training: {len(data['train_inputs'])} designs, "
          f"{config['training']['updates_per_epoch']} update(s) per epoch, "
          f"{config['training']['epochs']} epochs.", flush=True)
    model_dir = _path(config["paths"]["models_dir"])
    seed_results = []
    for seed in config["seeds"]:
        result = _fit_or_load(data, config["training"], seed, model_dir / f"seed{seed}", device,
                              "validation", "main", resume=args.resume, analyze_only=args.analyze_only)
        result.update(train_prediction=predict_costs(result["model"], data["train_inputs"]),
                      validation_prediction=predict_costs(result["model"], data["validation_inputs"]),
                      grid_prediction=predict_stable_grid(result["model"], grid))
        del result["model"]
        seed_results.append(result)
    probe_config = config["capacity_probe"]
    capacity = None
    if probe_config["enabled"]:
        settings = {**config["training"], "epochs": probe_config["epochs"], "weight_decay": 0.0}
        capacity = _fit_or_load(data, settings, probe_config["seed"], model_dir / "capacity_probe", device,
                                "training", "capacity_probe", resume=args.resume, analyze_only=args.analyze_only)
        capacity.update(train_prediction=predict_costs(capacity["model"], data["train_inputs"]),
                        validation_prediction=predict_costs(capacity["model"], data["validation_inputs"]))
        del capacity["model"]
    evaluate_run(data, seed_results, _path(config["paths"]["output_dir"]),
                           report_md=_path(config["paths"]["report_md"]),
                           report_html=_path(config["paths"]["report_html"]),
                           capacity_result=capacity, grid=grid, run_name=config["run_name"])
    print(f"Complete. Report: {_path(config['paths']['report_html'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
