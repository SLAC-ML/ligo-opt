"""Train and evaluate the ROC-only stencil beam-radius experiment."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os

import numpy as np
import torch
from torch.nn.functional import mse_loss

from algorithm import SteppablePSO
from utils.beam_cost import (
    BROWNIAN_REFERENCE_PER_M, DEFAULT_APERTURE_RADIUS_M, RTL_COST_REFERENCE_PPM, RTL_COST_WEIGHT,
    beam_width_cost,
)
from utils.cavity_stability import cavity_g
from utils.finesse_base import gnn_base_kat
from .checkpoint import save_checkpoint
from .features import BEAM_MODE, config_hash, encode_inputs, sha256, trace_nominal_features, validate_feature_config
from .model import BEAM_RADII_OUTPUT_MODE, build_stencil_predictor
from .predictor import StencilBeamPredictor


STENCIL_DIR = Path(__file__).resolve().parent
REPO_ROOT = STENCIL_DIR.parents[1]
DEFAULT_TRAIN_CACHE = STENCIL_DIR / "data/run5/features/initial_features.npz"
DEFAULT_REFERENCE_GRID = (
    REPO_ROOT / "finesse_model_test/results/brownian_rtl_cost_tem0_r170mm_50x50_f2bbca9da5ae.npz"
)
DEFAULT_DATA_DIR = STENCIL_DIR / "data/beam_cost"
DEFAULT_MODEL_DIR = STENCIL_DIR / "models/beam_cost"
LOWER_ROCS_M = (-4134.0, 1745.0)
UPPER_ROCS_M = (-1434.0, 4245.0)
MODEL_CONFIG = {"output_mode": BEAM_RADII_OUTPUT_MODE, "output_size": 2}
LEARNING_RATE = 2e-3
PSO_SETTINGS = {"pop": 20, "w": 0.9, "c1": 2.0, "c2": 0.4}


def _load_training_cache(path):
    sidecar = path.with_suffix(".json")
    metadata = json.loads(sidecar.read_text())
    feature_config = validate_feature_config(metadata["feature_config"])
    digest = sha256(path)
    if (digest != metadata["npz_sha256"]
            or config_hash(feature_config) != metadata["feature_config_sha256"]):
        raise ValueError(f"Beam-label cache failed its provenance check: {path}")

    roles = metadata["roles"]
    design_ids = metadata["design_ids"]
    if (Counter(roles) != {"training": 80, "validation": 15}
            or len(design_ids) != len(roles) or len(set(design_ids)) != len(roles)):
        raise ValueError("The Run 5 cache requires 80 training and 15 validation designs with unique IDs.")
    with np.load(path, allow_pickle=False) as cache:
        rocs, radii, inputs = (cache[name] for name in ("rocs", "radii", "inputs"))
    if (rocs.dtype != np.float64 or radii.dtype != np.float64 or rocs.shape != (len(roles), 2)
            or not np.array_equal(inputs, encode_inputs(rocs, radii, feature_mode=BEAM_MODE))):
        raise ValueError("Run 5 ROC and beam-radius arrays disagree with the cached feature recipe.")

    provenance = {
        "npz": str(path),
        "npz_sha256": digest,
        "sidecar": str(sidecar),
        "sidecar_sha256": sha256(sidecar),
        "feature_config": feature_config,
        "feature_config_sha256": metadata["feature_config_sha256"],
        "source_sha256": metadata["source_sha256"],
        "roles": dict(Counter(roles)),
    }
    train = np.asarray(roles) == "training"
    return rocs, radii, train, provenance


def _fit(rocs, radii, train, *, epochs, seed, model_config=MODEL_CONFIG):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = build_stencil_predictor(model_config)
    train_x, val_x = (torch.from_numpy(rocs[mask]) for mask in (train, ~train))
    train_y, val_y = (torch.from_numpy(np.log(radii[mask])) for mask in (train, ~train))
    model.set_normalization(train_x)
    with torch.no_grad():
        model.beam_radius_head.bias.copy_(train_y.mean(dim=0))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        mse_loss(model(train_x), train_y).backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = mse_loss(model(val_x), val_y).item()
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    if not np.isfinite(best_loss):
        raise RuntimeError("Beam-radius training produced no finite validation loss.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        train_loss = mse_loss(model(train_x), train_y).item()
        val_prediction = model.predict_beam_radii(val_x).numpy()
    return model, {
        "seed": seed,
        "epochs": epochs,
        "learning_rate": LEARNING_RATE,
        "best_epoch": best_epoch,
        "selection": "validation_log_radius_mse",
        "train_log_radius_mse": train_loss,
        "validation_log_radius_mse": best_loss,
        "validation_radius_mae_mm": (1e3 * np.abs(val_prediction - radii[~train]).mean(axis=0)).tolist(),
    }


def _load_reference_grid(path, cavity_length_m, cached_rocs):
    with np.load(path, allow_pickle=False) as grid:
        itm, etm = (grid[name] for name in ("ITM_ROC_List", "ETM_ROC_List"))
        stable, costs = grid["stable_grid"], grid["cost_grid"]
        radii = np.stack((grid["w_itm_m"], grid["w_etm_m"]), axis=-1)
    if (itm.ndim != 1 or etm.ndim != 1 or stable.dtype != np.bool_
            or stable.shape != (len(itm), len(etm)) or costs.shape != stable.shape
            or radii.shape != (*stable.shape, 2) or not stable.any()
            or not np.isfinite(itm).all() or not np.isfinite(etm).all()
            or not np.isfinite(costs[stable]).all()):
        raise ValueError(f"Invalid notebook beam-cost reference grid: {path}")
    if (np.isin(cached_rocs[:, 0], itm) & np.isin(cached_rocs[:, 1], etm)).any():
        raise ValueError("A Run 5 cache design also appears in the held-out reference grid.")
    roc_grid = np.stack(np.meshgrid(itm, etm, indexing="ij"), axis=-1)
    g = cavity_g(*np.moveaxis(roc_grid, -1, 0), length_m=cavity_length_m)
    if not np.array_equal(stable, (g > 0) & (g < 1)):
        raise ValueError("Notebook reference grid disagrees with nominal cavity stability.")
    if not np.allclose(costs[stable], beam_width_cost(*radii[stable].T), rtol=1e-10, atol=1e-12):
        raise ValueError("Notebook reference grid disagrees with the shared beam-width objective.")
    return roc_grid, stable, radii, costs


def _predict_costs(predictor, rocs):
    radii = predictor.predict_beam_radii_batch(rocs)
    valid = (np.isfinite(radii) & (radii > 0)).all(axis=1)
    costs = np.full(len(radii), np.inf)
    if valid.any():
        costs[valid] = beam_width_cost(*radii[valid].T)
    return radii, costs


def _grid_metrics(roc_grid, stable, true_radii, true_costs, predicted_radii, predicted_costs):
    valid = stable & np.isfinite(predicted_costs)
    if not valid.any():
        raise RuntimeError("Stencil predictor produced no finite notebook-grid scores.")
    true_best = np.unravel_index(np.where(stable, true_costs, np.inf).argmin(), stable.shape)
    predicted_best = np.unravel_index(np.where(valid, predicted_costs, np.inf).argmin(), stable.shape)
    near_best = stable & (true_costs <= 1.05 * true_costs[true_best])

    def errors(mask):
        scored = mask & valid
        return {
            "reference_count": int(mask.sum()),
            "finite_prediction_count": int(scored.sum()),
            "radius_mae_mm": (1e3 * np.abs(predicted_radii[scored] - true_radii[scored]).mean(axis=0)).tolist()
            if scored.any() else None,
            "cost_mae": float(np.abs(predicted_costs[scored] - true_costs[scored]).mean())
            if scored.any() else None,
        }

    return {
        "all_stable": errors(stable),
        "within_5_percent_of_reference_minimum": errors(near_best),
        "reference_minimum": {
            "rocs_m": roc_grid[true_best].tolist(),
            "cost": float(true_costs[true_best]),
        },
        "surrogate_grid_minimum": {
            "rocs_m": roc_grid[predicted_best].tolist(),
            "predicted_cost": float(predicted_costs[predicted_best]),
            "reference_cost": float(true_costs[predicted_best]),
            "reference_cost_regret": float(true_costs[predicted_best] - true_costs[true_best]),
        },
    }


def _search(predictor, *, seed, iterations):
    def objective(rocs):
        return _predict_costs(predictor, rocs)[1]

    objective.mode = "vectorization"
    rng = np.random.get_state()
    try:
        np.random.seed(seed)
        pso = SteppablePSO(func=objective, n_dim=2, lb=LOWER_ROCS_M, ub=UPPER_ROCS_M,
                           max_iter=iterations, **PSO_SETTINGS)
        pso.update_pbest()
        pso.update_gbest()
        for _ in range(iterations):
            pso.step()
    finally:
        np.random.set_state(rng)

    selected = np.asarray(pso.gbest_x, dtype=float)
    best_cost = float(np.asarray(pso.gbest_y).item())
    if not np.isfinite(best_cost):
        raise RuntimeError("PSO found no finite beam-width cost.")
    predicted, costs = _predict_costs(predictor, selected.reshape(1, 2))
    if not np.isclose(costs[0], best_cost, rtol=1e-12, atol=1e-14):
        raise RuntimeError("Reevaluating the PSO geometry did not reproduce its best score.")
    kat = gnn_base_kat.deepcopy()
    kat.ITM.Rc, kat.ETM.Rc = map(float, selected)
    _, traced, diagnostic = trace_nominal_features(kat)
    if diagnostic is not None:
        raise RuntimeError(f"Finesse could not verify the PSO geometry: {diagnostic}")
    reference_cost = beam_width_cost(*traced)
    return {
        "seed": seed,
        "iterations": iterations,
        "settings": dict(PSO_SETTINGS),
        "lower_rocs_m": list(LOWER_ROCS_M),
        "upper_rocs_m": list(UPPER_ROCS_M),
        "selected_rocs_m": selected.tolist(),
        "predicted_radii_m": predicted[0].tolist(),
        "predicted_cost": best_cost,
        "finesse_radii_m": traced.tolist(),
        "finesse_cost": reference_cost,
        "absolute_cost_error": abs(reference_cost - best_cost),
    }


def _publish(staged_paths, output_paths):
    published = []
    try:
        for staged, output in zip(staged_paths, output_paths):
            os.link(staged, output)
            published.append(output)
    except OSError:
        for output in published:
            output.unlink()
        raise


def _objective_metadata():
    return {
        "name": "beam_width_cost",
        "aperture_radii_m": [DEFAULT_APERTURE_RADIUS_M, DEFAULT_APERTURE_RADIUS_M],
        "internal_rtl_reference_ppm": RTL_COST_REFERENCE_PPM,
        "brownian_reference_per_m": BROWNIAN_REFERENCE_PER_M,
        "internal_rtl_weight": RTL_COST_WEIGHT,
        "brownian_weight": 1.0 - RTL_COST_WEIGHT,
    }


def run_experiment(args):
    cache = args.train_cache.expanduser().resolve()
    reference = args.reference_grid.expanduser().resolve()
    data_dir = args.data_dir.expanduser().resolve()
    model_dir = args.model_dir.expanduser().resolve()
    paths = (model_dir / "base_beam_radii.pt", data_dir / "grid_predictions.npz", data_dir / "summary.json")
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite beam-cost experiment output: {path}")

    rocs, radii, train, provenance = _load_training_cache(cache)
    training_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        model, training = _fit(rocs, radii, train, epochs=args.epochs, seed=args.seed)
        optics = provenance["feature_config"]
        training_metadata = {
            **training,
            "radius_label_cache": provenance,
            "cavity_length_m": optics["cavity_length_m"],
            "wavelength_m": optics["wavelength_m"],
            "radius_nodes": optics["radius_nodes"],
            "geometry_domain": "strict_nominal_0_lt_g_lt_1",
        }
        data_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=model_dir) as model_stage, TemporaryDirectory(dir=data_dir) as data_stage:
            checkpoint = Path(model_stage) / paths[0].name
            save_checkpoint(checkpoint, model, training_metadata=training_metadata)
            predictor = StencilBeamPredictor(checkpoint, device="cpu")
            roc_grid, stable, true_radii, true_costs = _load_reference_grid(
                reference, optics["cavity_length_m"], rocs,
            )
            predicted_radii, predicted_costs = _predict_costs(predictor, roc_grid.reshape(-1, 2))
            predicted_radii = predicted_radii.reshape(true_radii.shape)
            predicted_costs = predicted_costs.reshape(true_costs.shape)
            grid = _grid_metrics(roc_grid, stable, true_radii, true_costs, predicted_radii, predicted_costs)
            search = _search(predictor, seed=args.seed, iterations=args.pso_iterations)
            summary = {
                "objective": _objective_metadata(),
                "model_config": model.config,
                "training": training_metadata,
                "checkpoint": str(paths[0]),
                "checkpoint_sha256": sha256(checkpoint),
                "reference_grid": str(reference),
                "reference_grid_sha256": sha256(reference),
                "grid_predictions": str(paths[1]),
                "grid": grid,
                "pso": search,
            }
            grid_path = Path(data_stage) / paths[1].name
            np.savez_compressed(grid_path, rocs_m=roc_grid, stable_grid=stable,
                                true_radii_m=true_radii, true_costs=true_costs,
                                predicted_radii_m=predicted_radii, predicted_costs=predicted_costs)
            summary_path = Path(data_stage) / paths[2].name
            summary_path.write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
            _publish((checkpoint, grid_path, summary_path), paths)
    finally:
        torch.set_num_threads(training_threads)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-cache", type=Path, default=DEFAULT_TRAIN_CACHE)
    parser.add_argument("--reference-grid", type=Path, default=DEFAULT_REFERENCE_GRID)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--seed", type=int, default=9302)
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--pso-iterations", type=int, default=100)
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be an integer in [0, 2**32).")
    if args.epochs < 1 or args.pso_iterations < 1:
        parser.error("--epochs and --pso-iterations must be positive.")
    result = run_experiment(args)
    pso = result["pso"]
    print(f"PSO selected ITM {pso['selected_rocs_m'][0]:.3f} m, ETM {pso['selected_rocs_m'][1]:.3f} m")
    print(f"Predicted cost {pso['predicted_cost']:.8g}, Finesse cost {pso['finesse_cost']:.8g}")
    print(f"Beam-cost summary written to {(args.data_dir / 'summary.json').resolve()}")


if __name__ == "__main__":
    main()
