"""Run 40 beam-radius feedback rounds using PSO and approximate InfoBAX."""

import argparse
import fcntl
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.stats import qmc
from torch.nn.functional import mse_loss

from utils.beam_cost import beam_width_cost
from utils.cavity_stability import cavity_g
from utils.finesse_base import gnn_base_kat
from .beam_bax import score_queries
from .beam_bax_search import BeamDropoutBank, find_minima
from .beam_cost_run import (
    DEFAULT_REFERENCE_GRID, DEFAULT_TRAIN_CACHE, LOWER_ROCS_M, MODEL_CONFIG,
    PSO_SETTINGS, STENCIL_DIR, UPPER_ROCS_M, _fit, _grid_metrics,
    _load_reference_grid, _load_training_cache, _objective_metadata, _predict_costs,
)
from .checkpoint import load_checkpoint, save_checkpoint
from .features import config_hash, sha256, trace_nominal_features
from .predictor import StencilBeamPredictor


TOTAL_ROUNDS = 40
N_DRAWS = 64
PSO_ITERATIONS = 100
SEED = 9302
BASE_EPOCHS = 1500
FEEDBACK_EPOCHS = 20
FEEDBACK_LEARNING_RATE = 1e-4
BEAM_MODEL_CONFIG = {**MODEL_CONFIG, "dropout_p": 0.1}
SOBOL_POWER = 12
LOCAL_HALF_WIDTHS_M = (270.0, 250.0)
DUPLICATE_TOLERANCE_M = 0.1
MINIMUM_BIN_WIDTH_M = 25.0
N_FANTASIES = 8
MIN_RADIUS_ERROR_SCALE = 1e-3


@contextmanager
def _staged_path(path):
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        yield staged
        staged.replace(path)


def _write_record(path, record):
    with _staged_path(path) as staged:
        staged.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def _write_model(path, model, metadata):
    with _staged_path(path) as staged:
        save_checkpoint(staged, model, training_metadata=metadata)


def _read_record(path):
    return json.loads(path.read_text())


def _manifest(run_number, model_dir, provenance):
    return {
        "schema_version": 1,
        "run_number": run_number,
        "model_dir": str(model_dir),
        "model_config": BEAM_MODEL_CONFIG,
        "radius_label_cache": provenance,
        "reference_grid": str(DEFAULT_REFERENCE_GRID),
        "reference_grid_sha256": sha256(DEFAULT_REFERENCE_GRID),
        "objective": _objective_metadata(),
        "total_rounds": TOTAL_ROUNDS,
        "seed": SEED,
        "training": {
            "base_epochs": BASE_EPOCHS,
            "feedback_epochs": FEEDBACK_EPOCHS,
            "feedback_learning_rate": FEEDBACK_LEARNING_RATE,
            "replay": "equal_weight_initial_and_successful_feedback",
        },
        "pso": {
            "iterations": PSO_ITERATIONS,
            "settings": PSO_SETTINGS,
            "lower_rocs_m": list(LOWER_ROCS_M),
            "upper_rocs_m": list(UPPER_ROCS_M),
        },
        "acquisition": {
            "method": "approximate_information_gain_about_pso_minimum_region",
            "dropout_draws": N_DRAWS,
            "sobol_proposals_per_region": 2**SOBOL_POWER,
            "local_half_widths_m": list(LOCAL_HALF_WIDTHS_M),
            "duplicate_tolerance_m": DUPLICATE_TOLERANCE_M,
            "minimum_bin_width_m": MINIMUM_BIN_WIDTH_M,
            "fantasies_per_draw": N_FANTASIES,
            "log_radius_error_scale_floor": MIN_RADIUS_ERROR_SCALE,
            "tie_break": "lowest_dropout_mean_beam_cost",
        },
    }


def _seed(round_number, channel):
    # Separate reproducible streams for masks, PSO, fantasies, and training.
    return int(np.random.SeedSequence([SEED, round_number, channel]).generate_state(1)[0])


def _stable(rocs, length_m):
    g = cavity_g(rocs[:, 0], rocs[:, 1], length_m=length_m)
    return (g > 0.0) & (g < 1.0)


def _query_bank(initial_best, length_m):
    lower, upper = np.asarray(LOWER_ROCS_M), np.asarray(UPPER_ROCS_M)
    center = np.asarray(initial_best["rocs_m"])
    local_lower = np.maximum(lower, center - LOCAL_HALF_WIDTHS_M)
    local_upper = np.minimum(upper, center + LOCAL_HALF_WIDTHS_M)
    parts = []
    for channel, (start, stop) in enumerate(((lower, upper), (local_lower, local_upper))):
        unit = qmc.Sobol(d=2, scramble=True, seed=_seed(0, channel)).random_base2(SOBOL_POWER)
        parts.append(qmc.scale(unit, start, stop))
    bank = np.concatenate(parts)
    return bank[_stable(bank, length_m)]


def _unmeasured(candidates, attempted, length_m):
    _, first = np.unique(candidates, axis=0, return_index=True)
    candidates = candidates[np.sort(first)]
    duplicates = (np.abs(candidates[:, None, :] - attempted[None, :, :])
                  <= DUPLICATE_TOLERANCE_M).all(axis=2).any(axis=1)
    # The known 50 × 50 notebook coordinates are held out along with their labels.
    axes = np.linspace(LOWER_ROCS_M, UPPER_ROCS_M, 50)
    on_grid = np.isclose(candidates[:, None, :], axes[None, :, :], rtol=0, atol=1e-8).any(axis=1).all(axis=1)
    return candidates[~duplicates & ~on_grid & _stable(candidates, length_m)]


def _propose(model, query_bank, attempted, length_m, error_scale, round_number):
    mask_seed, pso_seed, fantasy_seed = (_seed(round_number, channel) for channel in range(3))
    bank = BeamDropoutBank(model, n_samples=N_DRAWS, seed=mask_seed)
    minima = find_minima(
        bank, LOWER_ROCS_M, UPPER_ROCS_M, seed=pso_seed, cavity_length_m=length_m,
        iterations=PSO_ITERATIONS, pso_settings=PSO_SETTINGS,
    )
    candidates = _unmeasured(np.vstack((query_bank, minima)), attempted, length_m)
    if not len(candidates):
        raise RuntimeError("InfoBAX has no unmeasured stable candidates.")
    log_radii = np.concatenate([
        bank.predict_log_radii(batch) for batch in np.array_split(candidates, (len(candidates) + 511) // 512)
    ], axis=1)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        radii = np.exp(log_radii)
    valid = (np.isfinite(radii) & (radii > 0.0)).all(axis=(0, 2))
    candidates, log_radii, radii = candidates[valid], log_radii[:, valid], radii[:, valid]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        costs = beam_width_cost(radii[..., 0], radii[..., 1])
    valid = np.isfinite(costs).all(axis=0)
    if not valid.any():
        raise RuntimeError("InfoBAX has no candidates with finite costs for every draw.")
    candidates, log_radii, radii, costs = candidates[valid], log_radii[:, valid], radii[:, valid], costs[:, valid]
    gains = score_queries(
        minima, log_radii, radius_error_scale=error_scale, bin_width_m=MINIMUM_BIN_WIDTH_M,
        seed=fantasy_seed, n_fantasies=N_FANTASIES,
    )
    means = costs.mean(axis=0)
    tied = np.flatnonzero(np.isclose(gains, gains.max(), atol=1e-12, rtol=0.0))
    selected = tied[means[tied].argmin()]
    _, counts = np.unique(np.floor(minima / MINIMUM_BIN_WIDTH_M), axis=0, return_counts=True)
    masses = counts / len(minima)
    return {
        "rocs_m": candidates[selected].tolist(),
        "candidate_count": len(candidates),
        "information_gain_nats": float(gains[selected]),
        "minimizer_entropy_nats": float(-np.sum(masses * np.log(masses))),
        "tied_candidate_count": len(tied),
        "pso_minima_m": minima.tolist(),
        "predicted_radii_m": radii[:, selected].mean(axis=0).tolist(),
        "expected_cost": float(means[selected]),
        "query_log_radius_draws": log_radii[:, selected].tolist(),
        "mask_sha256": bank.mask_sha256,
        "seeds": {"mask": mask_seed, "pso": pso_seed, "fantasy": fantasy_seed},
    }


def _observe(rocs):
    kat = gnn_base_kat.deepcopy()
    kat.ITM.Rc, kat.ETM.Rc = map(float, rocs)
    _, radii, error = trace_nominal_features(kat)
    if error is not None:
        return {"radii_m": None, "cost": None, "error": error}
    return {"radii_m": radii.tolist(), "cost": beam_width_cost(*radii), "error": None}


def _validation(model, rocs, radii):
    model.eval()
    with torch.inference_mode():
        predicted = model(torch.from_numpy(rocs)).numpy()
    errors = predicted - np.log(radii)
    return {
        "log_radius_rmse": np.sqrt(np.mean(errors**2, axis=0)).tolist(),
        "radius_mae_mm": (1e3 * np.mean(np.abs(np.exp(predicted) - radii), axis=0)).tolist(),
    }


def _fine_tune(model, rocs, radii, seed):
    inputs = torch.from_numpy(rocs)
    targets = torch.from_numpy(np.log(radii))
    optimizer = torch.optim.Adam(model.parameters(), lr=FEEDBACK_LEARNING_RATE)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model.train()
        for _ in range(FEEDBACK_EPOCHS):
            optimizer.zero_grad(set_to_none=True)
            loss = mse_loss(model(inputs), targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("Beam feedback loss became nonfinite.")
            loss.backward()
            optimizer.step()
    model.eval()


def _checkpoint(path, digest, round_number, *, round_digest=None):
    model, payload = load_checkpoint(path, "cpu")
    metadata = payload["training_metadata"]
    if (metadata.get("experiment_sha256") != digest or metadata.get("round") != round_number
            or metadata.get("round_input_sha256") != round_digest):
        raise ValueError(f"Checkpoint belongs to a different beam experiment or observation: {path}")
    return model, metadata


def _evaluate_grid(data_dir, base, final, length_m, labeled_rocs):
    rocs, stable, true_radii, true_costs = _load_reference_grid(
        DEFAULT_REFERENCE_GRID, length_m, labeled_rocs,
    )
    arrays = {
        "rocs_m": rocs, "stable_grid": stable, "true_radii_m": true_radii, "true_costs": true_costs,
    }
    metrics = {}
    for name, path in (("base", base), ("final", final)):
        predictor = StencilBeamPredictor(path, device="cpu")
        radii, costs = _predict_costs(predictor, rocs.reshape(-1, 2))
        radii, costs = radii.reshape(true_radii.shape), costs.reshape(true_costs.shape)
        arrays[f"{name}_radii_m"], arrays[f"{name}_costs"] = radii, costs
        metrics[name] = _grid_metrics(rocs, stable, true_radii, true_costs, radii, costs)
    grid_path = data_dir / "grid_predictions.npz"
    with _staged_path(grid_path) as staged:
        np.savez_compressed(staged, **arrays)
    return metrics, grid_path


def _execute(data_dir, model_dir, manifest, rocs, radii, train):
    digest = config_hash(manifest)
    optics = manifest["radius_label_cache"]["feature_config"]
    length_m = optics["cavity_length_m"]
    train_rocs, train_radii = rocs[train], radii[train]
    val_rocs, val_radii = rocs[~train], radii[~train]
    label_costs = beam_width_cost(*train_radii.T)
    index = int(label_costs.argmin())
    initial_best = {"rocs_m": train_rocs[index].tolist(), "cost": float(label_costs[index]), "round": 0}
    best = initial_best
    candidates = _query_bank(initial_best, length_m)
    base_path = model_dir / "round00.pt"
    metadata = {"experiment_sha256": digest, "cavity_length_m": length_m, "round": 0}
    if base_path.exists():
        model, base_metadata = _checkpoint(base_path, digest, 0)
    else:
        print("Fitting the beam-radius MLP with 10% dropout.", flush=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)
            model, training = _fit(rocs, radii, train, epochs=BASE_EPOCHS, seed=SEED,
                                   model_config=BEAM_MODEL_CONFIG)
        validation = _validation(model, val_rocs, val_radii)
        scale = np.maximum(validation["log_radius_rmse"], MIN_RADIUS_ERROR_SCALE)
        base_metadata = {**metadata, **training, "radius_error_scale": scale.tolist(), "validation": validation}
        _write_model(base_path, model, base_metadata)

    rounds_dir = data_dir / "rounds"
    rounds_dir.mkdir(exist_ok=True)
    previous = base_path
    previous_digest = sha256(previous)
    attempted = rocs.copy()
    successes = 0
    for number in range(1, TOTAL_ROUNDS + 1):
        path = rounds_dir / f"round{number:02d}.json"
        checkpoint = model_dir / f"round{number:02d}.pt"
        if path.exists():
            record = _read_record(path)
            if record["round"] != number or record["source_checkpoint_sha256"] != previous_digest:
                raise ValueError(f"Round provenance changed: {path}")
        else:
            if checkpoint.exists():
                raise ValueError(f"Round checkpoint has no saved proposal: {checkpoint}")
            print(f"Round {number:02d}/{TOTAL_ROUNDS}: searching {N_DRAWS} dropout models.", flush=True)
            proposal = _propose(model, candidates, attempted, length_m, base_metadata["radius_error_scale"], number)
            record = {"round": number, "source_checkpoint_sha256": previous_digest, "proposal": proposal}
            _write_record(path, record)

        selected = np.asarray(record["proposal"]["rocs_m"], dtype=np.float64)
        if (selected.shape != (2,) or not ((selected >= LOWER_ROCS_M) & (selected <= UPPER_ROCS_M)).all()
                or not len(_unmeasured(selected.reshape(1, 2), attempted, length_m))):
            raise ValueError(f"Round proposal is outside the available query domain: {path}")
        if "observation" not in record:
            if checkpoint.exists() or "checkpoint_sha256" in record:
                raise ValueError(f"A round with a checkpoint is missing its Finesse observation: {path}")
            print(f"Round {number:02d}: tracing ITM {selected[0]:.3f} m, ETM {selected[1]:.3f} m.", flush=True)
            record["observation"] = _observe(selected)
            _write_record(path, record)
        observation = record["observation"]
        attempted = np.vstack((attempted, selected))
        accepted = observation["error"] is None
        if accepted:
            train_rocs = np.vstack((train_rocs, selected))
            train_radii = np.vstack((train_radii, observation["radii_m"]))
            successes += 1
            if observation["cost"] < best["cost"]:
                best = {"rocs_m": selected.tolist(), "cost": observation["cost"], "round": number}

        round_input = config_hash({
            "source": previous_digest, "proposal": record["proposal"], "observation": observation,
        })
        if checkpoint.exists():
            if "checkpoint_sha256" in record and sha256(checkpoint) != record["checkpoint_sha256"]:
                raise ValueError(f"Completed round checkpoint changed: {checkpoint}")
            model, _ = _checkpoint(checkpoint, digest, number, round_digest=round_input)
        else:
            if "checkpoint_sha256" in record:
                raise FileNotFoundError(f"Completed round checkpoint is missing: {checkpoint}")
            if accepted:
                _fine_tune(model, train_rocs, train_radii, _seed(number, 3))
            _write_model(checkpoint, model, {
                **metadata, "round": number, "round_input_sha256": round_input, "training_designs": len(train_rocs),
            })
        previous, previous_digest = checkpoint, sha256(checkpoint)
        if "checkpoint_sha256" not in record:
            record.update(checkpoint_sha256=previous_digest, best_verified=best, training_designs=len(train_rocs),
                          validation=_validation(model, val_rocs, val_radii))
            _write_record(path, record)
        elif record["best_verified"] != best or record["training_designs"] != len(train_rocs):
            raise ValueError(f"Completed round summary disagrees with saved observations: {path}")
        print(f"Round {number:02d}: Finesse cost {observation['cost']}, best {best['cost']:.8f}.", flush=True)

    if sha256(DEFAULT_REFERENCE_GRID) != manifest["reference_grid_sha256"]:
        raise ValueError("Held-out reference grid changed during the run.")
    grid, grid_path = _evaluate_grid(data_dir, base_path, previous, length_m, attempted)
    summary = {
        "run_number": manifest["run_number"],
        "total_rounds": TOTAL_ROUNDS,
        "completed_rounds": TOTAL_ROUNDS,
        "successful_traces": successes,
        "initial_best": initial_best,
        "best_verified": best,
        "base_checkpoint": str(base_path),
        "base_checkpoint_sha256": sha256(base_path),
        "final_checkpoint": str(previous),
        "final_checkpoint_sha256": previous_digest,
        "grid": grid,
        "reference_grid": manifest["reference_grid"],
        "reference_grid_sha256": manifest["reference_grid_sha256"],
        "grid_predictions": str(grid_path),
    }
    _write_record(data_dir / "summary.json", summary)
    return summary


def run_experiment(*, run_number=1, data_dir=None, model_dir=None, resume=False):
    run_name = f"beam_bax/run{run_number}"
    data_dir = Path(data_dir or STENCIL_DIR / "data" / run_name).expanduser().resolve()
    model_dir = Path(model_dir or STENCIL_DIR / "models" / run_name).expanduser().resolve()
    if data_dir == model_dir or data_dir in model_dir.parents or model_dir in data_dir.parents:
        raise ValueError("Data and model output directories must be separate.")
    if resume:
        if not (data_dir / "manifest.json").is_file() or not model_dir.is_dir():
            raise FileNotFoundError("Resume requires the existing beam BAX manifest and model directory.")
    elif data_dir.exists() or model_dir.exists():
        raise FileExistsError("Beam BAX output directories already exist. Use --resume or another --run-number.")

    rocs, radii, train, provenance = _load_training_cache(DEFAULT_TRAIN_CACHE)
    manifest = _manifest(run_number, model_dir, provenance)
    if not resume:
        data_dir.mkdir(parents=True)
    with (data_dir / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is using {data_dir}.") from exc
        manifest_path = data_dir / "manifest.json"
        if resume:
            if _read_record(manifest_path) != manifest:
                raise ValueError("Beam BAX run settings or input provenance changed.")
        else:
            model_dir.mkdir(parents=True)
            _write_record(manifest_path, manifest)
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            return _execute(data_dir, model_dir, manifest, rocs, radii, train)
        finally:
            torch.set_num_threads(threads)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-number", type=int, default=1, help="Experiment number for the output directories.")
    parser.add_argument("--data-dir", type=Path, help="Override the run data directory.")
    parser.add_argument("--model-dir", type=Path, help="Override the run checkpoint directory.")
    parser.add_argument("--resume", action="store_true", help="Resume using the saved proposal and observation.")
    args = parser.parse_args(argv)
    if args.run_number < 1:
        parser.error("--run-number must be positive.")
    summary = run_experiment(**vars(args))
    print(f"Completed {summary['completed_rounds']} rounds. Best verified cost {summary['best_verified']['cost']:.8f}.")


if __name__ == "__main__":
    main()
