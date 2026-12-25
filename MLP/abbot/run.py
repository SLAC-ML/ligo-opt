"""Grid + Nelder-Mead MeanBAX for the normalized perturbation and beam cost."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import qmc
from torch import nn

from GNN.GNN_utils import kat_manipulation
from MLP.stencil.beam_cost_run import LOWER_ROCS_M, UPPER_ROCS_M
from MLP.stencil.features import trace_nominal_features
from oracles import finesse_sim
from perturbation import calc_perturbed_params, roc_perturbation_percent
from utils.beam_cost import (
    BROWNIAN_REFERENCE_PER_M, DEFAULT_APERTURE_RADIUS_M, RTL_COST_REFERENCE_PPM,
    RTL_COST_WEIGHT, coating_brownian_proxy,
)
from utils.cavity_stability import cavity_g
from utils.detectors import POWER_DETECTOR
from utils.finesse_base import base_kat
from utils.tem00_rtl import tem00_round_trip_loss


DEFAULT_RUN_DIR = Path(__file__).resolve().parent / "runs" / "run2"
REFERENCE = np.array([-1934., 2245.])
LOWER = np.array(LOWER_ROCS_M)
UPPER = np.array(UPPER_ROCS_M)
INITIAL_DESIGNS = 30
TOTAL_ROUNDS = 70
GRID_SIZE = 500
EPOCHS = 1000
LEARNING_RATE = 0.001
PERTURBATION_WEIGHT = 0.5
STABILITY_MARGIN = 0.01
MIN_DISTANCE = 1e-3
DIRECTIONS = ("itm_plus", "itm_minus", "etm_plus", "etm_minus")
TARGETS = tuple(f"delta_p_{name}_w" for name in DIRECTIONS) + ("w_itm_m", "w_etm_m")
POWER_NAMES = ("p_nominal_w",) + tuple(f"p_{name}_w" for name in DIRECTIONS)


def simulate(template, itm, etm, q=None):
    model = kat_manipulation(float(itm), float(etm), template, nominal_q_value=q)
    names, powers, q_names, qs = finesse_sim(model)
    return float(powers[names.index(POWER_DETECTOR)]), qs[q_names.index("q_ITM_p1_i")]


def measure(template, rocs):
    """Return five raw powers and six physical labels in the same direction order."""
    itm, etm = rocs
    nominal = kat_manipulation(float(itm), float(etm), template, include_aperture_maps=False)
    _, radii, error = trace_nominal_features(nominal)
    if error:
        raise RuntimeError(f"Beam trace failed at {rocs}: {error}")
    p0, q0 = simulate(template, itm, etm)
    if not np.isfinite(p0) or p0 <= 0 or not np.isfinite(q0) or q0 == 0:
        raise RuntimeError(f"Invalid nominal power or beam parameter at {rocs}")
    itm_steps, etm_steps, _ = calc_perturbed_params(itm, etm)
    perturbed = [(r, etm) for r in itm_steps] + [(itm, r) for r in etm_steps]
    powers = np.array([p0] + [simulate(template, i, e, q0)[0] for i, e in perturbed])
    if not np.isfinite(powers).all():
        raise RuntimeError(f"Nonfinite powers at {rocs}")
    return powers, np.r_[p0 - powers[1:], radii]


def components(rocs, outputs):
    """Compute unweighted terms for a design or a batch of designs."""
    steps = roc_perturbation_percent * np.abs(rocs)
    differences = np.abs(outputs[..., :4]).reshape(*steps.shape, 2)
    perturbation = (differences.sum(axis=-1) / steps).sum(axis=-1)
    itm, etm = outputs[..., 4], outputs[..., 5]
    brownian = coating_brownian_proxy(itm, etm) / BROWNIAN_REFERENCE_PER_M
    aperture = DEFAULT_APERTURE_RADIUS_M
    internal, _ = tem00_round_trip_loss(itm, etm, aperture, aperture)
    return perturbation, brownian, internal * 1e6 / RTL_COST_REFERENCE_PPM


def make_objective(reference_outputs, perturbation_weight, rtl_weight):
    """Use identical normalization for measured labels and decoded MLP predictions."""
    p_ref, b_ref, r_ref = components(REFERENCE, reference_outputs)
    beam_ref = (1 - rtl_weight) * b_ref + rtl_weight * r_ref
    if not np.isfinite([p_ref, beam_ref]).all() or min(p_ref, beam_ref) <= 0:
        raise ValueError("Expected positive finite nominal reference costs.")

    def score(rocs, outputs):
        perturbation, brownian, rtl = components(rocs, outputs)
        p = perturbation_weight * perturbation / p_ref
        b = (1 - perturbation_weight) * (1 - rtl_weight) * brownian / beam_ref
        r = (1 - perturbation_weight) * rtl_weight * rtl / beam_ref
        return dict(perturbation_cost=perturbation, brownian_cost=brownian, rtl_cost=rtl,
                    perturbation_contribution=p, brownian_contribution=b, rtl_contribution=r,
                    cost=p + b + r)

    return score, dict(perturbation_reference=p_ref, beam_reference=beam_ref)


def make_mlp():
    return nn.Sequential(
        nn.Linear(2, 64), nn.SiLU(),
        nn.Linear(64, 64), nn.SiLU(),
        nn.Linear(64, len(TARGETS)),
    )


def fit(rocs, labels, scale, device, seed):
    """Fit a fresh network. Only the four signed differences and two radii enter Y."""
    torch.manual_seed(seed)
    model = make_mlp().to(device)
    delta = labels[:, :4]
    signed_logs = np.sign(delta) * np.log1p(np.abs(delta) / scale)
    targets = np.column_stack((signed_logs, np.log(labels[:, 4:])))
    xm, xs = rocs.mean(0), rocs.std(0)
    ym, ys = targets.mean(0), targets.std(0)
    xs[xs == 0] = 1
    ys[ys == 0] = 1

    def inputs(points):
        return torch.as_tensor((points - xm) / xs, dtype=torch.float32, device=device)

    x = inputs(rocs)
    y = torch.as_tensor((targets - ym) / ys, dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    for _ in range(EPOCHS):
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()

    @torch.no_grad()
    def predict(points):
        values = model(inputs(points)).cpu().numpy() * ys + ym
        delta = values[..., :4]
        with np.errstate(over="ignore"):
            differences = np.sign(delta) * np.expm1(np.abs(delta)) * scale
            return np.concatenate((differences, np.exp(values[..., 4:])), axis=-1)

    return predict, loss.item()


def stable(points):
    g = cavity_g(points[..., 0], points[..., 1])
    return (g > STABILITY_MARGIN) & (g < 1 - STABILITY_MARGIN)


def initial_points(count, seed):
    sampler = qmc.LatinHypercube(d=2, seed=seed)
    points = [REFERENCE]
    while len(points) < count:
        batch = qmc.scale(sampler.random(count - len(points)), LOWER, UPPER)
        points.extend(batch[stable(batch)])
    return np.asarray(points)


def propose(grid, measured, predict, score, rng):
    def predicted_cost(points):
        outputs = predict(points)
        valid = np.isfinite(outputs).all(axis=-1) & (outputs[..., 4:] > 0).all(axis=-1)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            costs = score(points, outputs)["cost"]
        return np.where(valid & np.isfinite(costs), costs, np.inf)

    def local_cost(point):
        return float(predicted_cost(point)) if stable(point) else np.inf

    def duplicate(point):
        return np.any(np.linalg.norm((measured - point) / (UPPER - LOWER), axis=1) < MIN_DISTANCE)

    costs = np.concatenate([predicted_cost(grid[i:i + 8192]) for i in range(0, len(grid), 8192)])
    best = costs.argmin()
    if not np.isfinite(costs[best]):
        raise RuntimeError("No finite grid predictions.")
    result = minimize(local_cost, grid[best], method="Nelder-Mead", bounds=list(zip(LOWER, UPPER)),
                      options={"xatol": 0.1, "fatol": 1e-10})
    point = result.x if result.fun <= costs[best] else grid[best]
    if duplicate(point):
        for index in rng.permutation(len(grid)):
            if np.isfinite(costs[index]) and not duplicate(grid[index]):
                return grid[index], float(costs[index]), "random"
        raise RuntimeError("No unmeasured stable grid candidates remain.")
    return point, local_cost(point), "meanbax"


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_initial(run_dir, points):
    """Read only the initial physical observations and verify their design order."""
    with (Path(run_dir) / "measurements.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        rows = [next(reader, None) for _ in points]
    if any(row is None or row["source"] != "initial" for row in rows):
        raise ValueError("Expected a complete initial sample.")
    coords = np.array([[float(row["itm_roc_m"]), float(row["etm_roc_m"])] for row in rows])
    if not np.array_equal(coords, points):
        raise ValueError("Initial geometries differ from the requested seed and bounds.")
    powers = np.array([[float(row[key]) for key in POWER_NAMES] for row in rows])
    labels = np.array([[float(row[key]) for key in TARGETS] for row in rows])
    if (not np.isfinite(powers).all() or not np.isfinite(labels).all()
            or np.any(powers[:, 0] <= 0) or np.any(labels[:, 4:] <= 0)
            or not np.allclose(powers[:, :1] - powers[:, 1:], labels[:, :4])):
        raise ValueError("Invalid initial powers, differences or radii.")
    return list(zip(powers, labels))


def run_campaign(run_dir, *, rounds=TOTAL_ROUNDS, device="auto", seed=0, initial_run=None,
                 perturbation_weight=PERTURBATION_WEIGHT, rtl_weight=RTL_COST_WEIGHT,
                 initial_designs=INITIAL_DESIGNS):
    """Rounds include the nominal reference and all other initial designs."""
    if not 2 <= initial_designs <= rounds or seed < 0:
        raise ValueError("Require 2 <= initial designs <= total rounds and a nonnegative seed.")
    if not (0 <= perturbation_weight <= 1 and 0 <= rtl_weight <= 1):
        raise ValueError("Both weights must be between zero and one.")
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if torch.device(device).type == "cpu":
        torch.set_num_threads(1)
    torch.empty(0, device=device)
    template = base_kat.deepcopy()
    template.modes(maxtem=0)
    if initial_run:
        source_config = json.loads((Path(initial_run) / "config.json").read_text())
        if initial_designs > source_config["initial_designs"]:
            raise ValueError("Requested more initial designs than the source run contains.")
        # Preserve the source Latin hypercube when taking a nested subset.
        sample_size = source_config.get("sampling_size", source_config["initial_designs"])
    else:
        sample_size = initial_designs
    initial = initial_points(sample_size, seed)[:initial_designs]
    cached = load_initial(initial_run, initial) if initial_run else []
    rng = np.random.default_rng(seed)
    axes = np.linspace(LOWER, UPPER, GRID_SIZE)
    grid = np.stack(np.meshgrid(*axes.T, indexing="ij"), axis=-1).reshape(-1, 2)
    grid = grid[stable(grid)]
    run_dir = Path(run_dir)
    config = dict(method="MeanBAX", rounds=rounds, initial_designs=len(initial), seed=seed,
                  device=str(device), grid_size=GRID_SIZE, candidate_count=len(grid),
                  lower=LOWER.tolist(), upper=UPPER.tolist(), stability_margin=STABILITY_MARGIN,
                  min_distance=MIN_DISTANCE, epochs=EPOCHS, learning_rate=LEARNING_RATE,
                  architecture=[2, 64, 64, 6], targets=TARGETS, reference_rocs=REFERENCE.tolist(),
                  perturbation_weight=perturbation_weight, rtl_weight=rtl_weight,
                  perturbation_fraction=roc_perturbation_percent, maxtem=0,
                  aperture_radius_m=DEFAULT_APERTURE_RADIUS_M)
    if initial_run:
        config["sampling_size"] = sample_size
        for key in ("perturbation_fraction", "maxtem", "aperture_radius_m", "seed"):
            if source_config[key] != config[key]:
                raise ValueError(f"Incompatible initial run setting: {key}")
        config["initial_run"] = str(initial_run)
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "config.json", config)
    rocs = np.empty((rounds, 2))
    labels = np.empty((rounds, len(TARGETS)))
    best = None
    summary = {}
    with (run_dir / "measurements.csv").open("w", newline="") as stream:
        for index in range(rounds):
            predicted = loss = None
            fit_seconds = acquisition_seconds = 0.
            if index < len(initial):
                point = initial[index]
                source = "initial"
            else:
                start = perf_counter()
                predict, loss = fit(rocs[:index], labels[:index], scale, device, seed + index - len(initial))
                fit_seconds = perf_counter() - start
                start = perf_counter()
                point, predicted, source = propose(grid, rocs[:index], predict, score, rng)
                acquisition_seconds = perf_counter() - start

            if index < len(cached):
                powers, outputs = cached[index]
                trace_seconds = 0.0
            else:
                start = perf_counter()
                powers, outputs = measure(template, point)
                trace_seconds = perf_counter() - start
            rocs[index], labels[index] = point, outputs
            if index == 0:
                score, references = make_objective(outputs, perturbation_weight, rtl_weight)
                config.update(references)
                write_json(run_dir / "config.json", config)
            if index + 1 == len(initial):
                differences = np.abs(labels[:len(initial), :4])
                scale = max(float(np.median(differences)), 1e-12)
                config["delta_scale_w"] = scale
                write_json(run_dir / "config.json", config)

            row = dict(round=index + 1, source=source, itm_roc_m=point[0], etm_roc_m=point[1],
                       **dict(zip(POWER_NAMES, powers)), **dict(zip(TARGETS, outputs)),
                       **score(point, outputs), predicted_cost=predicted, train_mse=loss,
                       fit_seconds=fit_seconds, acquisition_seconds=acquisition_seconds,
                       trace_seconds=trace_seconds)
            if best is None or row["cost"] < best["cost"]:
                best = row
            row["best_so_far"] = best["cost"]
            if index == 0:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            if index + 1 == len(initial):
                summary["best_initial"] = best
            summary.update(requested_rounds=rounds, successful_rounds=index + 1, best_verified=best)
            write_json(run_dir / "summary.json", summary)
            print(f"{index + 1}/{rounds} {source} {point} cost={row['cost']:.8g} "
                  f"best={best['cost']:.8g}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--initial-run", type=Path, help="Reuse and rescore the initial designs from this run.")
    parser.add_argument("--initial-designs", type=int, default=INITIAL_DESIGNS,
                        help="Number of initial designs, including the nominal reference.")
    parser.add_argument("--rounds", type=int, default=TOTAL_ROUNDS, help="Total designs including initialization.")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:N")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--perturbation-weight", type=float, default=PERTURBATION_WEIGHT)
    parser.add_argument("--rtl-weight", type=float, default=RTL_COST_WEIGHT)
    run_campaign(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
