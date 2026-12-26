"""Fixed-budget comparison with the saved five-design, 25% greedy campaign."""

import argparse
import csv
import json
from functools import cache
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import minimize

import run

ROOT = Path(__file__).resolve().parent
GREEDY = ROOT.parent / "runs/initial_sweep/n05_w025"
N_INIT = 5
BUDGET = 70
MEMBERS = 5
WEIGHT = 0.25
SPAN = run.UPPER - run.LOWER


@cache
def baseline_config():
    """Defer local campaign reads until a comparison actually needs them."""
    path = GREEDY / "config.json"
    if not path.is_file() or not (GREEDY / "measurements.csv").is_file():
        raise FileNotFoundError(
            f"Missing greedy baseline in {GREEDY}. See MLP/abbot/README.md for setup."
        )
    return json.loads(path.read_text())


def read_rows(folder):
    with (folder / "measurements.csv").open() as stream:
        return list(csv.DictReader(stream))


def data(rows):
    points = np.array([[float(row[k]) for k in ("itm_roc_m", "etm_roc_m")] for row in rows])
    labels = np.array([[float(row[k]) for k in run.TARGETS] for row in rows])
    return points, labels


def candidates():
    axes = np.linspace(run.LOWER, run.UPPER, run.GRID_SIZE)
    grid = np.stack(np.meshgrid(*axes.T, indexing="ij"), axis=-1).reshape(-1, 2)
    return grid[run.stable(grid)]


def verify(template, score, point):
    start = perf_counter()
    powers, outputs = run.measure(template, point)
    return dict(itm_roc_m=point[0], etm_roc_m=point[1],
                **dict(zip(run.POWER_NAMES, powers)), **dict(zip(run.TARGETS, outputs)),
                **score(point, outputs), trace_seconds=perf_counter() - start)


class Complete(Exception):
    """Stop scipy as soon as the last paid measurement is saved."""


def direct_search(rows, grid, observe):
    points, _ = data(rows)
    costs = {tuple(point): float(row["cost"]) for point, row in zip(points, rows)}
    ordered = sorted(costs, key=costs.get)
    simplex = next(np.array(triple) for triple in combinations(ordered, 3)
                   if np.linalg.matrix_rank(np.diff(triple, axis=0)) == 2)
    rng = np.random.default_rng(baseline_config()["seed"])
    restart = 0
    start = perf_counter()

    def objective(point):
        nonlocal start
        if not run.stable(point):
            return np.inf
        key = tuple(point)
        if key not in costs:
            costs[key] = observe(point, source=f"simplex_{restart}",
                                 acquisition_seconds=perf_counter() - start)
            if len(rows) == BUDGET:
                raise Complete
            start = perf_counter()
        return costs[key]

    while len(rows) < BUDGET:
        try:
            minimize(objective, simplex[0], method="Nelder-Mead",
                     bounds=list(zip(run.LOWER, run.UPPER)),
                     options=dict(initial_simplex=simplex, xatol=.5, fatol=1e-8, maxiter=500))
        except Complete:
            return
        restart += 1
        # Start a fresh local simplex around a stable unmeasured point.
        while True:
            center = grid[rng.integers(len(grid))]
            direction = np.where(center < (run.LOWER + run.UPPER) / 2, 1, -1)
            simplex = np.vstack([center, center + np.diag(.05 * SPAN * direction)])
            if run.stable(simplex).all() and tuple(center) not in costs:
                break


def train_member(net, x, y, epochs):
    """Full-batch Adam. Replay a captured CUDA step for the many small MLP fits."""
    opt = torch.optim.Adam(net.parameters(), lr=run.LEARNING_RATE, capturable=x.is_cuda)
    net.train()

    def step():
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(net(x), y)
        loss.backward()
        opt.step()

    if x.is_cuda and epochs > 5:
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):
                step()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                step()
            for _ in range(epochs - 5):
                graph.replay()
        torch.cuda.current_stream().wait_stream(stream)
    else:
        for _ in range(epochs):
            step()
    net.eval()


def encode(labels):
    delta = labels[:, :4]
    scale = baseline_config()["delta_scale_w"]
    return np.column_stack((np.sign(delta) * np.log1p(abs(delta) / scale), np.log(labels[:, 4:])))


def decode(values):
    delta = values[..., :4]
    return np.concatenate((np.sign(delta) * np.expm1(abs(delta)) * baseline_config()["delta_scale_w"],
                           np.exp(values[..., 4:])), axis=-1)


def ensemble(points, labels, device):
    from abbot.nn import NetEnsembleConstructor

    x = torch.as_tensor(points, dtype=torch.double, device=device)
    y = torch.as_tensor(encode(labels), dtype=torch.double, device=device)
    mean, std = x.mean(0), x.std(0, correction=0)
    constructor = NetEnsembleConstructor(
        lambda d, m: run.make_mlp(), n_members=MEMBERS, featurize=lambda t: (t - mean) / std,
        epochs=run.EPOCHS, warm_epochs=None, refit_epochs=100, train=train_member,
        seed=len(points) - N_INIT, chunk_size=None)
    model = constructor.build(x, y)

    @torch.no_grad()
    def samples(query):
        q = torch.as_tensor(np.atleast_2d(query), dtype=torch.double, device=device)
        values = decode(model.posterior(q).values.cpu().numpy())
        return values[:, 0] if query.ndim == 1 else values

    return model, samples


def info_point(model, points, labels, grid, score):
    from abbot import (BAXPolicy, ContinuousDomain, FunctionGoal, History, OutputSpec,
                       ProblemSpec, Record)

    spec = ProblemSpec(
        domain=[ContinuousDomain(name=name, lower=lo, upper=hi)
                for name, lo, hi in zip(("itm", "etm"), run.LOWER, run.UPPER)],
        outputs=[OutputSpec(name=name, direction="OBSERVE") for name in run.TARGETS])

    def goal(values, coordinates):
        physical = decode(values.detach().cpu().numpy())
        costs = score(coordinates.detach().cpu().numpy(), physical)["cost"]
        return np.flatnonzero(costs <= 1.01 * costs.min()).tolist()

    history = History(records=[
        Record(candidate=torch.from_numpy(x), observation={}, outputs=torch.from_numpy(y))
        for x, y in zip(points, encode(labels))])
    policy = BAXPolicy(FunctionGoal(goal), strategy="InfoBAX",
                       candidates=torch.from_numpy(grid), n_posterior_samples=MEMBERS)
    return policy.suggest(history, spec, model).detach().cpu().numpy().reshape(2)


def search(rows, grid, observe, score, method, device):
    rng = np.random.default_rng(baseline_config()["seed"])
    while len(rows) < BUDGET:
        points, labels = data(rows)
        start = perf_counter()
        model, samples = ensemble(points, labels, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        fit_seconds = perf_counter() - start
        start = perf_counter()
        if method == "info":
            point = info_point(model, points, labels, grid, score)
            source = "infobax"
        else:
            point, _, source = run.propose(grid, points, lambda q: samples(q).mean(0), score, rng)
        draws = samples(point)
        estimate = score(point, draws.mean(0))["cost"]
        spread = score(np.broadcast_to(point, (MEMBERS, 2)), draws)["cost"].std()
        acquisition_seconds = perf_counter() - start
        if len(rows) == N_INIT:
            print(f"Full grid benchmark: fit {fit_seconds:.2f}s, acquisition {acquisition_seconds:.2f}s",
                  flush=True)
        observe(point, source=source, predicted_cost=estimate, cost_std=spread,
                fit_seconds=fit_seconds, acquisition_seconds=acquisition_seconds)
        del model, samples


def recommend(rows, grid, score, template, device, method):
    points, labels = data(rows)
    if method == "greedy":
        predict, _ = run.fit(points, labels, baseline_config()["delta_scale_w"], device, BUDGET - N_INIT)
    else:
        _, samples = ensemble(points, labels, device)

        def predict(query):
            return samples(query).mean(0)

    # Allow the final recommendation to coincide with an already measured design.
    point, estimate, _ = run.propose(grid, np.empty((0, 2)), predict, score, None)
    result = dict(predicted_cost=estimate)
    if method != "greedy":
        result["cost_std"] = score(np.broadcast_to(point, (MEMBERS, 2)), samples(point))["cost"].std()
    result.update(verify(template, score, point))
    return result


def main(method, device, output_dir=None):
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(1)
    template = run.base_kat.deepcopy()
    template.modes(maxtem=0)
    grid = candidates()
    config = baseline_config()
    baseline = read_rows(GREEDY)
    if len(baseline) != BUDGET or config["perturbation_weight"] != WEIGHT:
        raise ValueError("Expected the 70-design greedy baseline at 25% perturbation weight.")
    rows = baseline if method == "greedy" else baseline[:N_INIT]
    score, _ = run.make_objective(data(rows)[1][0], WEIGHT, .5)
    folder = output_dir if output_dir is not None else ROOT / method
    folder.mkdir(parents=True, exist_ok=False)
    run.write_json(folder / "config.json", dict(method=method, initial_source=str(GREEDY),
                   seed=0, budget=BUDGET, initial=N_INIT, perturbation_weight=WEIGHT,
                   device=str(device), candidates=len(grid), members={"direct":0,"greedy":1}.get(method,5)))
    if method != "greedy":
        with (folder / "measurements.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*rows[0], "cost_std"])
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()

            def observe(point, *, source, fit_seconds=0., acquisition_seconds=0., **extra):
                measured = verify(template, score, point)
                best = min(float(rows[-1]["best_so_far"]), measured["cost"])
                row = dict(round=len(rows)+1, source=source, **measured, **extra,
                           fit_seconds=fit_seconds, acquisition_seconds=acquisition_seconds,
                           best_so_far=best)
                writer.writerow(row)
                stream.flush()
                rows.append(row)
                print(method, len(rows), point, measured["cost"], best, flush=True)
                return measured["cost"]

            if method == "direct":
                direct_search(rows, grid, observe)
            else:
                search(rows, grid, observe, score, method, device)
    assert len(rows) == BUDGET
    summary = {"best_verified":min(rows, key=lambda row: float(row["cost"]))}
    run.write_json(folder / "summary.json", summary)
    if method != "direct":
        summary["extra_recommendation"] = recommend(rows, grid, score, template, device, method)
        run.write_json(folder / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["direct", "greedy", "ensemble", "info"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, help="New result directory (defaults to the method name).")
    main(**vars(parser.parse_args()))
