"""Build beam-radius BAX findings from the saved feedback and grid artifacts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.stats import spearmanr

from utils.beam_cost import beam_width_cost
from utils.cavity_stability import cavity_g
from .build_stencil_beam_cost_report import objective_settings, symmetric_reference
from .render_findings import render, resolve_pandoc


REPORT_DIR = Path(__file__).resolve().parent
REPO_ROOT = REPORT_DIR.parents[1]


def _read_run(data_dir, run_number):
    summary_path = data_dir / "summary.json"
    grid_path = data_dir / "grid_predictions.npz"
    summary = json.loads(summary_path.read_text())
    total = summary["total_rounds"]
    if summary["run_number"] != run_number or total < 1 or summary["completed_rounds"] != total:
        raise ValueError("Expected a completed beam BAX run matching the requested run number.")
    round_paths = [data_dir / "rounds" / f"round{number:02d}.json" for number in range(1, total + 1)]
    rounds = [json.loads(path.read_text()) for path in round_paths]
    if any(record["round"] != number for number, record in enumerate(rounds, 1)):
        raise ValueError("Saved beam BAX rounds are out of sequence.")
    if (sum(record["observation"]["cost"] is not None for record in rounds) != summary["successful_traces"]
            or rounds[-1]["best_verified"] != summary["best_verified"]):
        raise ValueError("Completed feedback records disagree with the saved beam BAX summary.")
    with np.load(grid_path, allow_pickle=False) as grid:
        arrays = {key: grid[key] for key in (
            "rocs_m", "stable_grid", "true_costs", "base_costs", "final_costs",
            "true_radii_m", "base_radii_m", "final_radii_m",
        )}
    provenance = {str(path): sha256(path.read_bytes()).hexdigest()
                  for path in (summary_path, grid_path, *round_paths)}
    return summary, rounds, arrays, provenance


def _ranking(stable, truth, prediction):
    reference = truth[stable]
    predicted = prediction[stable]
    finite = np.isfinite(predicted)
    if not np.isfinite(reference).all() or not finite.any():
        raise ValueError("Held-out grid requires finite reference costs and at least one valid prediction.")
    near = reference <= 1.05 * reference.min()
    k = int(near.sum())
    order = np.argsort(np.where(finite, predicted, np.inf))[:min(k, int(finite.sum()))]
    rho = spearmanr(reference[finite], predicted[finite]).statistic if finite.sum() >= 2 else np.nan
    return {
        "rank_correlation": float(rho) if np.isfinite(rho) else None,
        "median_cost_error": float(np.median(np.abs(reference[finite] - predicted[finite]))),
        "near_count": k,
        "near_overlap": int(near[order].sum()),
    }


def _analytic_radii(rocs, length, wavelength):
    """Evaluate the notebook's nominal Gaussian beam formula at saved ROCs."""
    itm, etm = np.moveaxis(rocs, -1, 0)
    g_itm, g_etm = 1 + length / itm, 1 - length / etm
    margin = 1 - g_itm * g_etm
    if np.any(margin <= 0) or np.any(g_itm * g_etm <= 0):
        raise ValueError("Analytic beam radii require strictly stable nominal geometry.")
    factor = wavelength * length / np.pi
    squared = factor * np.sqrt(np.stack((g_etm / g_itm, g_itm / g_etm), axis=-1) / margin[..., None])
    return np.sqrt(squared)


def _acquisition_diagnostics(manifest, rounds, arrays, pilot):
    optics = manifest["radius_label_cache"]["feature_config"]
    length, wavelength = optics["cavity_length_m"], optics["wavelength_m"]
    settings = objective_settings(manifest)
    analytic_rocs, _, analytic_cost = symmetric_reference({"training": optics, "pso": manifest["pso"]}, settings)
    stable = arrays["stable_grid"]
    np.testing.assert_allclose(
        _analytic_radii(arrays["rocs_m"][stable], length, wavelength), arrays["true_radii_m"][stable],
        rtol=1e-9, atol=1e-12,
    )

    proposals = [record["proposal"] for record in rounds]
    queries = np.asarray([record["rocs_m"] for record in proposals])
    minima = np.asarray([record["pso_minima_m"] for record in proposals])
    g = cavity_g(*queries.T, length_m=length)
    minima_radii = _analytic_radii(minima, length, wavelength)
    sampled_costs = beam_width_cost(*np.moveaxis(minima_radii, -1, 0), **settings)
    low_cost_threshold = 0.55
    successful = [record for record in rounds if record["observation"]["cost"] is not None]
    best_query = min(successful, key=lambda record: record["observation"]["cost"], default=None)
    observed_costs = [record["observation"]["cost"] for record in successful]
    true_minimum = np.unravel_index(np.where(stable, arrays["true_costs"], np.inf).argmin(), stable.shape)
    pilot_matches = (pilot and pilot["objective"] == manifest["objective"]
                     and pilot["training"]["cavity_length_m"] == length
                     and pilot["training"]["wavelength_m"] == wavelength)
    pilot_cost = pilot["pso"]["finesse_cost"] if pilot_matches else None
    return {
        "analytic_cost": float(analytic_cost),
        "pilot_cost": pilot_cost,
        "best_query": {"round": best_query["round"], "cost": best_query["observation"]["cost"],
                       "rocs_m": best_query["proposal"]["rocs_m"]} if best_query else None,
        "median_observed_cost": float(np.median(observed_costs)) if observed_costs else None,
        "min_expected_query_cost": min(record["expected_cost"] for record in proposals),
        "median_query_g": float(np.median(g)),
        "queries_above_g_095": int(np.count_nonzero(g > .95)),
        "closest_query_to_analytic_m": float(np.linalg.norm(queries - analytic_rocs, axis=1).min()),
        "median_query_distance_to_nearest_draw_minimum_m": float(np.median(
            np.linalg.norm(queries[:, None, :] - minima, axis=-1).min(axis=1),
        )),
        "rounds_with_acquisition_tie": sum(record["tied_candidate_count"] > 1 for record in proposals),
        "first_entropy": proposals[0]["minimizer_entropy_nats"],
        "last_entropy": proposals[-1]["minimizer_entropy_nats"],
        "minimum_draw_count": minima.shape[1],
        "sampled_minimum_cost_threshold": low_cost_threshold,
        "sampled_minima_below_threshold": np.count_nonzero(sampled_costs < low_cost_threshold, axis=1).tolist(),
        "true_minimum_radius_pairs_mm": {
            name: (1e3 * arrays[f"{name}_radii_m"][true_minimum]).tolist() for name in ("true", "base", "final")
        },
        "true_minimum_cost_estimates": {
            name: float(arrays[f"{name}_costs"][true_minimum]) for name in ("true", "base", "final")
        },
    }


def _plot_progress(path, summary, rounds, grid_minimum, diagnostics):
    numbers = np.arange(1, len(rounds) + 1)
    observed = np.array([record["observation"]["cost"] for record in rounds], dtype=float)
    best = [summary["initial_best"]["cost"], *(record["best_verified"]["cost"] for record in rounds)]
    proposals = [record["proposal"] for record in rounds]
    figure, (upper, middle, lower) = plt.subplots(3, 1, sharex=True, figsize=(9.5, 8.3), layout="constrained")
    traced = np.isfinite(observed)
    upper.scatter(numbers[traced], observed[traced], s=24, color="#1d7198", alpha=.7, label="Successful Finesse trace")
    upper.step(np.arange(len(best)), best, where="post", color="#bd314e", lw=1.8, label="Best verified cost")
    upper.axhline(grid_minimum, linestyle="--", color="#526479", lw=1, label="Notebook grid minimum")
    upper.set(ylabel="Beam cost", title="Verified cost over feedback rounds")
    finite_costs = np.concatenate((observed[traced], best, [grid_minimum]))
    if finite_costs.max() > 20 * finite_costs.min():
        upper.set_yscale("log")
    upper.legend(frameon=False, fontsize=9)
    middle.plot(numbers, [row["minimizer_entropy_nats"] for row in proposals],
                color="#1d7198", lw=1.5, label="Minimizer entropy")
    middle.plot(numbers, [row["information_gain_nats"] for row in proposals],
                color="#bd314e", lw=1.5, label="Selected query information gain")
    middle.set(ylabel="Nats", title="Acquisition and minimizer uncertainty")
    middle.legend(frameon=False, fontsize=9)
    threshold = diagnostics["sampled_minimum_cost_threshold"]
    lower.plot(numbers, diagnostics["sampled_minima_below_threshold"], color="#1d7198", marker=".", lw=1.5)
    lower.set(xlabel="Feedback round", ylabel="Draw count", xlim=(0, len(rounds) + .5),
              ylim=(0, diagnostics["minimum_draw_count"] + 2),
              title=f"Sampled PSO minima with analytic cost below {threshold:.2f}")
    lower.xaxis.set_major_locator(MaxNLocator(integer=True))
    for panel in (upper, middle, lower):
        panel.grid(alpha=.2)
    figure.savefig(path, dpi=170)
    plt.close(figure)


def _plot_locations(path, summary, rounds, arrays):
    rocs, stable, true_costs = (arrays[key] for key in ("rocs_m", "stable_grid", "true_costs"))
    truth = np.ma.masked_where(~stable, true_costs)
    minimum = float(truth.min())
    proposals = np.array([row["proposal"]["rocs_m"] for row in rounds])
    traced = np.array([row["observation"]["cost"] is not None for row in rounds])
    first_minima, last_minima = (np.asarray(rounds[index]["proposal"]["pso_minima_m"]) for index in (0, -1))
    initial = summary["initial_best"]["rocs_m"]
    final = summary["best_verified"]["rocs_m"]
    focus = np.vstack([rocs[stable & (true_costs <= 1.05 * minimum)], initial, final])
    spacing = np.array([np.abs(np.diff(rocs[:, 0, 0])).max(), np.abs(np.diff(rocs[0, :, 1])).max()])
    lower, upper = focus.min(axis=0) - 1.5 * spacing, focus.max(axis=0) + 1.5 * spacing
    cmap = plt.get_cmap("viridis").with_extremes(bad="#edf0f5")
    figure, panels = plt.subplots(1, 2, figsize=(10.4, 4.9), layout="constrained")
    for pane, title, norm in zip(panels, ("Full grid", "Low-cost region"),
                                 (LogNorm(vmin=minimum, vmax=truth.max()),
                                  Normalize(vmin=minimum, vmax=minimum * 1.3))):
        mesh = pane.pcolormesh(*np.moveaxis(rocs, -1, 0), truth, norm=norm, cmap=cmap, shading="auto")
        pane.scatter(*first_minima.T, s=19, marker="+", color="#fca311", alpha=.75, label="Round 1 minima")
        pane.scatter(*last_minima.T, s=19, marker="x", color="#65e7ff", alpha=.8, label="Last round minima")
        pane.scatter(*proposals[traced].T, s=23, facecolors="white", edgecolors="#234166", lw=.8,
                     label="Successful trace", zorder=3)
        if not traced.all():
            pane.scatter(*proposals[~traced].T, s=23, marker="v", color="#ff8883",
                         label="Failed trace", zorder=3)
        pane.scatter(*initial, s=49, marker="D", facecolors="none", edgecolors="white",
                     linewidths=1.3, label="Initial verified best", zorder=4)
        pane.scatter(*final, s=96, marker="*", color="#ff557c", edgecolors="white", linewidths=.6,
                     label="Final verified best", zorder=5)
        pane.set(title=title, xlabel="ITM ROC (m)", ylabel="ETM ROC (m)")
        figure.colorbar(mesh, ax=pane, fraction=.05, pad=.025,
                        extend="max" if pane is panels[1] else "neither",
                        label="Notebook beam cost")
    panels[1].set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
    panels[1].xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    figure.savefig(path, dpi=170)
    plt.close(figure)


def _plot_basin(path, arrays):
    truth = arrays["true_costs"]
    near = arrays["stable_grid"] & (truth <= 1.05 * truth[arrays["stable_grid"]].min())
    order = np.argsort(truth[near])
    ranks = np.arange(1, len(order) + 1)
    figure, axis = plt.subplots(figsize=(8.5, 4.2), layout="constrained")
    for name, label, color in (("true", "Finesse reference", "#2d4358"),
                               ("base", "Base MLP", "#1d7198"),
                               ("final", "Final MLP", "#bd314e")):
        axis.plot(ranks, arrays[f"{name}_costs"][near][order], marker="o", lw=1.2, color=color, label=label)
    axis.set(yscale="log", xlabel="Rank by reference cost within the low-cost basin",
             ylabel="Beam cost (log scale)", title="Costs at the lowest-cost reference grid points")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.legend(frameon=False)
    axis.grid(alpha=.2)
    figure.savefig(path, dpi=170)
    plt.close(figure)


def _findings(summary, ranking, diagnostics, figure_path):
    total = summary["total_rounds"]
    start, best = summary["initial_best"], summary["best_verified"]
    base, final = (summary["grid"][stage] for stage in ("base", "final"))
    reference = base["reference_minimum"]["cost"]
    delta = 100 * (start["cost"] - best["cost"]) / start["cost"]
    near_key = "within_5_percent_of_reference_minimum"

    def number(value):
        return f"{value:.6g}" if value is not None else "—"

    rows = []
    for scope, label in (("all_stable", "All stable points"), (near_key, "Within 5% of the reference minimum")):
        for mirror_index, mirror in enumerate(("ITM", "ETM")):
            values = [grid[scope]["radius_mae_mm"] for grid in (base, final)]
            rows.append((f"{label} · {mirror} radius MAE (mm)",
                         *(number(value[mirror_index] if value is not None else None) for value in values)))
        rows.append((f"{label} · cost MAE", *(number(grid[scope]["cost_mae"]) for grid in (base, final))))
    rows.extend([
        ("All stable points · median absolute cost error",
         *(number(ranking[stage]["median_cost_error"]) for stage in ("base", "final"))),
        ("All stable points · Spearman rank correlation",
         *(number(ranking[stage]["rank_correlation"]) for stage in ("base", "final"))),
        ("Lowest predicted points shared with the reference basin",
         *(f"{ranking[stage]['near_overlap']} / {ranking[stage]['near_count']}" for stage in ("base", "final"))),
        ("Reference cost at surrogate grid minimum",
         *(number(grid["surrogate_grid_minimum"]["reference_cost"]) for grid in (base, final))),
    ])
    table = "\n".join("| " + " | ".join(row) + " |" for row in rows)
    incumbent_source = f"feedback round {best['round']}" if best["round"] else "initial training cache"
    observed = diagnostics["best_query"]
    query_result = (f"The lowest new cost was **{observed['cost']:.4f}** in round {observed['round']}. "
                    f"The median new cost was **{diagnostics['median_observed_cost']:,.0f}**."
                    if observed else "The feedback attempts produced zero successful observations.")
    best_query_row = (f"| Best new Finesse trace (round {observed['round']}) | {observed['rocs_m'][0]:.3f} | "
                      f"{observed['rocs_m'][1]:.3f} | {observed['cost']:.8g} |\n" if observed else "")
    pilot_cost = diagnostics["pilot_cost"]
    pilot_text = (f"The earlier one-shot PSO pilot verified **{pilot_cost:.6f}**. "
                  "It used a different fit and query budget. " if pilot_cost is not None else "")
    minimum_counts = diagnostics["sampled_minima_below_threshold"]
    radii = diagnostics["true_minimum_radius_pairs_mm"]
    scores = diagnostics["true_minimum_cost_estimates"]
    tie_count = diagnostics["rounds_with_acquisition_tie"]
    tie_text = f"The cost tie-break applied in {tie_count} of {total} rounds."
    return f"""# Stencil beam-radius BAX run {summary['run_number']}

Finesse returned both radii on **{summary['successful_traces']} of {total}**
attempts. The best verified cost was **{best['cost']:.6f}**, a
**{delta:.2f}%** improvement from the starting incumbent. The best geometry came
from the {incumbent_source}. {query_result}

{pilot_text}The continuous analytic reference is **{diagnostics['analytic_cost']:.6f}**.

## Feedback and acquisition

| Geometry | ITM ROC (m) | ETM ROC (m) | Cost |
| --- | ---: | ---: | ---: |
| Initial verified best | {start['rocs_m'][0]:.3f} | {start['rocs_m'][1]:.3f} | {start['cost']:.8g} |
| Final verified best | {best['rocs_m'][0]:.3f} | {best['rocs_m'][1]:.3f} | {best['cost']:.8g} |
{best_query_row}| Notebook grid minimum | {base['reference_minimum']['rocs_m'][0]:.3f} | {base['reference_minimum']['rocs_m'][1]:.3f} | {reference:.8g} |

The runner ranked measurement candidates by expected information gain about
the PSO minimum. Predicted cost served as a tie-break. {tie_text}
Even the selected query with the lowest dropout-mean predicted cost was above
**{diagnostics['min_expected_query_cost']:,.0f}** in beam-cost units.

![Finesse costs, acquisition uncertainty, and analytic quality of sampled PSO minima by round]({figure_path}/feedback_progress.png)

**{diagnostics['queries_above_g_095']} of {total}** queries were at cavity
stability product g > 0.95, with the stability boundary at g = 1.
The median queried g was **{diagnostics['median_query_g']:.5f}**.
The closest query to the continuous reference was
**{diagnostics['closest_query_to_analytic_m']:.0f} m** away in the two ROC
coordinates. A typical query was
**{diagnostics['median_query_distance_to_nearest_draw_minimum_m']:.0f} m**
from the nearest PSO minimum in its own round.

![Finesse queries and sampled PSO minima on the held-out notebook cost map]({figure_path}/query_locations.png)

The initial model already produced PSO minima near the useful region.
The notebook's analytic beam formula scored **{minimum_counts[0]} of {diagnostics['minimum_draw_count']}**
round-one minima below **{diagnostics['sampled_minimum_cost_threshold']:.2f}**.
That fell to **{minimum_counts[-1]} of {diagnostics['minimum_draw_count']}** by the last
acquisition. These are analytic evaluations of saved ROC pairs. The sampled
minimizer entropy went from **{diagnostics['first_entropy']:.3f}** to
**{diagnostics['last_entropy']:.3f} nats** across those acquisitions, which used
fresh dropout masks each round.

## Held-out grid before and after feedback

| Metric | Base checkpoint | Round {total} checkpoint |
| --- | ---: | ---: |
{table}

![Base, final, and reference costs near the notebook grid minimum]({figure_path}/basin_costs.png)

At the true notebook grid minimum, the final MLP predicted
**{radii['final'][0]:.2f}/{radii['final'][1]:.2f} mm** radii (ITM/ETM)
against the reference **{radii['true'][0]:.2f}/{radii['true'][1]:.2f} mm**.
That raised its predicted beam cost at the same geometry from
**{scores['base']:.4g}** at round zero to **{scores['final']:.4g}** at round {total}.
The reference cost was **{scores['true']:.6f}**. The exaggerated radii raised
the clipping loss in the low-cost interior.

The notebook grid is discrete. A continuously selected design can have lower
cost than its best grid point. Large loss penalties near the stability
boundary can dominate the mean cost error, so the table also shows median
error and accuracy in the low-cost basin. The results describe this run's
combination of dropout model, acquisition, and replay schedule.

## Saved evidence

[Run summary, round records, and source hashes]({figure_path}/evidence.json)
"""


def build_report(run_number=1, data_dir=None, output_dir=None):
    data_dir = (Path(data_dir) if data_dir is not None
                else REPO_ROOT / "MLP/stencil/data/beam_bax" / f"run{run_number}").resolve()
    output_dir = (Path(output_dir) if output_dir is not None else REPORT_DIR).resolve()
    summary, rounds, arrays, provenance = _read_run(data_dir, run_number)
    ranking = {stage: _ranking(arrays["stable_grid"], arrays["true_costs"], arrays[f"{stage}_costs"])
               for stage in ("base", "final")}
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    provenance[str(manifest_path)] = sha256(manifest_path.read_bytes()).hexdigest()
    pilot_path = REPO_ROOT / "MLP/stencil/data/beam_cost/summary.json"
    pilot = json.loads(pilot_path.read_text()) if pilot_path.is_file() else None
    if pilot is not None:
        provenance[str(pilot_path)] = sha256(pilot_path.read_bytes()).hexdigest()
    diagnostics = _acquisition_diagnostics(manifest, rounds, arrays, pilot)
    name = f"STENCIL_BEAM_BAX_RUN{run_number}_FINDINGS"
    markdown = output_dir / f"{name}.md"
    html = output_dir / f"{name}.html"
    files = output_dir / "outputs" / f"stencil_beam_bax_run{run_number}_report"
    if any(path.exists() or path.is_symlink() for path in (markdown, html, files)):
        raise FileExistsError("Beam BAX report output exists. Choose a fresh --output-dir.")
    pandoc = resolve_pandoc()
    files.mkdir(parents=True, exist_ok=False)
    grid_minimum = summary["grid"]["base"]["reference_minimum"]["cost"]
    _plot_progress(files / "feedback_progress.png", summary, rounds, grid_minimum, diagnostics)
    _plot_locations(files / "query_locations.png", summary, rounds, arrays)
    _plot_basin(files / "basin_costs.png", arrays)
    (files / "evidence.json").write_text(json.dumps({
        "summary": summary, "ranking": ranking, "diagnostics": diagnostics,
        "rounds": rounds, "source_sha256": provenance,
    }, indent=2, allow_nan=False) + "\n")
    with markdown.open("x") as stream:
        stream.write(_findings(summary, ranking, diagnostics, files.relative_to(output_dir).as_posix()))
    render(markdown, html, template=REPORT_DIR / "RUN3_FINDINGS.html", pandoc=pandoc)
    return markdown, html


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-number", type=int, default=1)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.run_number < 1:
        parser.error("--run-number must be positive.")
    build_report(args.run_number, args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
