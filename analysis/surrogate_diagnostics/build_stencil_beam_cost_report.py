"""Build the beam-cost findings from saved run artifacts."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr

from analysis.surrogate_diagnostics.render_findings import render
from utils.beam_cost import beam_width_cost, coating_brownian_proxy, weighted_cost_terms
from utils.cavity_stability import stable_stencil_mask
from utils.tem00_rtl import tem00_round_trip_loss


REPORT_DIR = Path(__file__).resolve().parent
ROOT = REPORT_DIR.parents[1]
RUN_DATA = ROOT / "MLP/stencil/data/beam_cost"
TRAIN_CACHE = ROOT / "MLP/stencil/data/run5/features/initial_features.npz"
FIGURE_DIR = REPORT_DIR / "outputs/stencil_beam_cost_report"
REPORT_NAME = "STENCIL_BEAM_COST_FINDINGS"


def objective_settings(summary):
    objective = summary["objective"]
    a_itm, a_etm = objective["aperture_radii_m"]
    return {
        "a_itm_m": a_itm,
        "a_etm_m": a_etm,
        "rtl_reference_ppm": objective["internal_rtl_reference_ppm"],
        "brownian_reference_per_m": objective["brownian_reference_per_m"],
        "rtl_weight": objective["internal_rtl_weight"],
    }


def symmetric_reference(summary, settings):
    """Find the continuous equal-radius reference and its near-concentric ROCs."""
    if settings["a_itm_m"] != settings["a_etm_m"]:
        raise ValueError("The symmetric reference requires equal apertures.")
    training = summary["training"]
    result = minimize_scalar(
        lambda radius: beam_width_cost(radius, radius, **settings),
        bounds=(0.04, 0.075), method="bounded", options={"xatol": 1e-13},
    )
    if not result.success:
        raise RuntimeError("Could not minimize the symmetric beam cost.")
    length = training["cavity_length_m"]
    g_mirror = -np.sqrt(1 - (training["wavelength_m"] * length / (np.pi * result.x**2))**2)
    roc = length / (1 - g_mirror)
    rocs = (-roc, roc)
    if not np.all((np.asarray(rocs) >= summary["pso"]["lower_rocs_m"])
                  & (np.asarray(rocs) <= summary["pso"]["upper_rocs_m"])):
        raise ValueError("The symmetric reference lies outside the PSO search bounds.")
    return rocs, result.x, result.fun


def cost_components(radii, settings):
    loss, _ = tem00_round_trip_loss(
        *radii, settings["a_itm_m"], settings["a_etm_m"],
    )
    loss_ppm = loss * 1e6
    brownian = coating_brownian_proxy(*radii)
    rtl_cost, brownian_cost = weighted_cost_terms(
        loss_ppm, brownian, rtl_reference_ppm=settings["rtl_reference_ppm"],
        brownian_reference_per_m=settings["brownian_reference_per_m"],
        rtl_weight=settings["rtl_weight"],
    )
    return loss_ppm, rtl_cost.item(), brownian_cost.item()


def grid_diagnostics(summary, rocs, stable, true_costs, predicted_costs):
    truth, predicted = true_costs[stable], predicted_costs[stable]
    if not (np.isfinite(truth).all() and np.isfinite(predicted).all()):
        raise ValueError("Expected finite reference and predicted costs on all stable points.")
    truth_order, predicted_order = np.argsort(truth), np.argsort(predicted)
    local = truth <= 1.05 * truth.min()
    local_count = int(local.sum())
    errors = np.abs(predicted - truth)
    recipe = summary["training"]["radius_label_cache"]["feature_config"]
    all_five = stable_stencil_mask(
        rocs[stable], recipe["perturbation_fraction"], recipe["cavity_length_m"],
    )
    return {
        "global_rank": spearmanr(truth, predicted).statistic,
        "local_rank": spearmanr(truth[local], predicted[local]).statistic,
        "local_count": local_count,
        "local_overlap": len(np.intersect1d(truth_order[:local_count], predicted_order[:local_count])),
        "grid_selection_rank": 1 + int(np.count_nonzero(truth < truth[predicted_order[0]])),
        "median_error": float(np.median(errors)),
        "nominal_only_count": int((~all_five).sum()),
        "nominal_only_error_fraction": float(errors[~all_five].sum() / errors.sum()),
        "worst_rocs": rocs[stable][errors.argmax()],
        "worst_truth": truth[errors.argmax()],
        "worst_prediction": predicted[errors.argmax()],
    }


def mean_radius_errors(absolute_mm, reference_m):
    if (not np.isfinite(absolute_mm).all()
            or not (np.isfinite(reference_m) & (reference_m > 0)).all()):
        raise ValueError("Expected finite radius errors and positive reference radii.")
    return absolute_mm.mean(axis=0), (absolute_mm / (1e3 * reference_m)).mean(axis=0) * 100


def cached_radius_errors(summary, rocs, radii, train):
    """Evaluate the saved checkpoint on the original training and validation split."""
    from MLP.stencil.features import sha256
    from MLP.stencil.predictor import StencilBeamPredictor

    checkpoint = Path(summary["checkpoint"])
    cache = summary["training"]["radius_label_cache"]
    if (sha256(checkpoint) != summary["checkpoint_sha256"]
            or sha256(TRAIN_CACHE) != cache["npz_sha256"]
            or sha256(TRAIN_CACHE.with_suffix(".json")) != cache["sidecar_sha256"]):
        raise ValueError("The saved beam checkpoint or its label cache differs from the run summary.")
    predictor = StencilBeamPredictor(checkpoint, device="cpu")
    absolute_mm = 1e3 * np.abs(predictor.predict_beam_radii_batch(rocs) - radii)
    training = mean_radius_errors(absolute_mm[train], radii[train])
    validation = mean_radius_errors(absolute_mm[~train], radii[~train])
    np.testing.assert_allclose(validation[0], summary["training"]["validation_radius_mae_mm"], rtol=1e-9)
    return training, validation


def findings_text(summary, diagnostics, analytic, settings, radius_metrics):
    pso, grid, training = (summary[key] for key in ("pso", "grid", "training"))
    rocs, radius, analytic_cost = analytic
    predicted_ppm, predicted_rtl, predicted_brownian = cost_components(pso["predicted_radii_m"], settings)
    traced_ppm, traced_rtl, traced_brownian = cost_components(pso["finesse_radii_m"], settings)
    reference = grid["reference_minimum"]
    grid_winner = grid["surrogate_grid_minimum"]
    all_stable = grid["all_stable"]
    local = grid["within_5_percent_of_reference_minimum"]
    roles = training["radius_label_cache"]["roles"]
    figure_path = FIGURE_DIR.relative_to(REPORT_DIR).as_posix()
    pso_gap_pct = 100 * (pso["finesse_cost"] / analytic_cost - 1)
    predicted_itm, predicted_etm = np.asarray(pso["predicted_radii_m"]) * 1e3
    traced_itm, traced_etm = np.asarray(pso["finesse_radii_m"]) * 1e3
    averaged_errors, grid_median, grid_p95, grid_bias = radius_metrics
    radius_rows = []
    for label, count, (mm, percent) in (
        ("Run 5 training split (in sample)", roles["training"], averaged_errors["training"]),
        ("Run 5 validation split (checkpoint selection)", roles["validation"], averaged_errors["validation"]),
        ("Held-out grid within 5% of the minimum reference cost", local["reference_count"],
         averaged_errors["within_5_percent_of_reference_minimum"]),
        ("All stable held-out grid points", all_stable["reference_count"], averaged_errors["all_stable"]),
    ):
        radius_rows.append(f"| {label} | {count:,} | {mm[0]:.3f} mm ({percent[0]:.2f}%) "
                           f"| {mm[1]:.3f} mm ({percent[1]:.2f}%) |")
    radius_table = "\n".join(radius_rows)

    return f"""# Stencil MLP beam-cost findings

The ROC-only surrogate guided particle swarm optimization (PSO) to a design
with a Finesse-verified cost of **{pso['finesse_cost']:.6f}**, within
**{pso_gap_pct:.2f}%** of the continuous analytic reference. On the held-out
grid, it recovered {diagnostics['local_overlap']} of the {diagnostics['local_count']}
lowest-cost points. Most of the absolute grid error came from a small set of
designs near the stability boundaries.

Jump to [beam radius prediction accuracy](#beam-radius-prediction-accuracy)
for the ITM and ETM error table.

## Finesse-verified PSO design

PSO selected ITM **{pso['selected_rocs_m'][0]:.3f} m** and ETM
**{pso['selected_rocs_m'][1]:.3f} m**. The predicted and traced radii below
are scored with the same analytic objective.

| Quantity at the selected ROC pair | MLP prediction | Finesse beam trace |
|---|---:|---:|
| ITM spot radius (mm) | {predicted_itm:.3f} | {traced_itm:.3f} |
| ETM spot radius (mm) | {predicted_etm:.3f} | {traced_etm:.3f} |
| Analytic internal TEM00 loss (ppm) | {predicted_ppm:.6f} | {traced_ppm:.6f} |
| Weighted round-trip loss cost | {predicted_rtl:.6f} | {traced_rtl:.6f} |
| Weighted coating Brownian cost | {predicted_brownian:.6f} | {traced_brownian:.6f} |
| **Total cost** | **{pso['predicted_cost']:.6f}** | **{pso['finesse_cost']:.6f}** |

The MLP overestimated both radii by about 0.7 mm. The larger predicted spots
raised the clipping term and lowered the Brownian term, so partial cancellation
left a total cost error of {pso['absolute_cost_error']:.6f}.

| Reference design | ITM ROC (m) | ETM ROC (m) | Reference cost |
|---|---:|---:|---:|
| Continuous symmetric analytic reference | {rocs[0]:.3f} | {rocs[1]:.3f} | {analytic_cost:.6f} |
| Lowest cost on the 50 × 50 notebook grid | {reference['rocs_m'][0]:.3f} | {reference['rocs_m'][1]:.3f} | {reference['cost']:.6f} |
| Lowest predicted cost on that grid | {grid_winner['rocs_m'][0]:.3f} | {grid_winner['rocs_m'][1]:.3f} | {grid_winner['reference_cost']:.6f} |

Equal spot radii minimize clipping at fixed Brownian noise for equal apertures.
Minimizing the resulting one-dimensional cost gives a spot radius of
{radius * 1e3:.3f} mm on both mirrors at a stable ROC pair within the search
bounds. PSO could select between the notebook's grid coordinates, which explains
why the verified cost is below the sampled grid minimum.

## Cost landscape

![Reference and predicted beam-cost maps on the full grid and near the minimum]({figure_path}/cost_landscape.png)

Each tile represents a sampled ROC pair. Gray tiles indicate nominal
instability. Both columns share the same color scale within each row. The
zoom saturates above {1.30 * reference['cost']:.3f}.

The model's lowest-cost grid point ranked **No. {diagnostics['grid_selection_rank']}**
by reference cost. Cost rank correlation (Spearman ρ) was
**{diagnostics['global_rank']:.3f}** across the stable grid and
**{diagnostics['local_rank']:.3f}** within the {diagnostics['local_count']}
points up to 5% above the reference minimum. Broad ordering was stronger than
ordering inside the shallow basin.

## Beam radius prediction accuracy

Each output is compared with the Finesse reference radius for the same mirror
and ROC pair. Mean absolute error (MAE) is the average size of the radius
error in millimetres. The percentage in parentheses averages the absolute
error relative to each design's Finesse radius. A given millimetre
error counts as a larger percentage when the reference beam is smaller.

| Evaluation set | Designs | ITM mean absolute error | ETM mean absolute error |
|---|---:|---:|---:|
{radius_table}

The median absolute error across the held-out grid was {grid_median[0]:.3f} mm
for ITM and {grid_median[1]:.3f} mm for ETM. The 95th percentile was
{grid_p95[0]:.2f} mm and {grid_p95[1]:.2f} mm, respectively. Signed mean error
(prediction minus reference) was {grid_bias[0]:+.3f} mm for ITM and
{grid_bias[1]:+.3f} mm for ETM. The largest ETM errors pull up its full-grid
average in millimetres.

In the upper panels below, each dot is one held-out ROC pair. The dashed
diagonal shows exact agreement between the Finesse reference on the horizontal
axis and the MLP prediction on the vertical axis.

![Spot radius accuracy and cost error on the held-out grid]({figure_path}/prediction_errors.png)

## Accuracy near the basin and the stability boundaries

The mean absolute cost error was **{local['cost_mae']:.5f}** on the
{local['reference_count']} held-out designs within 5% of the notebook minimum
and **{all_stable['cost_mae']:,.2f}** across the full stable grid.
The median absolute grid cost error was **{diagnostics['median_error']:.5f}**.
The training cache required each of a nominal design's four ROC perturbations
to be stable. On the held-out grid, {diagnostics['nominal_only_count']} nominally
stable points fail that criterion and account for
**{diagnostics['nominal_only_error_fraction']:.1%}** of the summed absolute cost
error. The largest error was at ({diagnostics['worst_rocs'][0]:.0f},
{diagnostics['worst_rocs'][1]:.0f}) m, where the model predicted a cost of
{diagnostics['worst_prediction']:,.0f} against {diagnostics['worst_truth']:,.0f}
in the reference. Errors in large spot radii can translate into large errors
in clipping loss.

## Experiment and evidence

The float64 MLP used two nominal ROCs as inputs and fit the two log spot radii
from {roles['training']} cached Run 5 training designs. Epoch
{training['best_epoch']:,} was selected using log-radius MSE on the
{roles['validation']} validation designs. The 50 × 50 grid was held out from
fitting and checkpoint selection. The nominal geometry check masked
{2500 - all_stable['reference_count']} unstable points. The {pso['settings']['pop']}-particle,
{pso['iterations']}-iteration PSO run used seed {pso['seed']}.

The dimensionless cost equally weights internal TEM00 loss divided by 1 ppm and
the coating Brownian proxy divided by 26 m⁻¹, using 170 mm circular apertures
on both mirrors. The notebook's 1 ppm contour is a reference for interpreting
the loss term. [Reference notebook](../../finesse_model_test/initial_model_test.ipynb)

- [Saved run summary and checkpoint provenance](../../MLP/stencil/data/beam_cost/summary.json)
- [Held-out grid predictions](../../MLP/stencil/data/beam_cost/grid_predictions.npz)
- [Trained checkpoint](../../MLP/stencil/models/beam_cost/base_beam_radii.pt)

Rebuild the report from the saved run with the repository's Python environment.

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_stencil_beam_cost_report
```
"""


def plot_findings(output_dir, rocs, stable, true_radii, predicted_radii, true_costs,
                  predicted_costs, summary, train_rocs, analytic_rocs):
    """Write the paired cost maps and saved-prediction diagnostics."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cost_path = output_dir / "cost_landscape.png"
    error_path = output_dir / "prediction_errors.png"

    true_valid = stable & np.isfinite(true_costs) & (true_costs > 0)
    predicted_valid = stable & np.isfinite(predicted_costs) & (predicted_costs > 0)
    valid = true_valid & predicted_valid
    true_surface = np.ma.masked_where(~true_valid, true_costs)
    predicted_surface = np.ma.masked_where(~predicted_valid, predicted_costs)
    true_minimum = float(true_surface.min())
    graph_minimum = min(true_minimum, float(predicted_surface.min()))
    graph_maximum = max(float(true_surface.max()), float(predicted_surface.max()))
    near = true_valid & (true_costs <= 1.05 * true_minimum)
    reference_grid_rocs = np.asarray(summary["grid"]["reference_minimum"]["rocs_m"])
    predicted_grid_rocs = np.asarray(summary["grid"]["surrogate_grid_minimum"]["rocs_m"])
    selected_rocs = np.asarray(summary["pso"]["selected_rocs_m"])
    points = (
        (reference_grid_rocs, "s", "#fca311", "Reference grid minimum"),
        (predicted_grid_rocs, "D", "#61d7f0", "Predicted grid minimum"),
        (selected_rocs, "o", "#ef476f", "Surrogate PSO selection"),
        (np.asarray(analytic_rocs), "+", "#111827", "Continuous analytic reference"),
    )
    handles = [
        Line2D([], [], linestyle="none", marker=marker, markerfacecolor="none",
               markeredgecolor=color, markeredgewidth=2, markersize=8, label=label)
        for _, marker, color, label in points
    ]
    if len(train_rocs):
        handles.append(Line2D([], [], linestyle="none", marker="o", markerfacecolor="#f6f9ff",
                              markeredgecolor="#49566b", markersize=5, label="Training design"))

    x, y = rocs[..., 0], rocs[..., 1]
    location_bounds = np.vstack((rocs[near], *(point for point, *_ in points)))
    spacing = np.array([np.abs(np.diff(x[:, 0])).max(), np.abs(np.diff(y[0, :])).max()])
    zoom_lower = location_bounds.min(axis=0) - 1.4 * spacing
    zoom_upper = location_bounds.max(axis=0) + 1.4 * spacing
    cmap = plt.get_cmap("viridis").with_extremes(bad="#edf0f5")

    with plt.rc_context({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11}):
        figure, panels = plt.subplots(2, 2, figsize=(10.2, 8.2), layout="constrained")
        for row, norm in enumerate((
            LogNorm(vmin=graph_minimum, vmax=graph_maximum),
            Normalize(vmin=graph_minimum, vmax=1.30 * true_minimum),
        )):
            for col, (label, surface) in enumerate((
                ("Notebook reference", true_surface), ("Cost from MLP radii", predicted_surface),
            )):
                panel = panels[row, col]
                mesh = panel.pcolormesh(x, y, surface, shading="auto", cmap=cmap, norm=norm,
                                        rasterized=True)
                panel.set(title=f"{label} · {'Full grid' if row == 0 else 'Low-cost region'}",
                          xlabel="ITM ROC (m)", ylabel="ETM ROC (m)")
                if row == 0:
                    if len(train_rocs):
                        panel.scatter(*np.asarray(train_rocs).T, color="#f6f9ff", edgecolor="#49566b",
                                      s=9, linewidths=.35, alpha=.65, zorder=2)
                    panel.scatter(*selected_rocs, s=65, facecolors="none",
                                  edgecolors=points[2][2], linewidths=1.9, zorder=3)
                else:
                    panel.set(xlim=(zoom_lower[0], zoom_upper[0]),
                              ylim=(zoom_lower[1], zoom_upper[1]))
                    panel.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
                    panel.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
                    if len(train_rocs):
                        panel.scatter(*np.asarray(train_rocs).T, color="#f6f9ff", edgecolor="#49566b",
                                      s=14, linewidths=.35, alpha=.7, zorder=2)
                    for point, marker, color, _ in points:
                        if marker == "+":
                            panel.plot(*point, marker=marker, linestyle="none", markersize=7,
                                       markeredgewidth=4, markeredgecolor="white", zorder=3)
                        panel.plot(*point, marker=marker, linestyle="none", markersize=8,
                                   markeredgecolor=color, markerfacecolor="none",
                                   markeredgewidth=2, zorder=3)
            colorbar = figure.colorbar(mesh, ax=panels[row, :], shrink=.94, pad=.02,
                                       extend="max" if row else "neither")
            colorbar.set_label("Beam cost (log scale)" if row == 0 else "Beam cost")
        figure.legend(handles=handles, loc="outside lower center", ncol=3,
                      frameon=False, fontsize=10)
        figure.savefig(cost_path, dpi=175)
        plt.close(figure)

        figure = plt.figure(figsize=(10.2, 7.8), layout="constrained")
        panels = figure.add_gridspec(2, 2)
        tick_format = FuncFormatter(lambda value, _: f"{value:g}")
        for mirror_index, mirror in enumerate(("ITM", "ETM")):
            panel = figure.add_subplot(panels[0, mirror_index])
            truth = 1e3 * true_radii[valid, mirror_index]
            prediction = 1e3 * predicted_radii[valid, mirror_index]
            lo = min(truth.min(), prediction.min()) * .9
            hi = max(truth.max(), prediction.max()) * 1.1
            panel.scatter(truth, prediction, c="#1d7198", s=10, alpha=.3, edgecolors="none")
            panel.plot((lo, hi), (lo, hi), "--", color="#354357", linewidth=1)
            panel.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi),
                      title=f"{mirror} radius parity", xlabel="Reference radius (mm)",
                      ylabel="Predicted radius (mm)", aspect="equal", adjustable="box")
            panel.xaxis.set_major_formatter(tick_format)
            panel.yaxis.set_major_formatter(tick_format)
            panel.grid(alpha=.18)

        panel = figure.add_subplot(panels[1, :])
        absolute_error = np.abs(predicted_costs[valid] - true_costs[valid])
        cost = true_costs[valid]
        positive_error = absolute_error > 0
        local = near[valid] & positive_error
        panel.scatter(cost[positive_error], absolute_error[positive_error],
                      c="#1d7198", s=13, alpha=.37, edgecolors="none",
                      label="Stable reference grid")
        panel.scatter(cost[local], absolute_error[local], facecolors="none", edgecolors="#cc435b",
                      linewidths=1.3, s=50, zorder=3, label="Within 5% of reference minimum")
        panel.set(xscale="log", yscale="log", title="Absolute error increases at high reference cost",
                  xlabel="Reference beam cost (log scale)", ylabel="Absolute cost error (log scale)")
        panel.grid(alpha=.18)
        panel.legend(loc="upper left", frameon=False, fontsize=10)
        figure.savefig(error_path, dpi=175)
        plt.close(figure)

    return cost_path, error_path


def build_report():
    summary = json.loads((RUN_DATA / "summary.json").read_text())
    settings = objective_settings(summary)
    with np.load(RUN_DATA / "grid_predictions.npz", allow_pickle=False) as grid:
        rocs, stable, true_radii, predicted_radii, true_costs, predicted_costs = (
            grid[name] for name in (
                "rocs_m", "stable_grid", "true_radii_m", "predicted_radii_m", "true_costs", "predicted_costs",
            )
        )
    with np.load(TRAIN_CACHE, allow_pickle=False) as cache:
        roles = json.loads(TRAIN_CACHE.with_suffix(".json").read_text())["roles"]
        train = np.asarray(roles) == "training"
        cached_rocs = cache["rocs"]
        train_rocs = cached_rocs[train]
        training_errors, validation_errors = cached_radius_errors(summary, cached_rocs, cache["radii"], train)
    reference_radii = true_radii[stable]
    errors_mm = 1e3 * (predicted_radii[stable] - reference_radii)
    absolute_mm = np.abs(errors_mm)
    stable_costs = true_costs[stable]
    local = stable_costs <= 1.05 * stable_costs.min()
    averaged_errors = {
        "training": training_errors,
        "validation": validation_errors,
        "all_stable": mean_radius_errors(absolute_mm, reference_radii),
        "within_5_percent_of_reference_minimum": mean_radius_errors(absolute_mm[local], reference_radii[local]),
    }
    for scope in ("all_stable", "within_5_percent_of_reference_minimum"):
        np.testing.assert_allclose(averaged_errors[scope][0], summary["grid"][scope]["radius_mae_mm"], rtol=1e-9)
    radius_metrics = (averaged_errors, np.median(absolute_mm, axis=0),
                      np.percentile(absolute_mm, 95, axis=0), errors_mm.mean(axis=0))
    diagnostics = grid_diagnostics(summary, rocs, stable, true_costs, predicted_costs)
    analytic = symmetric_reference(summary, settings)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_findings(
        FIGURE_DIR, rocs, stable, true_radii, predicted_radii,
        true_costs, predicted_costs, summary, train_rocs, analytic[0],
    )
    markdown = REPORT_DIR / f"{REPORT_NAME}.md"
    markdown.write_text(findings_text(summary, diagnostics, analytic, settings, radius_metrics))
    render(markdown, markdown.with_suffix(".html"))


if __name__ == "__main__":
    build_report()
