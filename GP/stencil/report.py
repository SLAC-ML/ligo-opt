"""Saved-label and cost-shape reports without fitting or running Finesse."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from utils.cavity_stability import stable_stencil_mask
from .data import OUTPUT_NAMES, decode_targets
from .evaluation import cost_shape_metrics, evaluate_model, objective_costs


COST_COLOR_LIMITS = (0.0024621424379630977, 1.597350944792168)
PREDICTION_KIND = "decoded_raw_target_posterior_mean_plugin"


def _grid(model, grid_path, fraction, length_m):
    """Return ITM-major maps, optionally paired with the frozen benchmark."""
    benchmark = None
    if grid_path is not None:
        grid_path = Path(grid_path)
        with np.load(grid_path, allow_pickle=False) as source:
            itm = source["ITM_ROC_List"].copy()
            etm = source["ETM_ROC_List"].copy()
            truth = source["cached_finesse_cost_grid"].copy()
            stored_mask = source["all_five_stable_grid"].copy()
        shape = (len(itm), len(etm))
        if truth.shape != shape or stored_mask.shape != shape or stored_mask.dtype != np.bool_:
            raise ValueError("Cached GP-report grid axes, costs, and boolean stability mask disagree.")
        if any(axis.ndim != 1 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0)
               for axis in (itm, etm)):
            raise ValueError("Cached GP-report grid axes must be finite and strictly increasing.")
        benchmark = {"source": str(grid_path.resolve()),
                     "source_sha256": hashlib.sha256(grid_path.read_bytes()).hexdigest(),
                     "benchmark_role": "previously_examined_development_grid"}
    else:
        itm = np.linspace(*model.input_bounds[0], 50)
        etm = np.linspace(*model.input_bounds[1], 50)
        truth = None
    ix, ey = np.meshgrid(itm, etm, indexing="ij")
    x = np.column_stack((ix.ravel(), ey.ravel()))
    stable = stable_stencil_mask(x, fraction, length_m).reshape(ix.shape)
    if benchmark is not None:
        if not np.array_equal(stable, stored_mask):
            raise ValueError("Cached grid stability mask differs from the requested all-five geometry policy.")
        if not np.all(np.isfinite(truth[stable]) & (truth[stable] > 0)):
            raise ValueError("The cached stable grid contains invalid reference costs.")
    mean, std = model.predict(x, return_std=True)
    powers = decode_targets(mean)
    cost = objective_costs(powers, np.abs(x) * fraction).reshape(ix.shape)
    cost[~stable] = np.inf
    return {"x": x, "ix": ix, "ey": ey, "stable": stable, "mean": mean,
            "std": std, "powers": powers, "cost": cost, "truth": truth,
            "benchmark": benchmark}


def _plots(model, train, validation, grid, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, TwoSlopeNorm

    destination.mkdir(parents=True, exist_ok=True)
    figures = []
    train_mean, train_std = model.predict(train.x, return_std=True)
    valid_mean, valid_std = model.predict(validation.x, return_std=True)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for j, axis in enumerate(axes.flat):
        if j == 5:
            axis.axis("off")
            axis.text(.03, .85, "Error bars: 95% latent intervals\n\n"
                      "Intervals exclude configured observation noise.\n"
                      "Nominal target is log1p(power).\n"
                      "Other targets are odd/even responses in W.",
                      va="top", transform=axis.transAxes, wrap=True)
            continue
        for data, means, spreads, label, color in (
                (train, train_mean, train_std, "Training", "#777777"),
                (validation, valid_mean, valid_std, "Validation", "#1676b8")):
            selected = data.mask[:, j]
            axis.errorbar(data.targets[selected, j], means[selected, j],
                          yerr=1.959963984540054 * spreads[selected, j],
                          fmt="o", ms=3, alpha=.65, linewidth=.7, color=color, label=label)
        known = np.concatenate((train.targets[train.mask[:, j], j],
                                validation.targets[validation.mask[:, j], j]))
        if len(known):
            lower, upper = float(known.min()), float(known.max())
            padding = max((upper - lower) * .05, 1e-6)
            axis.plot([lower - padding, upper + padding], [lower - padding, upper + padding],
                      "k--", linewidth=.8)
        axis.set(title=OUTPUT_NAMES[j], xlabel="Saved Finesse-derived target", ylabel="GP target mean")
        axis.legend(fontsize=8)
    path = destination / "saved_target_parity.png"
    fig.savefig(path, dpi=135)
    plt.close(fig)
    figures.append(("Saved-label predictions and latent uncertainty", path))

    map_entries = [("GP plug-in full cost", grid["cost"])]
    if grid["truth"] is not None:
        map_entries.insert(0, ("Cached Finesse full cost", grid["truth"]))
    fig, axes = plt.subplots(1, len(map_entries), figsize=(7 * len(map_entries), 5),
                             squeeze=False, constrained_layout=True)
    norm = LogNorm(*COST_COLOR_LIMITS, clip=True)
    for axis, (title, cost) in zip(axes.flat, map_entries):
        valid = grid["stable"] & np.isfinite(cost) & (cost > 0)
        image = axis.pcolormesh(grid["ix"], grid["ey"], np.ma.masked_where(~valid, cost),
                               cmap="viridis_r", norm=norm, shading="auto")
        axis.scatter(train.x[:, 0], train.x[:, 1], s=7, c="black", alpha=.45)
        invalid = grid["stable"] & ~valid
        if invalid.any():
            axis.scatter(grid["ix"][invalid], grid["ey"][invalid], s=5, c="magenta", marker="x")
        axis.set(title=title, xlabel="ITM ROC (m)", ylabel="ETM ROC (m)", facecolor="#e7e7e7")
    fig.colorbar(image, ax=list(axes.flat), label="Full cost; fixed run4 color scale", shrink=.8)
    path = destination / "cost_maps.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    figures.append(("Full cost maps (plug-in prediction)", path))

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for j, axis in enumerate(axes.flat):
        if j == 5:
            axis.axis("off")
            continue
        values = grid["std"][:, j].reshape(grid["stable"].shape)
        image = axis.pcolormesh(grid["ix"], grid["ey"], np.ma.masked_where(~grid["stable"], values),
                               cmap="magma", shading="auto")
        axis.scatter(train.x[:, 0], train.x[:, 1], s=6, c="cyan", alpha=.5)
        axis.set(title=f"{OUTPUT_NAMES[j]} latent std", xlabel="ITM ROC (m)", ylabel="ETM ROC (m)")
        fig.colorbar(image, ax=axis, label="log1p(power) units" if j == 0 else "W", shrink=.75)
    path = destination / "target_uncertainty_maps.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    figures.append(("Per-output latent uncertainty", path))

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    nominal = grid["powers"][:, 0]
    responses = grid["powers"][:, 1:] - nominal[:, None]
    quantities = np.column_stack((nominal, responses))
    names = ("Nominal power", "ITM+ signed response", "ITM− signed response",
             "ETM+ signed response", "ETM− signed response")
    for j, axis in enumerate(axes.flat):
        if j == 5:
            axis.axis("off")
            continue
        values = quantities[:, j].reshape(grid["stable"].shape)
        valid = grid["stable"] & np.isfinite(values)
        if j:
            bound = max(float(np.max(np.abs(values[valid]))) if valid.any() else 0., 1e-10)
            color_settings = {"cmap": "coolwarm", "norm": TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound)}
        else:
            color_settings = {"cmap": "viridis"}
        image = axis.pcolormesh(grid["ix"], grid["ey"], np.ma.masked_where(~valid, values),
                               shading="auto", **color_settings)
        axis.set(title=names[j], xlabel="ITM ROC (m)", ylabel="ETM ROC (m)")
        fig.colorbar(image, ax=axis, label="W", shrink=.75)
    path = destination / "power_response_maps.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    figures.append(("Decoded nominal power and signed responses", path))
    return figures


def _format(value, *, percent=False):
    if value is None:
        return "undefined"
    return f"{float(value) * 100:.3g}%" if percent else f"{float(value):.5g}"


def _documents(summary, figures, destination):
    title = "Stencil GP findings"
    paragraphs = [
        "Five independent Matérn-5/2 ARD Gaussian processes predict nominal log1p power and the ITM/ETM odd/even response components. Kernel length scales and variances are fitted by marginal likelihood. Target normalization is frozen from initial training labels; observation-noise variance is fixed by configuration.",
        "The powers and full costs shown here are obtained by decoding the five posterior means. They are plug-in predictions, not posterior expected powers/costs and not PSO acquisition scores. Cost uncertainty used for exploration must instead be propagated through posterior samples.",
        "Gray map regions fail the external all-five geometric stability check. Black points mark conditioning geometries in cost maps; magenta crosses, if present, mark invalid GP costs inside the geometrically stable region. The geometric mask is not a learned GP prediction.",
        "The zero-response baseline predicts every signed power change as zero. A response MAE below that baseline indicates improvement over this baseline; absolute errors and sign accuracy should also be inspected.",
        "The 95% intervals describe latent-function uncertainty in each output, excluding configured observation noise. Held-out coverage is a diagnostic of these assumptions, not a guaranteed error bound.",
    ]
    if summary["grid"].get("benchmark") is not None:
        paragraphs.append("The cached Finesse grid is an already examined development benchmark, not a fresh independent test. It provides no conditioning labels and does not fit kernel parameters. Low-cost overlap compares the lowest K model costs with the K true points below 0.003; it measures region shape rather than absolute calibration.")
    markdown = [f"# {title}", ""]
    body = [f"<h1>{title}</h1>"]
    for paragraph in paragraphs:
        markdown.extend((paragraph, ""))
        body.append(f"<p>{html.escape(paragraph)}</p>")

    def table(name, headers, rows):
        markdown.extend((f"## {name}", "", "| " + " | ".join(headers) + " |",
                         "| " + " | ".join("---" for _ in headers) + " |"))
        markdown.extend("| " + " | ".join(row) + " |" for row in rows)
        markdown.append("")
        body.append(f"<h2>{html.escape(name)}</h2><table><thead><tr>" +
                    "".join(f"<th>{html.escape(value)}</th>" for value in headers) +
                    "</tr></thead><tbody>" + "".join("<tr>" + "".join(
                        f"<td>{html.escape(value)}</td>" for value in row) + "</tr>" for row in rows) +
                    "</tbody></table>")

    table("Saved-label accuracy", ["Split", "Designs", "Nominal MAE (W)", "Delta MAE (W)",
                                    "Zero-response MAE (W)", "Full-cost MAE (finite pairs)", "Invalid costs"],
          [[role, str(summary[role]["design_count"]), _format(summary[role]["nominal_power_mae_w"]),
            _format(summary[role]["delta_mae_w"]), _format(summary[role]["zero_response_delta_mae_w"]),
            _format(summary[role]["full_cost_mae"]),
            str(summary[role]["invalid_predicted_cost_on_true_finite_count"])]
           for role in ("training", "validation")])
    coverage = summary["validation"]["target_uncertainty"]["per_output"]
    table("Validation uncertainty", ["Output", "MAE", "Mean latent std", "95% coverage", "Labels"],
          [[name, _format(values["mae"]), _format(values["mean_latent_std"]),
            _format(values["coverage_95_percent"], percent=True), str(values["observed_count"])]
           for name, values in coverage.items()])
    if "shape" in summary["grid"]:
        shape = summary["grid"]["shape"]
        table("Development-grid shape", ["Stable points", "Global Spearman", "Core Spearman",
                                          "Low-cost region overlap", "Invalid costs"],
              [[str(shape["eligible_design_count"]), _format(shape["global_spearman"]),
                _format(shape["core_spearman"]),
                _format(shape["low_cost_region_overlap"]["recall"], percent=True),
                str(shape["invalid_prediction_count"])]])
    for caption, path in figures:
        relative = path.relative_to(destination).as_posix()
        markdown.extend((f"## {caption}", "", f"![{caption}]({relative})", ""))
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        body.append(f"<h2>{html.escape(caption)}</h2><img alt='{html.escape(caption)}' src='data:image/png;base64,{encoded}'>")
    (destination / "report.md").write_text("\n".join(markdown), encoding="utf-8")
    document = ("<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                f"<title>{title}</title><style>body{{font:16px/1.5 system-ui,sans-serif;max-width:1300px;margin:32px auto;padding:0 20px;color:#18232f}}"
                "h1,h2{line-height:1.2}table{border-collapse:collapse;display:block;overflow-x:auto;margin:20px 0}"
                "th,td{padding:8px 12px;border:1px solid #d8dde5;text-align:left}th{background:#edf2f7}img{max-width:100%;height:auto}</style></head><body>"
                + "".join(body) + "</body></html>")
    (destination / "report.html").write_text(document, encoding="utf-8")


def write_report(model, train, validation, output_dir, *, grid_path=None,
                 fraction=.0033, length_m=3994.47, seed=19302, overwrite=False):
    """Write numeric, PNG, Markdown and self-contained HTML GP diagnostics.

    No fitting, target normalization updates, acquisition optimization or new
    Finesse evaluations occur. Optional grid labels are used for reporting only.
    The output directory must be empty unless overwrite is explicitly enabled.
    """
    destination = Path(output_dir)
    if destination.exists() and any(destination.iterdir()) and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing GP report artifacts: {destination}")
    if not np.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("Report perturbation fraction must be between zero and one.")
    if not np.isfinite(length_m) or length_m <= 0:
        raise ValueError("Report cavity length must be positive and finite.")
    grid = _grid(model, grid_path, fraction, length_m)
    summary = {"schema_version": 1, "model_kind": "gp_stencil", "seed": int(seed),
               "prediction_kind": PREDICTION_KIND,
               "training": evaluate_model(model, train), "validation": evaluate_model(model, validation),
               "model": {"config": model.config, "backend": model.backend_metadata,
                         "input_bounds": model.input_bounds.tolist(),
                         "target_mean": model.target_mean.tolist(), "target_scale": model.target_scale.tolist(),
                         "log_parameters": model.log_parameters.tolist(), "fit_summary": model.fit_summary},
               "grid": {"design_count": int(grid["stable"].size),
                        "all_five_stable_count": int(grid["stable"].sum()),
                        "invalid_stable_prediction_count": int((grid["stable"] & ~np.isfinite(grid["cost"])).sum()),
                        "benchmark": grid["benchmark"]},
               "stability_policy": "all_five", "perturbation_fraction": float(fraction),
               "cavity_length_m": float(length_m)}
    if grid["truth"] is not None:
        summary["grid"]["shape"] = cost_shape_metrics(grid["truth"], grid["cost"], grid["stable"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Publish new report directories only once every artifact is complete. An
    # interrupted plot build must not leave a summary that looks resumable.
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}.") as temporary:
        work = Path(temporary) / "report"
        work.mkdir()
        figures = _plots(model, train, validation, grid, work / "figures")
        np.savez_compressed(work / "predictions.npz", inputs=grid["x"],
                            target_mean=grid["mean"], target_std=grid["std"], powers=grid["powers"],
                            plugin_cost=grid["cost"], all_five_stable=grid["stable"],
                            **({"cached_finesse_cost": grid["truth"]} if grid["truth"] is not None else {}))
        _documents(summary, figures, work)
        (work / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if overwrite and destination.exists():
            shutil.copytree(work, destination, dirs_exist_ok=True)
        else:
            if destination.exists():
                destination.rmdir()  # Only an empty directory may be replaced.
            os.rename(work, destination)
    return summary
