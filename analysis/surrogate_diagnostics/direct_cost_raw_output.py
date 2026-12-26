"""Plot the actual scalar NN head before target de-standardization or exp.

All values come directly from model(inputs), including the line-cut continuity
checks. Existing training/results artifacts are read-only; no Finesse is used.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.direct_cost_mlp import _completed_fit, load_config
from archive.MLP.direct_cost.dataset import prepare_data
from archive.MLP.direct_cost.evaluation import load_grid_benchmark
from utils.cavity_stability import stable_stencil_mask


OUTPUT = ROOT / "analysis/surrogate_diagnostics/outputs/direct_cost_run1_raw_output"
BEGIN = "<!-- DIRECT_COST_RUN1_RAW_OUTPUT_BEGIN -->"
END = "<!-- DIRECT_COST_RUN1_RAW_OUTPUT_END -->"


def raw_values_and_gradients(model, inputs, chunk_size=4096):
    """Evaluate the unconverted head and dz/d(raw ROC), retaining float64."""
    values, gradients = [], []
    for start in range(0, len(inputs), chunk_size):
        x = torch.tensor(inputs[start:start + chunk_size], dtype=torch.float64, requires_grad=True)
        raw = model(x)
        gradient, = torch.autograd.grad(raw.sum(), x)
        values.append(raw.detach().numpy())
        gradients.append(gradient.detach().numpy())
    return np.concatenate(values), np.concatenate(gradients)


def _steepest_edge(values, inputs, stable, shape):
    values, points = values.reshape(shape), inputs.reshape(*shape, 2)
    candidates = []
    for axis in (0, 1):
        a, b = [slice(None), slice(None)], [slice(None), slice(None)]
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        valid = stable[a] & stable[b]
        difference = np.abs(values[b] - values[a])
        distance = np.linalg.norm(points[b] - points[a], axis=-1)
        slopes = np.where(valid, difference / distance, -np.inf)
        index = np.unravel_index(np.argmax(slopes), slopes.shape)
        candidates.append((float(slopes[index]), points[a][index], points[b][index],
                           float(difference[index]), "ITM" if axis == 0 else "ETM"))
    return max(candidates, key=lambda item: item[0])


def _plots(output, axes, stable, results, cuts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    output.mkdir(parents=True, exist_ok=True)
    x, y = np.meshgrid(*axes, indexing="ij")
    shape = stable.shape
    low = min(float(result["raw_grid"][stable].min()) for result in results)
    high = max(float(result["raw_grid"][stable].max()) for result in results)
    normalization = Normalize(low, high)
    fig, panels = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)
    for panel, result in zip(panels.flat, results):
        raw = np.ma.masked_where(~stable, result["raw_grid"])
        mesh = panel.pcolormesh(x, y, raw, cmap="viridis_r", norm=normalization, shading="auto")
        panel.contour(x, y, stable.astype(float), levels=[.5], colors="gray", linewidths=.6)
        panel.set(title=result["title"], xlabel="ITM ROC (m)", ylabel="ETM ROC (m)")
    fig.suptitle(f"Raw NN output z = fθ(RI, RE); {shape[0]}×{shape[1]} samples; common linear colors")
    fig.colorbar(mesh, ax=list(panels.flat), label="Raw standardized log-cost output z (no inverse transform)", shrink=.85)
    fig.savefig(output / "raw_output_maps.png", dpi=150)
    plt.close(fig)

    fig = plt.figure(figsize=(17, 11), layout="constrained")
    panels = []
    for index, result in enumerate(results):
        panel = fig.add_subplot(2, 3, index + 1, projection="3d")
        panels.append(panel)
        raw = np.where(stable, result["raw_grid"], np.nan)
        surface = panel.plot_surface(x, y, raw, cmap="viridis_r", norm=normalization,
                                     rcount=shape[0], ccount=shape[1], linewidth=0, antialiased=True)
        panel.set(title=result["title"], xlabel="ITM ROC (m)", ylabel="ETM ROC (m)",
                  zlabel="Raw z", zlim=(low, high))
        panel.view_init(elev=28, azim=-55)
        panel.tick_params(axis="both", labelsize=8)
    fig.suptitle("Raw NN head surfaces; common z/color range; gaps are the external geometric mask")
    fig.colorbar(surface, ax=panels, label="Raw z", shrink=.6, pad=.08)
    fig.savefig(output / "raw_output_surfaces.png", dpi=145)
    plt.close(fig)

    fig, panels = plt.subplots(3, 2, figsize=(15, 14), constrained_layout=True)
    colors = plt.get_cmap("tab10")(np.arange(len(results)))
    for panel, cut in zip(panels.flat[:4], cuts):
        for color, result in zip(colors, results):
            cut_result = result["cuts"][cut["name"]]
            panel.plot(cut["coordinate"], np.where(cut["stable"], cut_result["raw_z"], np.nan),
                       color=color, linewidth=2 if result["name"] == "capacity_probe" else 1.3,
                       label=result["title"])
        panel.set(title=cut["title"], xlabel=cut["xlabel"], ylabel="Raw z (linear axis)")
        panel.grid(alpha=.2)
    for color, result in zip(colors, results):
        probe = result["continuity"]
        distance = np.linspace(0, probe["edge_length_m"], len(probe["raw_z"]))
        panels[2, 0].plot(distance, np.where(probe["stable"], probe["raw_z"], np.nan),
                          color=color, label=result["title"])
        panels[2, 1].plot(distance, np.where(probe["stable"], probe["directional_gradient"], np.nan),
                          color=color, label=result["title"])
    panels[2, 0].set(title="1,001 samples across each model's steepest grid edge", xlabel="Distance along its own edge (m)", ylabel="Raw z (linear axis)")
    panels[2, 1].set(title="Autograd slope along those same edges", xlabel="Distance along its own edge (m)", ylabel="dz / distance (m⁻¹)")
    for panel in panels.flat:
        panel.grid(alpha=.2)
        panel.legend(fontsize=7)
    fig.suptitle("Direct head output along ROC cuts; missing segments are excluded geometries")
    fig.savefig(output / "raw_output_slices.png", dpi=150)
    plt.close(fig)

    max_gradient = max(float(result["gradient_norm"][stable].max()) for result in results)
    fig, panels = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)
    for panel, result in zip(panels.flat, results):
        mesh = panel.pcolormesh(x, y, np.ma.masked_where(~stable, result["gradient_norm"]),
                               cmap="magma", vmin=0, vmax=max_gradient, shading="auto")
        panel.set(title=result["title"], xlabel="ITM ROC (m)", ylabel="ETM ROC (m)")
    fig.suptitle("Autograd magnitude of the raw-head slope; common linear colors")
    fig.colorbar(mesh, ax=list(panels.flat), label="√[(∂z/∂RI)² + (∂z/∂RE)²] (m⁻¹)", shrink=.85)
    fig.savefig(output / "raw_output_gradients.png", dpi=150)
    plt.close(fig)
    return [low, high]


def _add_report_section(output):
    diagnostics = ROOT / "analysis/surrogate_diagnostics"
    md_path, html_path = diagnostics / "DIRECT_COST_RUN1_FINDINGS.md", diagnostics / "DIRECT_COST_RUN1_FINDINGS.html"
    resolution = json.loads((output / "summary.json").read_text())["grid_shape"][0]
    explanation = (
        "These plots evaluate model(inputs) directly: z = (ln C − μ)/σ. "
        "Neither target de-standardization nor exponentiation is applied to the plotted NN values. "
        f"The {resolution}×{resolution} heatmaps use common linear colors and the 3D surfaces share a z range. "
        "Line cuts contain 1,001 direct evaluations each, including local cuts through the capacity probe's false minimum. "
        "The strongest sampled grid edges receive another 1,001-point raw-output and autograd-slope check. "
        "The Linear/SiLU backbone is smooth: steep walls and folds can occur, but the NN has no mathematical jump at finite inputs. "
        "Gray/blank regions and broken curve segments mark the external all-five stability mask. "
        "The finite sampled plots do not prove a bound on every possible slope. "
        "The earlier cost heatmaps already used logarithmic colors, so their visible structure need not disappear here."
    )
    markdown = [BEGIN, "## Raw NN output before conversion", "", explanation, ""]
    markup = [BEGIN, "<section><h2>Raw NN output before conversion</h2>", f"<p>{html.escape(explanation)}</p>"]
    for title, name in (("Raw NN output maps", "raw_output_maps.png"),
                        ("Raw NN output surfaces", "raw_output_surfaces.png"),
                        ("Raw output cuts and continuity checks", "raw_output_slices.png"),
                        ("Raw-output gradient maps", "raw_output_gradients.png")):
        path = output / name
        relative = Path(os.path.relpath(path, diagnostics)).as_posix()
        markdown.extend([f"### {title}", "", f"![{title}]({relative})", ""])
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        markup.extend([f"<h3>{html.escape(title)}</h3>", f"<img alt='{html.escape(title)}' src='data:image/png;base64,{encoded}'>"])
    markdown.extend([END, ""])
    markup.extend(["</section>", END])
    pattern = re.compile(re.escape(BEGIN) + ".*?" + re.escape(END) + r"\s*", re.S)
    if md_path.is_file():
        text = pattern.sub("", md_path.read_text())
        title, rest = text.split("\n", 1)
        md_path.write_text(title + "\n\n" + "\n".join(markdown) + rest.lstrip("\n"))
    if html_path.is_file():
        text = pattern.sub("", html_path.read_text())
        anchor = "<h1>Direct-cost MLP run1 findings</h1>"
        if anchor not in text:
            raise ValueError("Unexpected findings report title.")
        html_path.write_text(text.replace(anchor, anchor + "\n" + "\n".join(markup), 1))


def generate(output_dir=OUTPUT, resolution=200):
    if not isinstance(resolution, int) or not 50 <= resolution <= 1000:
        raise ValueError("resolution must be between 50 and 1000.")
    output = Path(output_dir)
    config = load_config(ROOT / "archive/MLP/direct_cost/configs/run1.json")
    protected = json.loads((ROOT / "analysis/surrogate_diagnostics/outputs/direct_cost_run1_audit/source_hashes.json").read_text())["before"]
    for path, digest in protected.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Saved experiment artifact changed since the completed-run audit: {path}")
    data = prepare_data(config)
    grid = load_grid_benchmark()
    with np.load(ROOT / "analysis/surrogate_diagnostics/outputs/direct_cost_run1_audit/predictions.npz", allow_pickle=False) as saved:
        reference_costs = {name: saved[f"{name}_grid_prediction"].copy()
                           for name in [*[f"seed_{seed}" for seed in config["seeds"]], "capacity_probe"]}
    capacity_cost = reference_costs["capacity_probe"]
    selectable = grid["stable_mask"] & np.isfinite(capacity_cost) & (capacity_cost > 0)
    false_index = int(np.argmin(np.where(selectable, capacity_cost, np.inf)))
    false_roc = grid["inputs"][false_index]
    true_roc = grid["inputs"][int(np.argmin(np.where(grid["stable_mask"], grid["truth"], np.inf)))]
    axes = [np.linspace(values.min(), values.max(), resolution)
            for values in (grid["ITM_ROC_List"], grid["ETM_ROC_List"])]
    meshes = np.meshgrid(*axes, indexing="ij")
    inputs = np.column_stack([mesh.ravel() for mesh in meshes])
    def eligible(points):
        return stable_stencil_mask(points, .0033, 3994.47)
    stable = eligible(inputs).reshape(resolution, resolution)
    cuts = []
    for name, center, local in (("cached_best", true_roc, False), ("probe_false_minimum", false_roc, True)):
        for axis in (0, 1):
            lo, hi = axes[axis][0], axes[axis][-1]
            if local:
                lo, hi = max(lo, center[axis] - 300), min(hi, center[axis] + 300)
            coordinates = np.linspace(lo, hi, 1001)
            points = np.tile(center, (len(coordinates), 1))
            points[:, axis] = coordinates
            mirror, fixed = ("ITM", "ETM") if axis == 0 else ("ETM", "ITM")
            cuts.append({"name": f"{name}_{mirror}", "inputs": points, "coordinate": coordinates,
                         "stable": eligible(points), "xlabel": f"{mirror} ROC (m)",
                         "title": f"{'Local false-minimum' if local else 'Cached-best'} cut: {fixed} ROC = {center[1-axis]:.2f} m"})
    specifications = [(f"seed_{seed}", f"seed{seed}", seed, config["training"], "validation", "main") for seed in config["seeds"]]
    probe = config["capacity_probe"]
    specifications.append(("capacity_probe", "capacity_probe", probe["seed"],
                           {**config["training"], "epochs": probe["epochs"], "weight_decay": 0.}, "training", "capacity_probe"))
    results, statistics = [], {}
    archive = {"ITM_ROC_List": axes[0], "ETM_ROC_List": axes[1], "stable_mask": stable}
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for name, folder, seed, settings, selection, kind in specifications:
            result = _completed_fit(data, settings, seed, ROOT / config["paths"]["models_dir"] / folder,
                                    torch.device("cpu"), selection, kind)
            model = result["model"]
            coarse_stable = grid["stable_mask"].ravel()
            coarse_raw, _ = raw_values_and_gradients(model, grid["inputs"][coarse_stable])
            reference_raw = (np.log(reference_costs[name].ravel()[coarse_stable])
                             - float(model.target_mean)) / float(model.target_scale)
            if not np.allclose(coarse_raw, reference_raw, rtol=1e-11, atol=1e-12):
                raise ValueError(f"Direct raw output disagrees with the audited decoded costs: {name}")
            raw, gradients = raw_values_and_gradients(model, inputs)
            if not np.isfinite(raw).all() or not np.isfinite(gradients).all():
                raise FloatingPointError(f"Nonfinite raw head or derivative: {name}")
            slope, start, end, difference, mirror = _steepest_edge(raw, inputs, stable, stable.shape)
            distance = float(np.linalg.norm(end - start))
            probe_inputs = start + np.linspace(0, 1, 2001)[:, None] * (end - start)
            fine_raw, fine_gradient = raw_values_and_gradients(model, probe_inputs)
            coarse_change = float(np.max(np.abs(np.diff(fine_raw[::2]))))
            finer_change = float(np.max(np.abs(np.diff(fine_raw))))
            cuts_for_model = {}
            for cut in cuts:
                values, _ = raw_values_and_gradients(model, cut["inputs"])
                cuts_for_model[cut["name"]] = {"raw_z": values}
                archive[f"{name}_{cut['name']}_raw_z"] = values
            continuity = {"raw_z": fine_raw[::2], "stable": eligible(probe_inputs[::2]),
                          "edge_length_m": distance,
                          "directional_gradient": fine_gradient[::2] @ ((end - start) / distance)}
            entry = {"name": name, "title": "Capacity probe" if name == "capacity_probe" else f"Seed {seed}",
                     "raw_grid": raw.reshape(stable.shape), "gradient_norm": np.linalg.norm(gradients, axis=1).reshape(stable.shape),
                     "cuts": cuts_for_model, "continuity": continuity}
            results.append(entry)
            archive[f"{name}_raw_z"] = entry["raw_grid"]
            archive[f"{name}_raw_gradient"] = gradients.reshape(*stable.shape, 2)
            archive[f"{name}_continuity_inputs"] = probe_inputs
            archive[f"{name}_continuity_raw_z"] = fine_raw
            archive[f"{name}_continuity_gradient"] = fine_gradient
            statistics[name] = {"raw_range_eligible": [float(raw[stable.ravel()].min()), float(raw[stable.ravel()].max())],
                                "maximum_raw_gradient_norm_per_m": float(entry["gradient_norm"][stable].max()),
                                "audited_cost_roundtrip_max_abs_z_difference": float(np.max(np.abs(coarse_raw - reference_raw))),
                                "steepest_sampled_edge": {"mirror": mirror, "start_rocs_m": start.tolist(),
                                    "end_rocs_m": end.tolist(), "distance_m": distance,
                                    "absolute_change_in_raw_z": difference, "absolute_slope_per_m": slope},
                                "continuity_probe": {"sample_count": len(probe_inputs),
                                    "max_adjacent_change_1001_samples": coarse_change,
                                    "max_adjacent_change_2001_samples": finer_change,
                                    "change_ratio_after_halving_step": finer_change / coarse_change if coarse_change else None}}
            print(f"{name}: raw eligible range {statistics[name]['raw_range_eligible']}; "
                  f"max slope {statistics[name]['maximum_raw_gradient_norm_per_m']:.6g} /m; "
                  f"fine-step change ratio {statistics[name]['continuity_probe']['change_ratio_after_halving_step']:.6g}", flush=True)
        color_limits = _plots(output, axes, stable, results, cuts)
    finally:
        torch.set_num_threads(old_threads)
    for cut in cuts:
        archive[f"{cut['name']}_inputs"] = cut["inputs"]
        archive[f"{cut['name']}_stable"] = cut["stable"]
    np.savez_compressed(output / "raw_output_grids.npz", **archive)
    for path, digest in protected.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Original experiment artifact changed: {path}")
    summary = {"output_definition": "z = model(raw_ROC_inputs), standardized ln(full cost)",
               "target_inverse_transform_applied": False, "heatmap_color_scale": "linear",
               "common_color_limits": color_limits, "grid_shape": [resolution, resolution],
               "grid_eligible_count": int(stable.sum()), "mask": "External all-five stability mask; excluded samples are blank",
               "target_mean": data["target_mean"], "target_scale": data["target_scale"],
               "models": statistics, "source_files_unchanged": True, "protected_file_count": len(protected),
               "training_performed": False, "finesse_simulations_performed": False,
               "interpretation": "Linear/SiLU plus fixed affine normalization is smooth; plots show sampled steepness, not a proof of a global gradient bound."}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    _add_report_section(output)
    print(f"Raw-output plots saved to {output}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--resolution", type=int, default=200)
    args = parser.parse_args()
    generate(args.output_dir, args.resolution)


if __name__ == "__main__":
    main()
