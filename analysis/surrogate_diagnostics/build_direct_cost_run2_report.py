"""Build run2 findings around learned landscape shape from saved evidence.

Run direct_cost_shape_audit first. No training, search, or new Finesse powers
are evaluated by this report builder.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BEGIN = "<!-- DIRECT_COST_RUN2_SHAPE_FINDINGS_BEGIN -->"
END = "<!-- DIRECT_COST_RUN2_SHAPE_FINDINGS_END -->"


def _plots(summary, arrays, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    from scipy.stats import rankdata

    output.mkdir(parents=True, exist_ok=True)
    axes = arrays["ITM_ROC_List"], arrays["ETM_ROC_List"]
    x, y = np.meshgrid(*axes, indexing="ij")
    truth, stable, core = arrays["truth"], arrays["stable_mask"], arrays["core_mask"]
    models = summary["models"]
    names = [f"seed_{seed}" for seed in range(9302, 9307)]
    entries = [("Cached Finesse", None)] + [(f"Main seed {name[5:]}", name) for name in names]
    entries += [("Extended capacity probe", "capacity_probe"),
                ("Linear training-log-cost interpolation", "linear_log_cost"),
                ("Stencil run4 base", "stencil_run4_base")]
    shape = truth.shape
    for filename, domain, title in (
        ("shape_maps.png", stable, "Broad landscape shape: rank across 1,946 stable grid points"),
        ("core_rank_maps.png", core, "Inner-basin shape: rank inside the 697 true low-cost points"),
    ):
        fig, panels = plt.subplots(3, 3, figsize=(15, 12), constrained_layout=True)
        for panel, (label, name) in zip(panels.flat, entries):
            values = truth if name is None else arrays[f"{name}_grid_prediction"]
            valid = domain & np.isfinite(values) & (values > 0)
            ranks = np.full(shape, np.nan)
            ranks[valid] = (rankdata(values[valid], method="average") - 1) / max(int(valid.sum()) - 1, 1)
            mesh = panel.pcolormesh(x, y, np.ma.masked_invalid(ranks), cmap="viridis_r", vmin=0, vmax=1, shading="auto")
            if name is not None:
                shape_metrics = models[name]["shape"]
                key = "stable_spearman" if domain is stable else "core_spearman"
                label += f"; ρ={shape_metrics[key]:.3f}"
            panel.set(title=label, xlabel="ITM ROC (m)", ylabel="ETM ROC (m)")
        fig.suptitle(title + "\nRank colors remove cost offset and scale; the true-core mask is diagnostic only")
        fig.colorbar(mesh, ax=list(panels.flat), label="Within-domain cost-rank percentile: 0 = lowest cost", shrink=.8)
        fig.savefig(output / filename, dpi=150)
        plt.close(fig)

    fig, panels = plt.subplots(3, 3, figsize=(15, 12), constrained_layout=True)
    cmap = ListedColormap(["#ededed", "#4baf74", "#f2a541", "#688ed1"])
    norm = BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], cmap.N)
    k = int(core.sum())
    valid_indices = np.flatnonzero(stable.ravel())
    for panel, (label, name) in zip(panels.flat, entries):
        values = truth if name is None else arrays[f"{name}_grid_prediction"]
        selected = np.zeros(truth.size, dtype=bool)
        indices = valid_indices[np.argsort(values.ravel()[valid_indices], kind="stable")[:k]]
        selected[indices] = True
        selected = selected.reshape(shape)
        category = np.zeros(shape)
        category[core & selected] = 1
        category[core & ~selected] = 2
        category[~core & selected] = 3
        panel.pcolormesh(x, y, np.ma.masked_where(~stable, category), cmap=cmap, norm=norm, shading="auto")
        if name is not None:
            label += f"; overlap={models[name]['shape']['low_cost_region_overlap']['recall']:.1%}"
        panel.set(title=label, xlabel="ITM ROC (m)", ylabel="ETM ROC (m)")
    fig.suptitle("Basin location and footprint: each model's lowest 697 points vs the 697 true-core points")
    fig.legend(handles=[Patch(color=cmap.colors[i], label=label) for i, label in enumerate(
        ["Neither low-cost region", "Recovered true core", "Missed true core", "Predicted low region outside true core"])],
        loc="outside lower center", ncol=2, fontsize=10)
    fig.savefig(output / "low_cost_region_overlap.png", dpi=150)
    plt.close(fig)

    fig, panels = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    actual = np.log(truth[stable])
    actual = (actual - actual.mean()) / actual.std()
    for panel, name in zip(panels.flat, names + ["capacity_probe"]):
        values = np.log(arrays[f"{name}_grid_prediction"][stable])
        values = (values - values.mean()) / values.std()
        panel.scatter(actual[~core[stable]], values[~core[stable]], s=6, alpha=.3, label="Outside true core")
        panel.scatter(actual[core[stable]], values[core[stable]], s=6, alpha=.4, label="True core")
        limits = min(actual.min(), values.min()), max(actual.max(), values.max())
        panel.plot(limits, limits, color="black", linestyle="--", linewidth=.8)
        title = "Extended capacity probe" if name == "capacity_probe" else f"Main seed {name[5:]}"
        panel.set(title=f"{title}; r={models[name]['shape']['stable_log_pearson']:.3f}",
                  xlabel="Finesse log cost: grid-centered/scaled", ylabel="Predicted log cost: grid-centered/scaled")
        panel.legend(fontsize=7)
        panel.grid(alpha=.2)
    fig.suptitle("Broad shape agreement after removing each surface's log-cost offset and scale\nDescriptive plot only: no model calibration or selection uses grid labels")
    fig.savefig(output / "log_shape_parity.png", dpi=150)
    plt.close(fig)
    return [("Broad landscape ordering", output / "shape_maps.png"),
            ("Inner-basin ordering", output / "core_rank_maps.png"),
            ("Low-cost basin overlap", output / "low_cost_region_overlap.png"),
            ("Shape agreement independent of log-cost offset and scale", output / "log_shape_parity.png")]


def main():
    from analysis.surrogate_diagnostics.build_direct_cost_run1_report import _table

    diagnostics = ROOT / "analysis/surrogate_diagnostics"
    folder = diagnostics / "outputs/direct_cost_run2_shape"
    summary = json.loads((folder / "summary.json").read_text())
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        arrays = {name: saved[name].copy() for name in saved.files}
    if not summary["audit"]["passed"]:
        raise ValueError("The completed-run shape audit did not pass.")
    figures = _plots(summary, arrays, folder / "figures")
    models = summary["models"]
    names = [f"seed_{seed}" for seed in range(9302, 9307)]
    rho = np.array([models[name]["shape"]["stable_spearman"] for name in names])
    r = np.array([models[name]["shape"]["stable_log_pearson"] for name in names])
    core_rho = np.array([models[name]["shape"]["core_spearman"] for name in names])
    overlap = np.array([models[name]["shape"]["low_cost_region_overlap"]["recall"] for name in names])
    probe = models["capacity_probe"]
    baseline = models["linear_log_cost"]
    md, markup = [BEGIN], [BEGIN, "<section>"]

    def heading(text):
        md.extend([f"## {text}", ""])
        markup.append(f"<h2>{html.escape(text)}</h2>")

    def paragraph(text):
        md.extend([text, ""])
        markup.append(f"<p>{html.escape(text)}</p>")

    def table(headers, rows):
        text, rendered = _table(headers, rows)
        md.extend([text, ""])
        markup.append(rendered)

    heading("Shape-focused assessment of run2")
    paragraph("The goal of this assessment is to reproduce the cost landscape well enough to show its basin and trends. Finding the exact best point is supplementary. On that goal, run2 is meaningful progress: the main models recover the broad low-cost region and the rise toward high-cost boundaries. Their detailed central contours are less reliable. The extended capacity probe reproduces the central bowl more clearly, while retaining extra local pockets.")
    paragraph(f"Across all five main seeds, global log-cost Pearson correlation is {r.min():.3f}–{r.max():.3f}, and global rank correlation is {rho.min():.3f}–{rho.max():.3f}. Each model's lowest 697 predictions recovers {overlap.min():.1%}–{overlap.max():.1%} of the 697 true low-cost points, with median {np.median(overlap):.1%}. These results support a reasonably correct coarse landscape and basin location, without claiming that every contour is correct.")
    centers = [models[name]["shape"]["low_cost_region_overlap"]["centroid_distance_m"] for name in names]
    paragraph(f"The centers of those rank-defined predicted basins lie {min(centers):.1f}–{max(centers):.1f} m from the true basin centroid; the probe's centroid shift is {probe['shape']['low_cost_region_overlap']['centroid_distance_m']:.1f} m. This supports correct coarse placement, while centroid agreement alone can hide holes or wrong internal curvature.")
    paragraph(f"The inner-basin distinction matters: within the true core, main-model rank correlations range from {core_rho.min():.3f} to {core_rho.max():.3f}, with median {np.median(core_rho):.3f}. Some seeds put smooth humps or off-center dips inside the broad basin. This is a local shape error, even when the outer landscape looks right; it is not merely failure to pick one exact minimum.")
    table(["Model", "Global log-cost r", "Global rank ρ", "True-basin overlap", "Inner-basin rank ρ"], [
        [name, f"{models[name]['shape']['stable_log_pearson']:.3f}",
         f"{models[name]['shape']['stable_spearman']:.3f}",
         f"{models[name]['shape']['low_cost_region_overlap']['recall']:.1%}",
         f"{models[name]['shape']['core_spearman']:.3f}"]
        for name in names + ["capacity_probe", "linear_log_cost", "stencil_run4_base"]])

    heading("What is already useful")
    paragraph("For showing the broad landscape, distinguishing the main good region from high-cost edges, and identifying a promising part of ROC space, the current NN has learned useful structure. It is reasonable to report that milestone without waiting for zero training loss or a perfect optimum. The five main fits should still be shown together because their finer internal patterns vary with initialization.")
    paragraph(f"The capacity probe gives the strongest NN evidence for the desired approximate shape: global rank correlation {probe['shape']['stable_spearman']:.3f}, basin overlap {probe['shape']['low_cost_region_overlap']['recall']:.1%}, and inner-basin rank correlation {probe['shape']['core_spearman']:.3f}. Its core mean relative cost error is {probe['grid_core']['mean_absolute_relative_cost_error']:.2%}. This is a useful approximate basin, with visible remaining distortions. It is a separately trained 5,000-epoch, zero-weight-decay, training-selected diagnostic, rather than one of the five 1,000-epoch validation-selected repeats.")
    paragraph("The pointwise median map is included in the saved evidence as a descriptive aggregate. It is not another independently trained model and should not be used to disguise seed variability. No seed or checkpoint is selected by these grid shape scores.")

    heading("How to read the shape metrics and plots")
    paragraph("Global log-cost Pearson correlation measures broad agreement after allowing an offset and positive scale in log cost. Rank correlation and equal-area basin overlap are insensitive to any strictly increasing transformation, including exponentiation. They therefore separate geometry and ordering from numerical cost calibration. A high global score can coexist with a distorted shallow inner bowl, so both full-domain and core scores are reported.")
    paragraph("Every comparison uses the same externally calculated all-five stability mask. Matching blank unstable regions is supplied by that geometry filter, not learned by the NN. Shape correlations and basin overlaps are evaluated only within the 1,946 eligible points, so they assess predicted costs inside the domain.")
    paragraph("The core is the 697 eligible cached points whose true Finesse cost is below 0.003. For basin overlap, each prediction selects its own lowest 697 eligible grid points. The overlap percentage is intersection divided by 697; precision and recall are equal because both regions have the same size. This measures footprint/location, not agreement with the literal predicted threshold 0.003. The core mask is a retrospective diagnostic and does not alter training or restrict a real optimization.")
    paragraph("The full-domain rank maps use one common percentile color scale to expose broad ordering without cost offsets. The core maps use ranks only inside the true core to expose bowl inversions or displaced valleys. Overlap maps distinguish recovered, missed, and extra low-cost regions. The log-shape parity plots center and scale each surface over the benchmark for display only; no corrected NN, new loss, or deployment calibration is introduced.")
    paragraph(f"Linear interpolation of the same 80 training log-cost labels provides a shape reference: basin overlap {baseline['shape']['low_cost_region_overlap']['recall']:.1%}, global rank correlation {baseline['shape']['stable_spearman']:.3f}, and core rank correlation {baseline['shape']['core_spearman']:.3f}. It shows that the initial labels already describe this two-dimensional basin well. The NN need not match this reference perfectly to be useful, and the comparison does not establish how interpolation would perform in a higher-dimensional system.")

    heading("Fine structure and the remaining limit")
    paragraph("The broad basin is learned more successfully than its detailed curvature. The 64×64 network is built from linear layers and SiLU activations, so the extra structures are smooth learned bends and pockets. They are not mathematical jumps introduced by the NN. Exponentiation is strictly increasing and cannot create or move the minima already present in its raw output. The external stability mask can introduce blank boundaries, which should be distinguished from NN features.")
    paragraph("Exact-minimum gaps remain in the original tables below as secondary evidence. A single false pocket can dominate a predicted minimum even when most of the landscape has the right shape. Consequently, that one number should not be the headline verdict on broad shape. Conversely, matching the broad low-cost region does not establish that every local gradient is physically correct.")

    heading("What to report from this experiment")
    paragraph("Full-batch direct-cost training reproduced the broad Finesse cost landscape and localized the low-cost ROC basin. Across five fresh initializations, the predicted low-cost regions recovered roughly two thirds to three quarters of the true basin. An extended fit increased basin recovery to about 87% and improved the inner-basin ordering, showing that the current MLP can learn a useful approximate shape. Remaining errors are mainly local distortions and extra pockets, rather than a complete failure to learn the landscape.")
    paragraph("For the present aim of a useful approximate landscape, this is a reportable result. Further experiments should be driven by whether those local distortions matter to the intended use, rather than by a requirement for zero loss or an exact optimum. More training is not a prerequisite for reporting the broad-shape milestone established here.")

    heading("Verification and reproducibility")
    count = summary["audit"].get("source_file_count", "all recorded")
    paragraph(f"All completed checkpoints, splits, target normalization, and selected losses were checked against saved records. {count} original source/result files remained unchanged during the shape audit. All five main fits and the separate probe are evaluated; the grid is an already examined development benchmark. No weights were updated, no PSO was run, and no new Finesse powers were calculated.")
    paragraph("Regenerate with the repository's ligoopt Python: -m analysis.surrogate_diagnostics.direct_cost_shape_audit, then -m analysis.surrogate_diagnostics.build_direct_cost_run2_report. The standard analysis/direct_cost_mlp.py --config archive/MLP/direct_cost/configs/run2.json --analyze-only command regenerates the original metric report; rerun this report builder afterward to restore the shape-focused interpretation.")
    md.extend(["[Executed run2 overview](results_overview_direct_cost_run2.ipynb) · [Shape audit evidence](outputs/direct_cost_run2_shape/summary.json)", ""])
    markup.append("<p><a href='results_overview_direct_cost_run2.ipynb'>Executed run2 overview</a> · <a href='outputs/direct_cost_run2_shape/summary.json'>Shape audit evidence</a></p>")
    for title, path in figures:
        heading(title)
        relative = path.relative_to(diagnostics).as_posix()
        md.extend([f"![{title}]({relative})", ""])
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        markup.append(f"<img alt='{html.escape(title)}' src='data:image/png;base64,{encoded}'>")
    heading("Original metric tables and training plots")
    md.extend([END, ""])
    markup.extend(["</section>", END])
    pattern = re.compile(re.escape(BEGIN) + ".*?" + re.escape(END) + r"\s*", re.S)
    md_path = diagnostics / "DIRECT_COST_RUN2_FINDINGS.md"
    html_path = diagnostics / "DIRECT_COST_RUN2_FINDINGS.html"
    text = pattern.sub("", md_path.read_text())
    title, rest = text.split("\n", 1)
    md_path.write_text(title + "\n\n" + "\n".join(md) + rest.lstrip("\n"))
    text = pattern.sub("", html_path.read_text())
    anchor = "<h1>Direct-cost MLP run2 findings</h1>"
    if anchor not in text:
        raise ValueError("Unexpected report title; regenerate the standard run2 report first.")
    html_path.write_text(text.replace(anchor, anchor + "\n" + "\n".join(markup), 1))
    print(f"Updated {md_path} and {html_path}")


if __name__ == "__main__":
    main()
