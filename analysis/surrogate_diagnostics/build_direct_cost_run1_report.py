"""Add completed-run interpretation to the direct-cost run1 generated report.

Run direct_cost_run_audit first. This builder reads saved evidence only; it
does not fit a model, run an optimizer, or calculate new Finesse powers.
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

BEGIN = "<!-- DIRECT_COST_RUN1_ANALYSIS_BEGIN -->"
END = "<!-- DIRECT_COST_RUN1_ANALYSIS_END -->"


def _table(headers, rows):
    markdown = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    markdown.extend("| " + " | ".join(row) + " |" for row in rows)
    markup = "<div class='table'><table><thead><tr>" + "".join(f"<th>{html.escape(x)}</th>" for x in headers) + "</tr></thead><tbody>"
    markup += "".join("<tr>" + "".join(f"<td>{html.escape(x)}</td>" for x in row) + "</tr>" for row in rows)
    return "\n".join(markdown), markup + "</tbody></table></div>"


def _figures(prepared, original, audited, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from scipy.stats import rankdata
    from archive.MLP.direct_cost.evaluation import COST_COLOR_LIMITS, load_grid_benchmark

    output.mkdir(parents=True, exist_ok=True)
    grid = load_grid_benchmark()
    shape = grid["shape"]
    x, y = np.meshgrid(grid["ITM_ROC_List"], grid["ETM_ROC_List"], indexing="ij")
    stable, core = grid["stable_mask"], grid["core_mask"]
    truth = grid["truth"]
    figures = []

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7), constrained_layout=True)
    mesh = axes[0].pcolormesh(x, y, np.ma.masked_where(~stable, truth),
                              cmap="viridis_r", norm=LogNorm(*COST_COLOR_LIMITS), shading="auto")
    train, validation = prepared["train_inputs"], prepared["validation_inputs"]
    axes[0].scatter(train[:, 0], train[:, 1], marker="x", s=22, c="black", linewidths=.8, label="80 training designs")
    axes[0].scatter(validation[:, 0], validation[:, 1], marker="o", s=27, facecolors="none", edgecolors="red", label="15 validation designs")
    axes[0].set(title="Saved initial design coverage", xlabel="ITM ROC (m)", ylabel="ETM ROC (m)")
    axes[0].legend(fontsize=8)
    fig.colorbar(mesh, ax=axes[0], label="Cached Finesse full cost")
    bins = np.geomspace(prepared["train_cost"].min(), prepared["train_cost"].max() * 1.01, 22)
    axes[1].hist(prepared["train_cost"], bins=bins, histtype="step", linewidth=2, label="Training (80)")
    axes[1].hist(prepared["validation_cost"], bins=bins, histtype="step", linewidth=2, label="Validation (15)")
    axes[1].axvline(.003, color="gray", linestyle="--", label="Core cost threshold")
    axes[1].set(xscale="log", xlabel="Saved full cost", ylabel="Design count", title="Training spans much higher costs than validation")
    axes[1].legend(fontsize=8)
    path = output / "initial_design_coverage.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    figures.append(("Initial design coverage", path))

    entries = [("Cached Finesse", truth)]
    entries.extend((f"Main seed {seed}", original[f"seed_{seed}_grid_prediction"]) for seed in range(9302, 9307))
    entries.extend((("Extended capacity probe", audited["capacity_probe_grid_prediction"]),
                    ("Linear training-log-cost interpolation", original["linear_log_cost_grid_prediction"]),
                    ("Stencil run4 base", original["stencil_run4_base_grid_prediction"])))
    fig, axes = plt.subplots(3, 3, figsize=(15, 12), constrained_layout=True)
    for axis, (name, values) in zip(axes.flat, entries):
        values = np.asarray(values).reshape(shape)
        valid = core & np.isfinite(values) & (values > 0)
        ranks = np.full(shape, np.nan)
        ranks[valid] = (rankdata(values[valid], method="average") - 1) / max(int(valid.sum()) - 1, 1)
        mesh = axis.pcolormesh(x, y, np.ma.masked_invalid(ranks), cmap="viridis_r", vmin=0, vmax=1, shading="auto")
        axis.set(title=name, xlabel="ITM ROC (m)", ylabel="ETM ROC (m)")
    fig.suptitle("Local ordering inside the 697 true low-cost points (diagnostic truth mask only)")
    fig.colorbar(mesh, ax=list(axes.flat), label="Rank percentile within true core: 0 = predicted best", shrink=.7)
    path = output / "core_rank_maps.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    figures.append(("Local ordering in the true low-cost region", path))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for axis, (name, values) in zip(axes, (("Cached Finesse", truth),
                                         ("Extended capacity probe", audited["capacity_probe_grid_prediction"]),
                                         ("Linear training-log-cost interpolation", original["linear_log_cost_grid_prediction"]))):
        values = np.asarray(values).reshape(shape)
        mesh = axis.pcolormesh(x, y, np.ma.masked_where(~stable, values), cmap="viridis_r",
                              norm=LogNorm(vmin=float(truth[stable].min()), vmax=.006, clip=True), shading="auto")
        axis.set(title=name, xlabel="ITM ROC (m)", ylabel="ETM ROC (m)")
    fig.colorbar(mesh, ax=list(axes), label="Full cost; display clipped above 0.006", shrink=.8)
    path = output / "capacity_probe_local_cost_map.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    figures.append(("Capacity probe and interpolation at a narrower cost scale", path))
    return figures


def main():
    from archive.MLP.direct_cost.dataset import prepare_data
    from scipy.spatial import Delaunay

    diagnostics = ROOT / "analysis/surrogate_diagnostics"
    original_dir = diagnostics / "outputs/direct_cost_run1"
    audit_dir = diagnostics / "outputs/direct_cost_run1_audit"
    summary = json.loads((original_dir / "summary.json").read_text())
    audit = json.loads((audit_dir / "summary.json").read_text())
    config = json.loads((ROOT / "archive/MLP/direct_cost/configs/run1.json").read_text())
    prepared = prepare_data(config)
    with np.load(original_dir / "predictions.npz", allow_pickle=False) as saved:
        original = {key: saved[key] for key in saved.files}
    with np.load(audit_dir / "predictions.npz", allow_pickle=False) as saved:
        audited = {key: saved[key] for key in saved.files}
    figures = _figures(prepared, original, audited, audit_dir / "figures")
    models, probe = summary["models"], audit["fits"]["capacity_probe"]
    main_names = [f"seed_{seed}" for seed in config["seeds"]]
    median_core_mae = float(np.median([models[name]["grid_core"]["mean_absolute_cost_error"] for name in main_names]))
    core_improvement = 1 - median_core_mae / models["stencil_run4_base"]["grid_core"]["mean_absolute_cost_error"]
    median_gap = float(np.median([models[name]["grid_ranking"]["selected_minimum"]["relative_gap_above_cached_best"] for name in main_names]))
    selected = probe["grid_ranking"]["selected_minimum"]
    point = np.asarray([[selected["itm_roc"], selected["etm_roc"]]])
    inside_hull = bool(Delaunay(prepared["train_inputs"]).find_simplex(point)[0] >= 0)

    md, markup = [BEGIN], [BEGIN, "<section>"]

    def heading(text):
        md.extend([f"## {text}", ""])
        markup.append(f"<h2>{html.escape(text)}</h2>")

    def paragraph(text):
        md.extend([text, ""])
        markup.append(f"<p>{html.escape(text)}</p>")

    def table(headers, rows):
        a, b = _table(headers, rows)
        md.extend([a, ""])
        markup.append(b)

    heading("Completed-run conclusions")
    paragraph(f"Direct-cost supervision improves numerical cost accuracy, but the matched-budget MLP is not yet reliable for choosing a design. Median core cost MAE is {median_core_mae:.6g}, a {core_improvement:.1%} reduction from stencil run4 base. Nevertheless, four of five seeds have negative core rank correlation and zero overlap with the best 50 cached designs. The median true-cost gap at the predicted minimum is {median_gap:.2%}.")
    paragraph("The fixed 64×64 backbone can fit these training labels closely: the separate extended probe reaches 2.70% mean training relative error and 3.25% core-grid relative error. Its global prediction still contains a false low-cost pocket. This run does not establish inadequate MLP capacity, and longer fitting alone does not establish a reliable optimizer surrogate.")
    table(["Model", "Core mean relative error", "Core rank correlation", "Top-50 overlap", "True-cost gap at predicted minimum"], [
        [name, f"{models[name]['grid_core']['mean_absolute_relative_cost_error']:.2%}",
         f"{models[name]['grid_core']['finite_subset_spearman']:.3f}",
         f"{models[name]['grid_ranking']['top_k_overlap_fraction']:.0%}",
         f"{models[name]['grid_ranking']['selected_minimum']['relative_gap_above_cached_best']:.3%}"]
        for name in main_names + ["linear_log_cost", "stencil_run4_base"]] + [[
            "capacity_probe (separate extended diagnostic)", f"{probe['grid_core']['mean_absolute_relative_cost_error']:.2%}",
            f"{probe['grid_core']['finite_subset_spearman']:.3f}", f"{probe['grid_ranking']['top_k_overlap_fraction']:.0%}",
            f"{selected['relative_gap_above_cached_best']:.3%}"]])
    paragraph("Core means the 697 stable cached points whose true Finesse cost is below 0.003. These truth-defined subsets diagnose error and local ordering; they cannot be used to restrict a real search without knowing the true costs. Gaps above compare candidates with the same eligible cached grid best, not with a newly simulated optimum or an online PSO result.")

    heading("What this says about the model and the data")
    paragraph("The main seeds are not accurate fits of the 80 training costs at their validation-selected epochs: mean training relative errors range from 37.1% to 165.2%. Four selected epochs lie between 942 and 969; seed 9305 retains epoch 53. It has the weakest absolute validation log-MSE but the best grid minimum (rank 9, gap 0.146%). Absolute calibration and correct local ordering are different properties; this seed is an exception, not evidence that the procedure works reliably.")
    paragraph("Linear interpolation of the same 80 training log-cost labels already reconstructs the low-cost region well: 2.52% core mean relative error, rank correlation 0.989, 92% top-50 overlap, and a 0.167% selected-minimum gap. The central samples contain useful information. This baseline is particularly favorable for this two-dimensional problem and does not imply equivalent performance in a larger design space.")
    paragraph("The true cost varies by only about 0.000536 across the core. The main models' median absolute core error, about 0.000530, is nearly as large as that entire variation. Thus a cost error that looks small on the full map can overwhelm the differences that determine the best design. Most main seeds reproduce cost magnitude much better than the stencil baseline while reversing part of this shallow basin.")
    paragraph("Data coverage is uneven: training costs span 0.002474 to 17.478, whereas validation costs span 0.002515 to 0.045477. There are 27 core training designs and only four core validation designs. A single aggregate validation log-MSE over 15 designs does not certify local ranking or eliminate underestimated pockets between labels. There are no exact training or validation coordinate matches on the cached grid.")

    heading("The capacity probe: better local fit, a false global minimum")
    paragraph("This probe changes two factors together: 5,000 epochs instead of 1,000, and zero weight decay instead of 0.0001. It selects epoch 4,964 by training loss. Its results show the effect of the combined diagnostic; they do not isolate the benefit of more epochs from the benefit of removing weight decay.")
    paragraph(f"Saved-checkpoint inference on all 1,946 stable grid points gives {probe['grid_core']['mean_absolute_relative_cost_error']:.2%} core mean relative error and {probe['grid_core']['finite_subset_spearman']:.3f} core rank correlation. However, its global predicted minimum is at ITM ROC {selected['itm_roc']:.3f} m and ETM ROC {selected['etm_roc']:.3f} m: predicted cost {selected['predicted_cost']:.8f}, cached Finesse cost {selected['cached_finesse_cost']:.8f}, gap {selected['relative_gap_above_cached_best']:.2%}, and true rank {selected['cached_true_cost_rank']}. The point is {'inside' if inside_hull else 'outside'} the training convex hull. This is a false pocket between samples, not a violation of the geometric stability filter.")
    paragraph("Validation errors are also uneven. The probe's mean relative error is 68.70%, but its median is only 6.74%. Two designs have errors of approximately 553% and 309%; the three largest errors account for 89.3% of the summed relative error. Describe this as good typical accuracy with remaining large failures, rather than uniformly poor validation predictions.")
    paragraph("Restricting the probe's search to the true core would give a 1.13% gap, but that is an oracle diagnostic requiring true costs. Its unrestricted 50.56% gap is the relevant result for selecting a design from model predictions alone.")

    heading("Recommended next experiment")
    paragraph("Keep the current backbone, data split, and direct log-cost target for the next offline control. Extend the five main seeds to a fixed 5,000-epoch budget while keeping weight decay at 0.0001 and retaining validation checkpoint selection. This isolates training budget from the zero-decay capacity probe. Save periodic checkpoints and monitor core-validation calibration and ranking alongside aggregate loss; with only four core validation designs, treat those regional measures as diagnostics rather than a well-established selection rule.")
    paragraph("Use the interpolation baseline and the existing grid as fixed development comparisons, and report every seed. If false pockets persist after convergence improves, test a separate local-ordering or region-weighted objective using training labels. Do not combine a new architecture, more data, and a new loss in the same comparison. A further PSO run is unlikely to diagnose this issue as clearly as the current offline tests.")

    heading("Verification and reproducibility")
    paragraph("All six completed fits passed independent source, split, checkpoint-hash, history, selection-score, and reloaded-inference checks. Each main fit has 1,000 epochs and 13,000 updates; the probe has 5,000 epochs and 65,000 updates. Original models, histories, prepared data, and cached-grid inputs were unchanged by this analysis. Additional capacity-grid predictions use existing weights only; no training, PSO, beam trace, or new Finesse simulation was performed.")
    paragraph("Regenerate the audit with the repository's ligoopt Python and -m analysis.surrogate_diagnostics.direct_cost_run_audit; then run -m analysis.surrogate_diagnostics.build_direct_cost_run1_report. The standard analysis/direct_cost_mlp.py --analyze-only command recreates the original metric report; rerun this builder afterward to restore these completed-run conclusions.")
    md.extend(["[Executed overview notebook](results_overview_direct_cost_run1.ipynb) · [Audit evidence](outputs/direct_cost_run1_audit/summary.json)", ""])
    markup.append("<p><a href='results_overview_direct_cost_run1.ipynb'>Executed overview notebook</a> · <a href='outputs/direct_cost_run1_audit/summary.json'>Audit evidence</a></p>")
    for caption, path in figures:
        heading(caption)
        relative = path.relative_to(diagnostics).as_posix()
        md.extend([f"![{caption}]({relative})", ""])
        image = base64.b64encode(path.read_bytes()).decode("ascii")
        markup.append(f"<img alt='{html.escape(caption)}' src='data:image/png;base64,{image}'>")
    heading("Original run tables and figures")
    md.extend([END, ""])
    markup.extend(["</section>", END])
    pattern = re.compile(re.escape(BEGIN) + ".*?" + re.escape(END) + r"\s*", re.S)
    md_path, html_path = diagnostics / "DIRECT_COST_RUN1_FINDINGS.md", diagnostics / "DIRECT_COST_RUN1_FINDINGS.html"
    text = pattern.sub("", md_path.read_text())
    title, remainder = text.split("\n", 1)
    md_path.write_text(title + "\n\n" + "\n".join(md) + remainder.lstrip("\n"))
    text = pattern.sub("", html_path.read_text())
    anchor = "<h1>Direct-cost MLP run1 findings</h1>"
    if anchor not in text:
        raise ValueError("The base report title changed; regenerate its standard report first.")
    html_path.write_text(text.replace(anchor, anchor + "\n" + "\n".join(markup), 1))
    print(f"Updated {md_path} and {html_path}")


if __name__ == "__main__":
    main()
