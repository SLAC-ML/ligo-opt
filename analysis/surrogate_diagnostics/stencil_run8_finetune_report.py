"""Render the saved, offline round-1 training check as standalone HTML.

This module only reads JSON/NPZ evidence and writes report artifacts. It does
not load model checkpoints, train a network, run PSO, or call Finesse.
"""

from __future__ import annotations

import argparse
import base64
import csv
from html import escape
import json
import math
import os
from pathlib import Path
from urllib.parse import quote


POINTS = ("incumbent", "candidate")
LABELS = {"incumbent": "Best known point", "candidate": "Selected upper-edge point"}
COLORS = {"incumbent": "#146f64", "candidate": "#c56612"}


def _number(value, digits=7):
    if value is None:
        return "not available"
    return f"{float(value):.{digits}g}"


def _relative_link(path, report):
    return escape(quote(os.path.relpath(path, report.parent), safe="/"), quote=True)


def _save_figure(fig, output, name):
    paths = {}
    for suffix in ("png", "pdf"):
        path = output / f"{name}.{suffix}"
        fig.savefig(path, dpi=170, bbox_inches="tight")
        paths[suffix] = path
    return paths


def _correct_order(record, truth):
    actual_difference = truth["candidate"]["cost"] - truth["incumbent"]["cost"]
    predicted_difference = (record["points"]["candidate"]["cost"]
                            - record["points"]["incumbent"]["cost"])
    return ((actual_difference > 0 and predicted_difference > 0)
            or (actual_difference < 0 and predicted_difference < 0)
            or (actual_difference == 0 and predicted_difference == 0))


def _figures(output, evidence):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    import numpy as np

    records = evidence["epochs"]
    epochs = [record["epoch"] for record in records]
    selected = evidence["selected_epoch"]
    truth = evidence["truth"]
    figures = []

    def mark_selected(ax):
        ax.axvline(selected, color="#46536b", linestyle=":", linewidth=1.4,
                   label=f"Version kept by original rule: {selected}")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=.18)

    fig, ax = plt.subplots(figsize=(10, 5.1), constrained_layout=True)
    for point in POINTS:
        values = [record["points"][point]["cost"] for record in records]
        ax.plot(epochs, values, marker="o", markersize=3, color=COLORS[point],
                label=f"NN: {LABELS[point].lower()}")
        ax.axhline(truth[point]["cost"], color=COLORS[point], linestyle="--",
                   label=f"Finesse: {LABELS[point].lower()}")
    mark_selected(ax)
    ax.set(xlabel="Training passes (0 = before this round's training)",
           ylabel="Cost (lower is better)",
           title="Does training move the predicted costs toward Finesse?")
    ax.legend(fontsize=8, ncols=2)
    figures.append(("cost_history", _save_figure(fig, output, "cost_history")))
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), sharex=True, constrained_layout=True)
    for row, point in enumerate(POINTS):
        for col, (field, title) in enumerate((("power_cost", "Nominal-power contribution"),
                                              ("response_cost", "Perturbation contribution"))):
            ax = axes[row, col]
            ax.plot(epochs, [record["points"][point][field] for record in records],
                    marker="o", markersize=3, color=COLORS[point], label="NN")
            ax.axhline(truth[point][field], color="#222", linestyle="--", label="Finesse")
            mark_selected(ax)
            ax.set(title=f"{LABELS[point]}: {title.lower()}", ylabel="Contribution to total cost")
            if row == 1:
                ax.set_xlabel("Training passes")
            if row == 0 and col == 0:
                ax.legend(fontsize=8)
    figures.append(("cost_parts", _save_figure(fig, output, "cost_parts")))
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8.2), sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [2, 2, 1]})
    validation = [record["validation_score"] for record in records]
    axes[0].plot(epochs, validation, marker="o", markersize=3, color="#3867a5",
                 label="Original validation score")
    eligible = [record for record in records if record.get("production_eligible", False)]
    axes[0].scatter([record["epoch"] for record in eligible],
                    [record["validation_score"] for record in eligible],
                    facecolors="none", edgecolors="#151b29", s=65,
                    label="Versions eligible to be kept")
    axes[0].set(ylabel="Original validation score\n(lower is better)",
                title="The version-selection score and cost accuracy are different checks")
    axes[0].legend(fontsize=8)
    for point in POINTS:
        axes[1].plot(epochs, [record["points"][point]["cost_abs_error"] for record in records],
                     marker="o", markersize=3, color=COLORS[point], label=LABELS[point])
    axes[1].set_ylabel("Absolute cost error\n(lower is better)")
    axes[1].legend(fontsize=8)
    correct = [_correct_order(record, truth) for record in records]
    axes[2].scatter(epochs, [int(value) for value in correct],
                    c=["#146f64" if value else "#ba3145" for value in correct], s=32)
    axes[2].set(yticks=[0, 1], yticklabels=["Wrong order", "Correct order"], ylim=(-.35, 1.35),
                xlabel="Training passes (0 = incoming model)")
    for ax in axes:
        mark_selected(ax)
    figures.append(("selection_check", _save_figure(fig, output, "selection_check")))
    plt.close(fig)

    map_path = output / "local_maps.npz"
    if map_path.is_file():
        with np.load(map_path, allow_pickle=False) as maps:
            itm = np.asarray(maps["itm_axis"], dtype=float)
            etm = np.asarray(maps["etm_axis"], dtype=float)
            actual = np.asarray(maps["truth_cost"], dtype=float)
            predictions = np.asarray(maps["predicted_costs"], dtype=float)
            map_epochs = np.asarray(maps["epochs"], dtype=int)
        if actual.shape != (len(itm), len(etm)):
            raise ValueError("local_maps.npz truth_cost must use ITM-major ordering")
        if predictions.shape != (len(map_epochs), len(itm), len(etm)):
            raise ValueError("local_maps.npz predicted_costs has an incompatible shape")
        chosen_epochs = list(dict.fromkeys([0, selected, int(map_epochs[-1])]))
        chosen_epochs = [epoch for epoch in chosen_epochs if epoch in map_epochs]
        arrays = [actual] + [predictions[int(np.where(map_epochs == epoch)[0][0])]
                              for epoch in chosen_epochs]
        finite = np.concatenate([array[np.isfinite(array)] for array in arrays])
        if not finite.size:
            raise ValueError("No finite local-map costs")
        fig, axes = plt.subplots(1, len(arrays), figsize=(4 * len(arrays), 4.4),
                                 sharex=True, sharey=True, constrained_layout=True,
                                 squeeze=False)
        titles = ["Cached Finesse costs"] + [f"NN after {epoch} passes" for epoch in chosen_epochs]
        for ax, array, title in zip(axes.flat, arrays, titles):
            mesh = ax.pcolormesh(itm, etm, np.ma.masked_invalid(array.T), shading="auto",
                                 cmap="viridis", vmin=float(finite.min()), vmax=float(finite.max()))
            for point, marker in (("incumbent", "*"), ("candidate", "o")):
                ax.scatter(*truth[point]["params"], marker=marker, s=75,
                           color=COLORS[point], edgecolors="white", linewidths=.8)
            ax.set(title=title, xlabel="ITM ROC (m)")
        axes[0, 0].set_ylabel("ETM ROC (m)")
        fig.colorbar(mesh, ax=list(axes.flat), label="Cost; same color scale in every panel", shrink=.8)
        figures.append(("local_cost_maps", _save_figure(fig, output, "local_cost_maps")))
        plt.close(fig)
    return figures


def _export_csv(output, evidence):
    path = output / "epoch_check.csv"
    fields = ["epoch", "production_eligible", "validation_score", "training_score",
              "newest_loss", "incumbent_loss", "correct_cost_order"]
    point_fields = ("nominal_power", "power_cost", "response_cost", "cost",
                    "nominal_abs_error", "response_mae", "cost_abs_error")
    fields += [f"{point}_{field}" for point in POINTS for field in point_fields]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in evidence["epochs"]:
            row = {field: record.get(field) for field in fields[:6]}
            row["correct_cost_order"] = _correct_order(record, evidence["truth"])
            row.update({f"{point}_{field}": record["points"][point].get(field)
                        for point in POINTS for field in point_fields})
            writer.writerow(row)
    return path


def _findings(evidence):
    records = evidence["epochs"]
    before = next(record for record in records if record["epoch"] == 0)
    kept = next(record for record in records if record["epoch"] == evidence["selected_epoch"])
    truth = evidence["truth"]
    actual_gap = truth["candidate"]["cost"] - truth["incumbent"]["cost"]
    if actual_gap > 0:
        relation = (f"Finesse says the selected upper-edge point is worse by {_number(actual_gap)} "
                    f"({100 * actual_gap / truth['incumbent']['cost']:.2f}% higher cost).")
    elif actual_gap < 0:
        relation = (f"Finesse says the selected upper-edge point is better by {_number(-actual_gap)} "
                    f"({-100 * actual_gap / truth['incumbent']['cost']:.2f}% lower cost).")
    else:
        relation = "The saved Finesse costs of these two points are equal."
    correct_epochs = [record["epoch"] for record in records if _correct_order(record, truth)]
    if not correct_epochs:
        order = "None of the inspected versions puts these two points in the correct cost order."
    else:
        order = ("The inspected versions with the correct cost order are training passes "
                 + ", ".join(map(str, correct_epochs)) + ".")
    kept_order = ("The version kept by the original rule ranks the two points correctly."
                  if _correct_order(kept, truth) else
                  "The version kept by the original rule still ranks the two points incorrectly.")
    messages = [relation, kept_order, order]
    best_candidate = min(records, key=lambda record: record['points']['candidate']['cost_abs_error'])
    best_incumbent = min(records, key=lambda record: record['points']['incumbent']['cost_abs_error'])
    if best_candidate['epoch'] == best_incumbent['epoch']:
        messages.append(f"Pass {best_candidate['epoch']} gives the closest costs at both examined points, "
                        "but closer costs alone do not guarantee the correct order.")
    for point in POINTS:
        old = before["points"][point]["cost_abs_error"]
        new = kept["points"][point]["cost_abs_error"]
        direction = "falls" if new < old else "rises" if new > old else "stays unchanged"
        messages.append(f"At the {LABELS[point].lower()}, absolute cost error {direction}: "
                        f"{_number(old)} before training → {_number(new)} in the kept version.")
    selected_candidate = kept["points"]["candidate"]
    contribution_errors = {
        "nominal-power contribution": abs(selected_candidate["power_cost"] - truth["candidate"]["power_cost"]),
        "perturbation contribution": abs(selected_candidate["response_cost"] - truth["candidate"]["response_cost"]),
    }
    bigger = max(contribution_errors, key=contribution_errors.get)
    messages.append(f"At the selected point, the larger contribution error in the kept version is the {bigger} "
                    f"({_number(contribution_errors[bigger])}). Signed errors in the two contributions can offset each other.")
    response_shares = []
    for point in POINTS:
        predicted = kept['points'][point]
        actual = truth[point]
        main_error = abs(predicted['power_cost'] - actual['power_cost'])
        change_error = abs(predicted['response_cost'] - actual['response_cost'])
        response_shares.append(change_error / (main_error + change_error) if main_error + change_error else 0)
    messages.append(f"At both points, errors in the small power changes caused by ROC perturbations account for "
                    f"at least {100 * min(response_shares):.1f}% of the combined error in the two cost contributions. "
                    "Learning those small changes accurately is the main weakness shown by this check.")
    best_with_start = min([record for record in records if record['epoch'] == 0
                          or record['epoch'] in evidence['production_eligible_epochs']],
                         key=lambda record: record['validation_score'])
    if best_with_start['epoch'] == kept['epoch']:
        messages.append("Allowing the code to keep the starting NN would not change this round's choice: "
                        "the kept version scores better on the existing validation check.")
    eligible = [record for record in records if record["epoch"] in evidence["production_eligible_epochs"]]
    lowest_score = min(eligible, key=lambda record: record["validation_score"])
    if lowest_score["epoch"] == kept["epoch"]:
        messages.append("The kept version has the lowest original validation score among the versions eligible to be kept.")
    else:
        messages.append(f"In this replay, the lowest original validation score among eligible versions is at pass "
                        f"{lowest_score['epoch']}; this differs from the recorded selection at pass {kept['epoch']}.")
    return messages


def build_report(output_dir, report_path):
    """Create HTML, PNG/PDF figures, and CSV from output_dir/evidence.json.

    PNG figures are embedded in HTML, so the HTML remains readable when copied
    on its own. Download links point to the adjacent evidence and export files.
    """
    output = Path(output_dir).resolve()
    report = Path(report_path).resolve()
    evidence_path = output / "evidence.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    records = sorted(evidence["epochs"], key=lambda record: record["epoch"])
    evidence["epochs"] = records
    if not records or records[0]["epoch"] != 0:
        raise ValueError("The report requires epoch 0 as the before-training comparison")
    if evidence["selected_epoch"] not in [record["epoch"] for record in records]:
        raise ValueError("The selected epoch must be present in the evidence")
    for record in records:
        for point in POINTS:
            for field in ("cost", "power_cost", "response_cost", "cost_abs_error"):
                if not math.isfinite(record["points"][point][field]):
                    raise ValueError(f"Nonfinite {field} at epoch {record['epoch']}")
    figures = _figures(output, evidence)
    csv_path = _export_csv(output, evidence)
    report.parent.mkdir(parents=True, exist_ok=True)
    selected = next(record for record in records if record["epoch"] == evidence["selected_epoch"])
    initial = records[0]
    exact = evidence.get("exact_replay", {})
    identical = (exact.get("selected_weights_equal", False)
                 and exact.get("history_max_abs_difference") == 0
                 and exact.get("history_lengths_equal", False)
                 and evidence.get('original_selected_epoch', evidence['selected_epoch']) == evidence['selected_epoch'])
    replay_note = ("The kept model's weights exactly match the saved run8 round-1 weights."
                   if identical else
                   "The repeated training does not exactly match the saved round-1 weights. Treat its training curves as a comparable replay, not an exact reconstruction of the original training path.")
    preserved = evidence.get("source_artifacts_preserved", False)
    preservation_note = ("Source-file hashes were checked after the replay; the original model and data files are unchanged."
                         if preserved else
                         "Source preservation was not confirmed in this evidence file; inspect the file hashes before relying on that claim.")
    counts = evidence.get("cohort_counts", {})
    rows = []
    for point in POINTS:
        rows.append("<tr>" + "".join(f"<td>{escape(value)}</td>" for value in (
            LABELS[point], _number(evidence["truth"][point]["cost"]),
            _number(initial["points"][point]["cost"]),
            _number(selected["points"][point]["cost"]),
            _number(initial["points"][point]["cost_abs_error"]),
            _number(selected["points"][point]["cost_abs_error"]))) + "</tr>")
    captions = {
        "cost_history": ("Dashed lines are the actual Finesse costs. Solid lines are NN predictions with dropout disabled. "
                         "The vertical dotted line marks the version kept by the original rule. Being close to Finesse matters; "
                         "the lower of the two NN curves shows which of these points the NN would prefer."),
        "cost_parts": ("Total cost is the sum of these two contributions. The nominal-power contribution is 0.5 divided by "
                       "nominal power. The perturbation contribution is 0.5 times the sum of the four absolute power changes, "
                       "each divided by its ROC step. Separating them shows which part causes the cost error."),
        "selection_check": ("The top panel is the original power/response validation score; the middle panel measures cost "
                            "accuracy at these two points. They have different units and cannot be compared numerically. "
                            "The last panel asks only which of the two points the NN considers better. This is not a test of the whole search region."),
        "local_cost_maps": ("All panels use the same color scale. The star marks the best known point and the circle the selected point. "
                            "These saved Finesse grid values have already been examined, so they are development evidence, not an independent final test. "
                            "No new Finesse calculations were made for these maps."),
    }
    figure_html = []
    for name, paths in figures:
        encoded = base64.b64encode(paths["png"].read_bytes()).decode("ascii")
        figure_html.append(f'<figure><img src="data:image/png;base64,{encoded}" alt="{escape(name.replace("_", " "))}">'
                           f'<figcaption>{escape(captions[name])} '
                           f'<a href="{_relative_link(paths["pdf"], report)}">Download PDF</a> · '
                           f'<a href="{_relative_link(paths["png"], report)}">Download PNG</a></figcaption></figure>')
    findings = "".join(f"<li>{escape(message)}</li>" for message in _findings(evidence))
    history_rows = []
    for record in records:
        values = (str(record["epoch"]), "Yes" if record.get("production_eligible") else "No",
                  _number(record["validation_score"]),
                  _number(record["points"]["candidate"]["cost_abs_error"]),
                  _number(record["points"]["incumbent"]["cost_abs_error"]),
                  "Correct" if _correct_order(record, evidence["truth"]) else "Wrong")
        history_rows.append("<tr>" + "".join(f"<td>{escape(value)}</td>" for value in values) + "</tr>")
    provenance = "".join(f"<tr><td><code>{escape(str(path))}</code></td><td><code>{escape(str(digest))}</code></td></tr>"
                         for path, digest in evidence.get("sources", {}).items())
    settings = escape(json.dumps(evidence.get("training_settings", {}), indent=2, sort_keys=True))
    html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Run8: does the NN learn from one new Finesse result?</title>
<style>
:root{{color-scheme:light;--ink:#1f2937;--muted:#566273;--border:#dce3e9}}
body{{margin:0;background:#f3f6f9;color:var(--ink);font:16px/1.62 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
main{{max-width:1120px;margin:32px auto;padding:30px 38px 44px;background:white;border:1px solid var(--border);border-radius:12px}}
h1{{font-size:2rem;line-height:1.2;max-width:880px}}h2{{font-size:1.35rem;margin-top:34px}}p,li{{max-width:1000px}}
a{{color:#1b5894}}.subtitle,figcaption{{color:var(--muted)}}.notice{{padding:14px 18px;background:#edf3f9;border-left:4px solid #3867a5;margin:22px 0}}
.warning{{background:#fff7e7;border-color:#c7801a}}figure{{margin:30px 0;padding:14px;border:1px solid var(--border);border-radius:8px}}img{{width:100%;height:auto;display:block}}
figcaption{{font-size:.9rem;margin-top:10px}}table{{width:100%;border-collapse:collapse;font-size:.9rem}}th,td{{padding:10px;text-align:left;border-bottom:1px solid var(--border)}}th{{background:#edf2f6}}
.table-wrap{{overflow-x:auto}}code{{font-size:.82rem;overflow-wrap:anywhere}}pre{{padding:16px;background:#f5f7f9;overflow:auto;font-size:.85rem}}details{{margin:24px 0}}summary{{cursor:pointer;font-weight:600}}
@media(max-width:650px){{main{{padding:18px;margin:10px}}h1{{font-size:1.6rem}}figure{{padding:4px}}th,td{{padding:7px}}}}
</style></head><body><main>
<p class="subtitle">Run8 · one completed round repeated using saved Finesse labels</p>
<h1>Does the NN learn from one new Finesse result?</h1>
<p>This check follows the NN before and after each training pass in round {evidence['round']}. It compares the best known point with the selected upper-edge point, using their actual saved Finesse results.</p>
<div class="notice{' warning' if not identical else ''}"><strong>Replay check.</strong> {escape(replay_note)} Maximum weight difference: {_number(exact.get('max_abs_parameter_difference'))}; maximum saved-history difference: {_number(exact.get('history_max_abs_difference'))}.</div>
<h2>What the saved results show</h2><ul>{findings}</ul>
<div class="table-wrap"><table><thead><tr><th>Point</th><th>Actual Finesse cost</th><th>NN cost before training</th><th>NN cost in kept version</th><th>Cost error before</th><th>Cost error in kept version</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<h2>Follow the predictions during training</h2>{''.join(figure_html)}
<h2>How to interpret this check</h2>
<p>The NN learned some of the new Finesse information, but its predictions of the small power changes remained too inaccurate to choose correctly between these two points. The cost depends strongly on those changes. Keeping a different training pass alone does not fix the wrong order in this round.</p>
<p>If the two point predictions become accurate but the original rule keeps a less accurate version, version selection deserves attention. If none of the versions predicts their costs accurately, simply keeping a different version cannot solve that error: the training itself needs investigation. Good predictions at these two points also do not establish good predictions between them.</p>
<p>The original rule can keep only passes {escape(', '.join(map(str, evidence['production_eligible_epochs'])))}. It chooses using the original validation score, which measures nominal-power and power-change errors rather than central cost ranking. Pass 0 is the incoming NN and is plotted for comparison; the original rule does not consider keeping it.</p>
<p>This is one round, so it cannot establish how every feedback round behaves or prove that a proposed training change will improve PSO. The check uses {counts.get('training_designs', 'the saved')} training designs and {counts.get('validation_designs', 'the saved')} validation designs, including {counts.get('newest_designs', 1)} newly selected design. No new Finesse calculations or PSO search were run. {escape(preservation_note)}</p>
<h2>Saved evidence</h2>
<p><a href="{_relative_link(evidence_path, report)}">Full evidence (JSON)</a> · <a href="{_relative_link(csv_path, report)}">Per-pass numbers (CSV)</a>. Figures are embedded in this HTML; download links require the accompanying output files.</p>
<details><summary>All inspected training passes</summary><div class="table-wrap"><table><thead><tr><th>Pass</th><th>Eligible to be kept</th><th>Original validation score</th><th>Selected-point cost error</th><th>Best-point cost error</th><th>Cost order</th></tr></thead><tbody>{''.join(history_rows)}</tbody></table></div></details>
<details><summary>Training settings</summary><p>Device: {escape(str(evidence.get('device', 'not recorded')))}.</p><pre>{settings}</pre></details>
<details><summary>Source files and SHA-256 hashes</summary><div class="table-wrap"><table><thead><tr><th>Source file</th><th>SHA-256</th></tr></thead><tbody>{provenance}</tbody></table></div></details>
</main></body></html>'''
    report.write_text(html, encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Directory containing evidence.json")
    parser.add_argument("--report", type=Path, help="Destination standalone HTML")
    args = parser.parse_args()
    destination = args.report or args.output_dir / "report.html"
    print(build_report(args.output_dir, destination))
