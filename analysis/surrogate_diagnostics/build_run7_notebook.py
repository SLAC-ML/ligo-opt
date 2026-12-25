"""Build the run7 overview, or supply the shared run7/run8 notebook layout.

Use the ligoopt Python executable and --execute to render saved diagnostics.
This does not launch production training, PSO, or optical power simulations.
"""

from __future__ import annotations

import argparse
import ast
import base64
import io
import json
import os
from pathlib import Path
import re
import sys
import time

from build_run6_notebook import build_notebook as build_run6_notebook
from build_run4_notebook import set_source, source


HERE = Path(__file__).resolve().parent
TARGET = HERE / "results_overview_run7.ipynb"


def replace_run_references(text, target_run, reference_run):
    """Replace run identities simultaneously, without changing numeric settings."""
    mapping = {5: reference_run, 6: target_run}
    return re.sub(
        r"(run|Run|RUN)( ?)([56])(?=$|[^0-9])",
        lambda match: f"{match[1]}{match[2]}{mapping[int(match[3])]}",
        text,
    )


def build_for_run(target_run, reference_run, delta_weight):
    notebook = build_run6_notebook()
    for cell in notebook["cells"]:
        set_source(cell, replace_run_references(source(cell), target_run, reference_run))
        cell["id"] = f"run{target_run}-{cell['id']}"
        if cell["cell_type"] == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
    cells = notebook["cells"]
    paired = target_run == 8
    change = (
        "Run 8 compares **λ = 10** with **λ = 1 in run 7**, with a common "
        "recorded PSO seed and per-round schedule. Both the training objective "
        "and joint checkpoint-selection objective apply the saved λ."
        if paired else
        "Run 7 repeats **λ = 1** with an explicitly seeded and recorded PSO "
        "random stream. Run 5 is a historical λ = 1 reference with no recorded "
        "PSO seed; run 7 versus run 5 is not a matched-seed experiment."
    )
    randomness = (
        "Runs 7 and 8 record PSO seed **1729** and round seeds **1730–1769**. "
        "The recorded seed schedule and driver seeding logic control PSO randomness, while "
        "different surrogate predictions can still produce different paths "
        "and feedback labels. Initial swarms and per-step draws were not archived "
        "for independent replay verification. This is one seed pair, not a distribution across seeds."
        if paired else
        "Run 7 records PSO seed **1729** and round seeds **1730–1769**. Run 5 "
        "does not record a corresponding PSO seed, so observed online differences "
        "from run 5 include search randomness. Run 8 supplies the intended "
        "matched-seed λ = 10 comparison."
    )
    set_source(cells[0], f"""# Surrogate diagnostics: run {target_run} results overview

Run all cells with the **ligoopt** Python kernel to refresh tables and figures
from saved CSV/JSON diagnostics in `analysis/surrogate_diagnostics/outputs/`.
This notebook reads saved artifacts; it does not train models, launch PSO, or
run Finesse power simulations.

{change}

{randomness}

The NN predicts log-power from ITM ROC, ETM ROC, Re(q), and Im(q). Production
uses `nominal_delta`: nominal log-power loss plus λ times scaled signed
power-difference loss. The fixed initial-training scale is
**s = 8.925197088 W**. Initial labels, normalization, and split are shared.
The legacy `validation_loss` field remains all-row power loss. The actual
checkpoint-selection field is `selection_score`; saved `best_epoch` metadata
defines the selected epoch, even if a different power-loss minimum is present.

This notebook separates held-out initial validation, original predictions made
before each online feedback update, and replay of saved checkpoints. Feedback
replay can include training exposure. Both feedback cohorts are evaluated
separately with their own saved labels, and each difference error is compared
with a flat (zero-difference) baseline on those labels. Sign accuracy is
undefined when no true response exceeds the saved significance threshold.

The diagnostic five-group `paired` fits use an older per-row log-power plus
signed-difference objective with **λ = 1**. They are reconstruction and transfer
diagnostics, not production λ ablations. Warm fits can retain their starting
checkpoint at epoch 0. Fresh transfer predictions may fail far outside the
local fitting support; signed logarithmic axes preserve extreme finite values.

See the [run {reference_run} notebook](results_overview_run{reference_run}.ipynb)
and [run {target_run} findings](RUN{target_run}_FINDINGS.html). Source hashes,
conditions, and complete records remain available below.
""")
    set_source(cells[1], source(cells[1]).replace("RUN_NUMBER = 6", f"RUN_NUMBER = {target_run}"))
    set_source(cells[5], f"""## Data coverage and label audit

The audit includes invalid fixed-q groups and zero-output labels. A zero label
alone does not distinguish geometric instability from solver or lock failure.
Runs {reference_run} and {target_run} share the initial five-row groups
(nominal, ITM+, ITM−, ETM+, ETM−), but online feedback designs can differ.
No stability filtering or g-factor objective change is part of these runs.

ROC and nominal q coverage panels share the full `run{target_run}_audit` axis
ranges, so selected feedback coverage can be assessed against complete coverage.
The narrow center band is read from the saved loss configuration.
""")
    set_source(cells[9], f"""## Run {target_run}: held-out validation and original online optimization

{change}

{randomness}

The [written findings](RUN{target_run}_FINDINGS.md) and
[HTML overview](RUN{target_run}_FINDINGS.html) report actual observed metrics.
Each original online run is measured on its own selected designs. A run that
visits smaller true perturbation responses can have lower absolute difference
error without learning a better response; the flat-response baseline provides
the same-label comparison. An empty significant-sign cohort has no accuracy.

`base_on_initial` preserves each checkpoint's saved split metadata. Full
`validation` covers **20 initial groups** and `validation_valid_fixed_q` retains
**15 groups**. They are excluded from weight updates, but used for checkpoint
selection, so they are validation rather than an independent test.
Round-40 replay on feedback may include previously trained labels. Original
online logs instead record predictions before that round's feedback was seen.
""")
    set_source(cells[10], source(cells[10]) + f"""
selection_controls_dir = OUTPUTS_DIR / 'run{target_run}_selection_audit'
for controls_name in ('matched_seed_controls.json', 'normalization_controls.json'):
    controls_path = selection_controls_dir / controls_name
    if controls_path.exists():
        json_panel(f'Experimental controls: {{controls_name}}', read_json(controls_path))
""")
    set_source(cells[11], f"""## Experiment conditions and comparable results

Fresh five-group fits use local normalization. Warm fits start from run
{target_run}'s round-40 checkpoint and reuse its normalization. Initialization
and normalization change together, so their effects cannot be separated by
this comparison. The diagnostic `paired` variant uses **λ = 1** with per-row
log-power plus difference loss. Production instead uses nominal-only direct
power supervision plus difference loss with **λ = {delta_weight:g}**. Its fixed
production scale can differ from the local diagnostic scale. Read the saved
conditions rather than treating these as the same objective.

Warm runs include their starting checkpoint as the epoch-0 selection candidate;
a saved `best_epoch = 0` means no trained epoch improved its monitored score.
The selected checkpoint is used in all summary and prediction tables.

Transfer evaluations use the **fresh center-focused and paired diagnostic
fits**, on 35 feedback groups excluded from their five-group fitting data.
Warm results measure reconstruction only: their production starting checkpoint
has already seen feedback. Both fitting and transfer groups were adaptively
collected by PSO. Transfer extends beyond the narrow fitting support and
measures extrapolation within that collection process, not a separate test
distribution. Source hashes and normalization-support records document scope.

Extreme finite extrapolation predictions remain visible with signed logarithmic
axes where needed; they are not clipped or attributed to production behavior.
""")
    set_source(cells[16], """## Diagnostic fitting trajectories and selected checkpoints

Solid curves show training and dashed curves show the monitored split. Dotted
lines mark the selected diagnostic epoch, including epoch 0 if the warm start
was retained. These are tiny five-group reconstruction fits. Their `paired`
objective has per-row log-power supervision and λ = 1; the plotted paired loss
is the raw component. Production histories and their own saved λ appear below.
""")
    set_source(cells[18], f"""## Production base-training trajectories and actual selected epochs

Run {reference_run} uses λ = 1 and run {target_run} uses λ = {delta_weight:g},
with the same fixed **s = 8.925197088 W**. Both use nominal log-power plus
weighted difference loss and select the lowest joint validation score.
`validation_loss` still means all-row power loss. Joint selection is
`validation_nominal_loss + λ × validation_delta_loss`; saved delta components
are raw, so these component plots apply each checkpoint's saved λ exactly once.
Objectives with different λ do not share one model-ranking scale.

Dotted lines use actual saved `best_epoch` metadata. The table additionally
shows minima among recorded history rows, which need not include every epoch
examined by production selection. Full curves cover all 20 initial validation
groups; the 15-group valid-fixed-q subset is evaluated separately above.
Equal selected epochs do not imply equal model weights or online trajectories.
""")
    set_source(cells[20], f"""## Checkpoint-selection audit across base training and feedback rounds

The audit checks actual saved epochs and selection scores against each stage's
saved objective. The weighted difference contribution is **λ × raw delta
loss**; its share divides that weighted value by the joint score. Raw delta
loss and λ are also retained in complete tables.

All-row power-loss minima represent a different selection criterion. Any
λ = 1 versus λ = 10 minima are rerankings **within a realized training history**,
not alternate weight updates or replay of an alternate online run. The audit
records actual agreement and disagreements without inferring model equality
from epoch equality. Later stages use adaptively collected feedback data.
""")
    set_source(cells[21], source(cells[21]).replace(
        f"in ('6', 'run{target_run}')", f"in ('{target_run}', 'run{target_run}')",
    ).replace(
        "Lowest nominal + 10 × delta objective",
        f"Lowest nominal + {delta_weight:g} × delta objective",
    ).replace(
        "        axes[0].set_yscale('symlog', linthresh=1e-7)",
        """        axes[0].set_yscale('symlog', linthresh=1e-7)
        # Keep quantitative ticks visible when both components lie within one decade.
        from matplotlib.ticker import FuncFormatter, SymmetricalLogLocator
        axes[0].yaxis.set_major_locator(SymmetricalLogLocator(
            linthresh=1e-7, base=10, subs=(1, 2, 5)))
        axes[0].yaxis.set_major_formatter(FuncFormatter(lambda value, position: f'{value:.3g}'))""",
    ))
    # Make epoch-0 retention visible without requiring inspection of long JSON panels.
    set_source(cells[12], source(cells[12]) + """
selected_fit_rows = []
for run_id, run in runs.items():
    if not run['history']:
        continue
    selected_fit_rows.append({
        'run_id': run_id,
        'best_epoch': run['metrics'].get('best_epoch'),
        'starting_checkpoint_retained': run['metrics'].get('best_epoch') == 0,
        'initial_checkpoint': run['config'].get('initial_checkpoint'),
        'monitor_split': run['metrics'].get('monitor_split'),
        'objective_variant': run['tags']['variant'],
    })
table(selected_fit_rows, title='Selected local-fit checkpoint, including retained epoch 0')
""")
    notebook["metadata"].pop("run6_refresh", None)
    notebook["metadata"]["language_info"]["version"] = sys.version.split()[0]
    notebook["metadata"][f"run{target_run}_refresh"] = {
        "source_notebook": "results_overview_run6.ipynb",
        "source_builder": "build_run6_notebook.py",
        "python": sys.executable,
        "command": f"/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_run{target_run}_notebook.py --execute",
        "production_delta_weight": delta_weight,
        "reference_run": reference_run,
        "reference_delta_weight": 1.0,
        "production_delta_scale_w": 8.92519708813148,
        "pso_seed": 1729,
        "round_pso_seeds": list(range(1730, 1770)),
        "matched_pso_seed_comparison": paired,
    }
    for index, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            ast.parse(source(cell), filename=f"run{target_run} cell {index}")
    return notebook


def build_notebook():
    return build_for_run(7, 5, 1.0)


def execute_notebook(notebook, target=TARGET):
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.display import Image, display
    from IPython.utils.capture import capture_output

    shell = InteractiveShell.instance()

    def show_figures(*args, **kwargs):
        for number in plt.get_fignums():
            figure = plt.figure(number)
            buffer = io.BytesIO()
            figure.savefig(buffer, format="png", bbox_inches="tight")
            display(Image(data=buffer.getvalue()))

    plt.show = show_figures
    execution_count = 0
    started = time.monotonic()
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        execution_count += 1
        print(f"Executing cell {index} ({execution_count})", flush=True)
        with capture_output(stdout=True, stderr=True, display=True) as captured:
            result = shell.run_cell(source(cell), store_history=True)
        cell["execution_count"] = execution_count
        outputs = []
        for name, content in [("stdout", captured.stdout), ("stderr", captured.stderr)]:
            if content:
                outputs.append({"output_type": "stream", "name": name, "text": content})
        for output in captured.outputs:
            data = {
                mime: base64.b64encode(value).decode("ascii") if isinstance(value, bytes) else value
                for mime, value in output.data.items()
            }
            outputs.append({"output_type": "display_data", "data": data, "metadata": output.metadata or {}})
        error = result.error_before_exec or result.error_in_exec
        if error is not None:
            outputs.append({"output_type": "error", "ename": type(error).__name__,
                            "evalue": str(error), "traceback": [str(error)]})
        cell["outputs"] = outputs
        if error is not None:
            target.write_text(json.dumps(notebook, indent=1) + "\n")
            raise RuntimeError(f"Notebook cell {index} failed: {error}") from error
    print(f"Executed {execution_count} code cells in {time.monotonic() - started:.1f}s", flush=True)
    refresh_key = next(key for key in notebook["metadata"] if key.endswith("_refresh"))
    notebook["metadata"][refresh_key]["executed_code_cells"] = execution_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Execute all cells and save tables and figures.")
    args = parser.parse_args()
    notebook = build_notebook()
    if args.execute:
        execute_notebook(notebook)
    TARGET.write_text(json.dumps(notebook, indent=1) + "\n")
    print(TARGET)


if __name__ == "__main__":
    main()
