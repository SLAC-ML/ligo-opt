"""Build the run5 notebook from the run4 analysis layout and saved artifacts.

Run with /home/xuesi.ma/.conda/envs/ligoopt/bin/python and --execute to refresh
rich tables and PNG figures. This script reads saved diagnostics; it does not
launch production training, PSO, or optical power simulations.
"""

from __future__ import annotations

import argparse
import ast
import base64
import io
import json
import os
from pathlib import Path
import sys
import time

from build_run4_notebook import build_notebook as build_run4_notebook
from build_run4_notebook import make_cell, set_source, source


HERE = Path(__file__).resolve().parent
TARGET = HERE / "results_overview_run5.ipynb"


INTRO = """# Surrogate diagnostics: run 5 results overview

Run all cells using the Python kernel from **ligoopt** to refresh this report
from saved files in `analysis/surrogate_diagnostics/outputs/`. Open the notebook
from the repository root or this directory. Refreshing reads CSV/JSON artifacts;
it does not train models or launch Finesse power simulations.

Run 5 tests **checkpoint selection**. Both runs 4 and 5 train with
`nominal_delta`: nominal log-power supervision plus signed power-difference
supervision, with the same fixed training-derived difference scale. Run 4 saves
the epoch with the lowest all-row validation power loss. Run 5 saves the epoch
with the lowest validation nominal-power-plus-difference objective in base
training and every feedback round. The legacy `validation_loss` field remains
all-row power loss; the run 5 selection field is `selection_score`.

The initial data are copied from run 4, preserving labels, geometry, and split.
The training objective and budgets stay matched; subsequent feedback designs
depend on each run's selected models and online search. This notebook covers
data and inference-feature audits, held-out validation, original production
training, online PSO, checkpoint replay, five-group reconstruction and transfer,
signed responses, and source provenance.

The diagnostic `paired` tiny-fit variants use the older per-row log-power plus
difference objective. Their training reconstruction is distinct from production
`nominal_delta`. Feedback checkpoint replay can include prior online training
exposure; it does not establish held-out generalization.

Only run 5 artifact folders are included. Run 4 checkpoints are reference
baselines within matched comparisons. See the [run 4 notebook](results_overview_run4.ipynb)
and the [run 5 findings overview](RUN5_FINDINGS.html). Figures can optionally be
exported as PNG files.
"""


COMPARISON_INTRO = """## Run 5: checkpoint selection, held-out validation, and online optimization

The [written findings](RUN5_FINDINGS.md) and [HTML overview](RUN5_FINDINGS.html)
separate the matched initial-design comparison, original online PSO decisions,
and later checkpoint replay. Run 5 copies run 4's initial data and retains the
same production nominal-plus-difference training objective. The intended
experimental change is the checkpoint-selection criterion, including during
feedback fine-tuning. PSO randomness can produce different online visits even
before the two rules select different epochs. The saved runs have no recorded
common PSO seed; their online cost difference cannot be assigned solely to
checkpoint selection. The base checkpoint tensors are identical, and the
selection audit identifies when the two rule minima first diverge.

`base_on_initial` preserves each model's original split metadata. Both the full
`validation` cohort of 20 groups and its `validation_valid_fixed_q` subset of
15 groups are shown. Replay on run 5 feedback asks how saved checkpoints
reproduce those labels, including feedback seen during training. Original
online logs record predictions available before receiving those labels.
"""


PRODUCTION_INTRO = """## Production base-training trajectories and actual selected epochs

Runs 4 and 5 use the same `nominal_delta` training objective and fixed difference
scale. Their checkpoint-selection rules differ: run 4 uses all-row validation
power loss; run 5 uses the validation nominal-power-plus-difference objective.
`validation_loss` continues to mean all-row power loss, including in run 5.
The run 5 `selection_score` and its validation components are plotted separately.
Missing run 4 joint-score histories are left missing.

Vertical dotted lines mark **the actual saved checkpoint epoch from checkpoint
metadata** for each run. They are not inferred from the minimum power-loss row.
The table also gives minima among the recorded history rows, which need not
include every epoch considered by production selection. The base-validation
curves use all 20 held-out initial groups; valid-fixed-q subgroup metrics are
reported separately in the matched-checkpoint comparison.
"""


PRODUCTION_CODE = """production_history_dir = OUTPUTS_DIR / 'run5_training_audit'
production_history_path = production_history_dir / 'base_training_history.csv'
if not production_history_path.exists():
    production_history_path = production_history_dir / 'training_history.csv'
production_history = read_csv(production_history_path)
production_audit = read_json(production_history_dir / 'training_audit.json')
production_metadata = production_audit.get('base_training', {})
table(production_history, title='Original production base-training history', collapsed=True)
production_best_rows = []
if production_history:
    production_run_numbers = sorted({r['run'] for r in production_history})
    fig, axes = plt.subplots(3, 3, figsize=(17, 12), constrained_layout=True)
    for index, run_number in enumerate(production_run_numbers):
        history = sorted([r for r in production_history if r['run'] == run_number],
                         key=lambda row: row['epoch'])
        color, label = f'C{index % 10}', f'run {run_number}'
        epoch = values(history, 'epoch')
        metadata = production_metadata.get(f'run{int(run_number)}', {})
        best_epoch = metadata.get('best_epoch')
        selected = next((r for r in history if r['epoch'] == best_epoch), {})
        selection_rule = metadata.get('checkpoint_selection')
        if selection_rule is None:
            selection_rule = metadata.get('hyperparams', {}).get('checkpoint_selection')
        summary = {'run': run_number, 'actual_saved_epoch': best_epoch,
                   'selection_rule': selection_rule,
                   'saved_all_row_validation_power_loss': selected.get('validation_loss'),
                   'saved_joint_selection_score': selected.get('selection_score'),
                   'recorded_history_contains_saved_epoch': bool(selected)}
        for field in ('validation_loss', 'selection_score'):
            finite_rows = [r for r in history if r.get(field) is not None
                           and np.isfinite(float(r[field]))]
            minimum = min(finite_rows, key=lambda r: r[field]) if finite_rows else None
            summary[f'recorded_min_{field}_epoch'] = minimum['epoch'] if minimum else None
            summary[f'recorded_min_{field}'] = minimum[field] if minimum else None
        production_best_rows.append(summary)
        panels = [
            (axes[0, 0], [('training_loss', 'train nominal + delta', '-'),
                           ('validation_loss', 'validation all-row power', '--')], 'Training objective and legacy power loss'),
            (axes[0, 1], [('selection_score', 'joint validation score', '-')], 'Checkpoint selection score'),
            (axes[0, 2], [('power_mae', 'all-row power', '-'),
                           ('center_power_mae', 'center-band power', '--')], 'Validation power MAE (W)'),
            (axes[1, 0], [('nominal_power_mae', 'nominal power', '-')], 'Validation nominal MAE (W)'),
            (axes[1, 1], [('delta_mae', 'mean', '-'),
                           ('delta_max_abs_error', 'maximum', '--')], 'Validation signed ΔPower error (W)'),
            (axes[1, 2], [('perturbation_cost_mae', 'four-direction cost', '-')], 'Validation cost MAE (W/m)'),
            (axes[2, 0], [('training_nominal_loss', 'nominal', '-'),
                           ('training_delta_loss', 'signed delta', '--')], 'Production training loss components'),
            (axes[2, 1], [('validation_nominal_loss', 'nominal', '-'),
                           ('validation_delta_loss', 'signed delta', '--')], 'Validation selection components'),
            (axes[2, 2], [('delta_sign_accuracy', 'sign accuracy', '-')], 'Validation significant-sign accuracy'),
        ]
        for ax, fields, ylabel in panels:
            run_has_values = False
            for field, component, style in fields:
                y = values(history, field)
                if np.isfinite(y).any():
                    ax.plot(epoch, y, style, color=color, label=f'{label} · {component}')
                    run_has_values = True
            if best_epoch is not None and run_has_values:
                ax.axvline(best_epoch, color=color, ls=':', alpha=0.7,
                           label=f'{label} saved epoch {best_epoch}')
            ax.set(xlabel='Epoch', ylabel=ylabel)
            if ax is not axes[2, 2]:
                ax.set_yscale('symlog', linthresh=1e-5)
    axes[2, 2].set_ylim(-0.03, 1.03)
    for ax in axes.flat:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=7)
        else:
            ax.text(0.5, 0.5, 'No saved diagnostic values', ha='center', va='center',
                    transform=ax.transAxes)
    fig.suptitle('Original production base training · actual checkpoint epochs · 20 held-out groups')
    show_figure(fig, 'production_base_training_run4_run5')
    table(production_best_rows, title='Actual saved checkpoints and minima among recorded history rows')
else:
    display(Markdown('No saved production base-training history is available.'))
"""


SELECTION_INTRO = """## Checkpoint-selection audit across base training and feedback rounds

This audit checks which rule actually selected each saved production checkpoint,
compares the recorded power-loss and joint-score minima, and verifies the
matched initial data and training conditions. Tables are read from saved audit
artifacts. A different selected epoch can change all later PSO proposals and
feedback; agreement between two rule minima does not imply agreement of the
entire online trajectories.
"""


SELECTION_CODE = """selection_audit_dir = OUTPUTS_DIR / 'run5_selection_audit'
if selection_audit_dir.exists():
    for path in sorted(selection_audit_dir.glob('*.json')):
        json_panel(f'Checkpoint selection: {path.name}', read_json(path))
    for path in sorted(selection_audit_dir.glob('*.csv')):
        table(read_csv(path), title=f'Checkpoint selection: {path.name}', collapsed=True)
    selection_rows = read_csv(selection_audit_dir / 'checkpoints.csv')
    run5_selection_rows = sorted(
        [row for row in selection_rows if str(row.get('run')) in ('5', 'run5')],
        key=lambda row: row['round'],
    )
    if run5_selection_rows:
        fig, ax = plt.subplots(figsize=(13, 4.5), constrained_layout=True)
        rounds = values(run5_selection_rows, 'round')
        feedback_selection_rows = [row for row in run5_selection_rows if row['round'] > 0]
        epoch_rows = feedback_selection_rows or run5_selection_rows
        epoch_rounds = values(epoch_rows, 'round')
        for field, label, style in [
                ('power_best_epoch', 'Lowest all-row power loss', 'o--'),
                ('nominal_delta_best_epoch', 'Lowest nominal + delta objective', 's-')]:
            epochs = values(epoch_rows, field)
            if np.isfinite(epochs).any():
                ax.plot(epoch_rounds, epochs, style, label=label, alpha=0.75)
        ax.scatter(epoch_rounds, values(epoch_rows, 'best_epoch'), marker='x',
                   color='black', s=45, label='Actual saved checkpoint', zorder=5)
        ax.set(xlabel='Feedback round (base checkpoint shown in production plot)', ylabel='Selected epoch',
               title='Run 5: rule minima on each realized fine-tuning trajectory')
        ax.legend(fontsize=8)
        show_figure(fig, 'run5_checkpoint_rule_epoch_comparison')
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
        for field, label, style in [
                ('selected_validation_nominal_loss', 'Nominal-power component', 'o-'),
                ('selected_validation_delta_loss', 'Signed-difference component', 's--')]:
            axes[0].plot(rounds, values(run5_selection_rows, field), style, label=label)
        axes[0].set(xlabel='Feedback round (0 = base training)',
                    ylabel='Validation loss component', title='Components at the saved epoch')
        axes[0].set_yscale('symlog', linthresh=1e-7)
        axes[0].legend(fontsize=8)
        axes[1].plot(rounds, 100 * values(run5_selection_rows, 'selected_delta_fraction'), 'o-')
        axes[1].set(xlabel='Feedback round (0 = base training)',
                    ylabel='Signed-difference share of joint score (%)',
                    title='Relative contribution to checkpoint selection')
        show_figure(fig, 'run5_checkpoint_selection_components')
    for path in sorted(selection_audit_dir.glob('*.png')):
        display(Markdown(f'**Checkpoint selection: {path.stem}**'))
        display(Image(filename=str(path)))
else:
    display(Markdown('No saved selection-audit artifacts are available.'))
"""


def build_notebook():
    notebook = build_run4_notebook()
    for cell in notebook["cells"]:
        text = source(cell)
        for old, new in [("run4", "run5"), ("run 4", "run 5"),
                         ("Run 4", "Run 5"), ("RUN4", "RUN5"),
                         ("run3", "run4"), ("run 3", "run 4"),
                         ("Run 3", "Run 4"), ("RUN3", "RUN4")]:
            text = text.replace(old, new)
        set_source(cell, text)
        if cell["cell_type"] == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
    cells = notebook["cells"]
    set_source(cells[0], INTRO)
    set_source(cells[1], source(cells[1]).replace("RUN_NUMBER = 4", "RUN_NUMBER = 5"))
    set_source(cells[3], source(cells[3]).replace(
        "'variant': config.get('variant', 'checkpoint'), 'seed': config.get('seed'),",
        "'variant': (directory.name.split('_on_')[0].replace('_', ' ') if metrics.get('checkpoint') else config.get('variant', 'checkpoint')), 'seed': config.get('seed'),",
    ))
    set_source(cells[5], """## Data coverage and label audit

The audits include invalid fixed-q groups and zero-output rows. A zero label
alone cannot distinguish an unstable cavity from a solver or lock failure.
Runs 4 and 5 share the same initial data, recorded as five-row
nominal/ITM+/ITM-/ETM+/ETM- groups. Their online feedback can visit different
designs. The center band comes from each saved config.

All ROC sample-coverage panels use the full `run5_audit` ITM/ETM axis ranges.
Nominal q coverage panels likewise share its nominal Re(q)/Im(q) axis ranges,
so selected feedback designs can be compared with the complete coverage.
""")
    set_source(cells[9], COMPARISON_INTRO)
    set_source(cells[10], source(cells[10]).replace(
        "    table(read_csv(comparison_path.parent / 'response_baselines.csv'),\n"
        "          title=f'{name}: zero-response baselines on the same saved labels')",
        "    for baseline_path in sorted(comparison_path.parent.glob('*baseline*.csv')):\n"
        "        table(read_csv(baseline_path),\n"
        "              title=f'{name}: {baseline_path.stem} on the same saved labels')",
    ))
    set_source(cells[18], PRODUCTION_INTRO)
    set_source(cells[19], PRODUCTION_CODE)
    cells[20:20] = [make_cell("markdown", SELECTION_INTRO, "run5-selection-intro"),
                    make_cell("code", SELECTION_CODE, "run5-selection-audit")]
    notebook["metadata"].pop("run4_refresh", None)
    notebook["metadata"]["language_info"]["version"] = sys.version.split()[0]
    notebook["metadata"]["run5_refresh"] = {
        "source_notebook": "results_overview_run4.ipynb",
        "source_builder": "build_run4_notebook.py",
        "python": sys.executable,
        "command": "/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_run5_notebook.py --execute",
    }
    for index, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            ast.parse(source(cell), filename=f"run5 cell {index}")
    return notebook


def execute_notebook(notebook):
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
            data = {mime: base64.b64encode(value).decode("ascii") if isinstance(value, bytes) else value
                    for mime, value in output.data.items()}
            outputs.append({"output_type": "display_data", "data": data,
                            "metadata": output.metadata or {}})
        error = result.error_before_exec or result.error_in_exec
        if error is not None:
            outputs.append({"output_type": "error", "ename": type(error).__name__,
                            "evalue": str(error), "traceback": [str(error)]})
        cell["outputs"] = outputs
        if error is not None:
            TARGET.write_text(json.dumps(notebook, indent=1) + "\n")
            raise RuntimeError(f"Notebook cell {index} failed: {error}") from error
    print(f"Executed {execution_count} code cells in {time.monotonic() - started:.1f}s", flush=True)
    notebook["metadata"]["run5_refresh"]["executed_code_cells"] = execution_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Execute every code cell and save rich outputs.")
    args = parser.parse_args()
    notebook = build_notebook()
    if args.execute:
        execute_notebook(notebook)
    TARGET.write_text(json.dumps(notebook, indent=1) + "\n")
    print(TARGET)


if __name__ == "__main__":
    main()
