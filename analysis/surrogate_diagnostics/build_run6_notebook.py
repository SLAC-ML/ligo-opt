"""Build the run6 notebook from the run5 analysis layout and saved artifacts.

Run with /home/xuesi.ma/.conda/envs/ligoopt/bin/python and --execute to refresh
rich tables and PNG figures. This reads saved diagnostics; it does not launch
production training, PSO, or optical power simulations.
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

from build_run5_notebook import build_notebook as build_run5_notebook
from build_run5_notebook import PRODUCTION_CODE as RUN5_PRODUCTION_CODE
from build_run4_notebook import set_source, source


HERE = Path(__file__).resolve().parent
TARGET = HERE / "results_overview_run6.ipynb"


def advance_run_references(text):
    """Advance run identities simultaneously, preserving numeric parameters."""
    return re.sub(
        r"(run|Run|RUN)( ?)([45])(?=$|[^0-9])",
        lambda match: f"{match[1]}{match[2]}{int(match[3]) + 1}",
        text,
    )


INTRO = """# Surrogate diagnostics: run 6 results overview

Run all cells using the Python kernel from **ligoopt** to refresh this notebook
from saved files in `analysis/surrogate_diagnostics/outputs/`. Open it from the
repository root or this directory. Refreshing reads CSV/JSON artifacts; it does
not train models, launch PSO, or run Finesse power simulations.

Run 6 tests **stronger signed-difference supervision**: production λ increases
from **1 in run 5 to 10 in run 6**, in both the training objective and the joint
validation checkpoint-selection score. The fixed difference scale remains
**s = 8.925197088 W**. Both runs use `nominal_delta`: nominal log-power loss plus
λ times scaled signed power-difference loss. The NN still predicts power from
ITM ROC, ETM ROC, Re(q), and Im(q).

The observed run 6 online costs are lower, while its matched base-validation
power and difference errors are worse. The run 6 search also visits designs with
much smaller true perturbation responses. Judge response errors against the
**flat (zero-difference) baseline** on those same labels. No run 6 online true
response exceeds the 0.1 W sign threshold, so its corresponding sign accuracy
is **undefined**, rather than evidence of correct signs.

The initial labels, geometry, normalization, and split are matched. Both runs
select checkpoints using `nominal_delta_loss`; their weighted objectives differ.
The legacy `validation_loss` field remains all-row power loss; the selected
objective is `selection_score`. Neither selected-epoch equality nor matched
initial data establishes equal model weights or a matched online PSO path.
The runs have no recorded common PSO random seed.

This notebook covers data and q-feature audits, held-out initial validation,
production learning histories, original online PSO, saved-checkpoint replay,
five-group reconstruction and transfer, response shape, costs, and provenance.
The small diagnostic `paired` fits use the older per-row log-power-plus-difference
objective with **λ = 1**; they do not reproduce production run 6's λ = 10
`nominal_delta` objective. Feedback replay can include labels previously seen
in training and does not establish held-out generalization.

Only run 6 artifact folders are included; run 5 checkpoints provide reference
baselines within matched comparisons. See the [run 5 notebook](results_overview_run5.ipynb)
and [run 6 findings overview](RUN6_FINDINGS.html). Figures can optionally be
exported as PNG files.
"""


COMPARISON_INTRO = """## Run 6: weighting, held-out validation, and online optimization

The [written findings](RUN6_FINDINGS.md) and [HTML overview](RUN6_FINDINGS.html)
separate three questions: performance on the matched initial validation labels,
the original predictions and decisions made during each online run, and replay
of saved checkpoints on run 6's feedback designs. Run 6 changes λ from 1 to 10
in both training and checkpoint selection. The scale and initial labels/split
remain matched. Stronger supervision changes the learned weights and can
change all later search proposals and feedback.

Each run's original online metrics use its own selected designs. Run 6 visits
a much flatter response region; a lower online difference MAE is therefore not
by itself a controlled model-quality improvement. **Compare each flat-response
baseline with errors on the same labels.** An absent significant-sign sample
means sign accuracy is unavailable. PSO has no recorded common random seed,
so the online cost change cannot be attributed solely to λ from one run pair.

`base_on_initial` preserves each checkpoint's original split metadata. The full
`validation` cohort has 20 initial groups; `validation_valid_fixed_q` has 15.
Those labels are excluded from weight updates but used for checkpoint selection,
so this is validation rather than an independent test. Run 6 final-checkpoint
replay on its feedback includes prior training exposure. Original online logs
record the predictions made **before** each round's feedback was received.
"""


PRODUCTION_INTRO = """## Production base-training trajectories and actual selected epochs

Run 5 uses λ = 1 and run 6 uses λ = 10 with the same fixed s = 8.925197088 W.
Both minimize and select using nominal-power plus weighted signed-difference
loss. `validation_loss` still means all-row power loss. The joint score is
`validation_nominal_loss + λ × validation_delta_loss`; raw delta components
in saved CSV/history records are unweighted. Component panels below show the
**weighted** contributions, with each run's saved λ applied exactly once.
Joint scores from different λ objectives do not share one model-ranking scale.

Vertical dotted lines mark **actual saved checkpoint epochs from metadata**.
The table also lists minima among the recorded history rows, which need not
include every epoch considered during selection. Equal saved epochs do not
imply equal learned weights. These production curves use all 20 held-out
initial groups; the valid-fixed-q subset appears separately in the matched
checkpoint comparison.
"""


SELECTION_INTRO = """## Checkpoint-selection audit across base training and feedback rounds

Both runs use the joint nominal-plus-difference rule, with their respective λ.
The audit checks actual saved epochs and scores, including reconstruction of
the weighted difference contribution. A power-loss minimum is a different rule.
The optional λ = 1 versus λ = 10 minima table rescales scores **within each
realized training history**; it does not replay alternate weight updates or
alternate online feedback. Later checkpoints have adaptively selected data.
In the saved run 6 histories, both weights pick the same epoch for all 41
stages (base plus 40 feedback updates). The recorded effect therefore involves
changed weight-update trajectories rather than an observed difference in this
within-history epoch reranking.

The component plot shows nominal loss and **λ × raw difference loss**, and the
percentage uses that weighted contribution divided by the joint score. Raw
difference loss and λ remain visible in the complete tables.
"""


SELECTION_CODE = """selection_audit_dir = OUTPUTS_DIR / 'run6_selection_audit'
if selection_audit_dir.exists():
    selection_audit = read_json(selection_audit_dir / 'selection_audit.json')
    target_selection = selection_audit.get('target_selection',
                       selection_audit.get('run6_selection', {}))
    json_panel('Run 6 selection summary', target_selection)
    for path in sorted(selection_audit_dir.glob('*.json')):
        json_panel(f'Checkpoint selection: {path.name}', read_json(path))
    for path in sorted(selection_audit_dir.glob('*.csv')):
        table(read_csv(path), title=f'Checkpoint selection: {path.name}', collapsed=True)
    selection_rows = read_csv(selection_audit_dir / 'checkpoints.csv')
    run6_selection_rows = sorted(
        [row for row in selection_rows if str(row.get('run')) in ('6', 'run6')],
        key=lambda row: row['round'],
    )
    if run6_selection_rows:
        fig, ax = plt.subplots(figsize=(13, 4.5), constrained_layout=True)
        rounds = values(run6_selection_rows, 'round')
        feedback_selection_rows = [row for row in run6_selection_rows if row['round'] > 0]
        epoch_rows = feedback_selection_rows or run6_selection_rows
        epoch_rounds = values(epoch_rows, 'round')
        for field, label, style in [
                ('power_best_epoch', 'Lowest all-row power loss', 'o--'),
                ('nominal_delta_best_epoch', 'Lowest nominal + 10 × delta objective', 's-')]:
            epochs = values(epoch_rows, field)
            if np.isfinite(epochs).any():
                ax.plot(epoch_rounds, epochs, style, label=label, alpha=0.75)
        ax.scatter(epoch_rounds, values(epoch_rows, 'best_epoch'), marker='x',
                   color='black', s=45, label='Actual saved checkpoint', zorder=5)
        ax.set(xlabel='Feedback round (base checkpoint shown in production plot)', ylabel='Selected epoch',
               title='Run 6: rule minima on each realized fine-tuning trajectory')
        ax.legend(fontsize=8)
        show_figure(fig, 'run6_checkpoint_rule_epoch_comparison')
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
        for field, label, style in [
                ('selected_validation_nominal_loss', 'Nominal-power contribution', 'o-'),
                ('selected_weighted_delta_loss', 'λ × signed-difference contribution', 's--')]:
            axes[0].plot(rounds, values(run6_selection_rows, field), style, label=label)
        axes[0].set(xlabel='Feedback round (0 = base training)',
                    ylabel='Weighted validation loss contribution', title='Components at the saved epoch')
        axes[0].set_yscale('symlog', linthresh=1e-7)
        axes[0].legend(fontsize=8)
        axes[1].plot(rounds, 100 * values(run6_selection_rows, 'selected_delta_fraction'), 'o-')
        axes[1].set(xlabel='Feedback round (0 = base training)',
                    ylabel='Weighted signed-difference share of joint score (%)',
                    title='λ × delta loss / joint score')
        show_figure(fig, 'run6_checkpoint_selection_components')
    for path in sorted(selection_audit_dir.glob('*.png')):
        display(Markdown(f'**Checkpoint selection: {path.stem}**'))
        display(Image(filename=str(path)))
else:
    display(Markdown('No saved selection-audit artifacts are available.'))
"""


def production_code():
    code = advance_run_references(RUN5_PRODUCTION_CODE)
    code = code.replace(
        "        best_epoch = metadata.get('best_epoch')",
        """        loss_config = metadata.get('loss_config', {})
        hyperparam_loss = metadata.get('hyperparams', {}).get('loss', {})
        delta_weight = loss_config.get('delta_weight', hyperparam_loss.get('delta_weight', 1.0))
        delta_weight = 1.0 if delta_weight is None else float(delta_weight)
        for row in history:
            for prefix in ('training', 'validation'):
                raw_delta = row.get(f'{prefix}_delta_loss')
                row[f'{prefix}_weighted_delta_loss'] = (delta_weight * raw_delta
                    if raw_delta is not None else None)
        best_epoch = metadata.get('best_epoch')""",
    )
    code = code.replace(
        "'selection_rule': selection_rule,",
        """'selection_rule': selection_rule, 'delta_weight': delta_weight,
                   'delta_scale_W': metadata.get('delta_scale_w'),
                   'saved_nominal_loss': selected.get('validation_nominal_loss'),
                   'saved_raw_delta_loss': selected.get('validation_delta_loss'),
                   'saved_weighted_delta_loss': selected.get('validation_weighted_delta_loss'),""",
    )
    code = code.replace(
        "('training_delta_loss', 'signed delta', '--')",
        "('training_weighted_delta_loss', 'λ × signed delta', '--')",
    ).replace(
        "('validation_delta_loss', 'signed delta', '--')",
        "('validation_weighted_delta_loss', 'λ × signed delta', '--')",
    ).replace(
        "'Production training loss components'", "'Weighted production training contributions'",
    ).replace(
        "'Validation selection components'", "'Weighted validation selection contributions'",
    ).replace(
        "'train nominal + delta'", "'train nominal + λ × delta'",
    )
    return code


def build_notebook():
    notebook = build_run5_notebook()
    for cell in notebook['cells']:
        set_source(cell, advance_run_references(source(cell)))
        if cell['cell_type'] == 'code':
            cell['execution_count'] = None
            cell['outputs'] = []
    cells = notebook['cells']
    set_source(cells[0], INTRO)
    set_source(cells[1], source(cells[1]).replace('RUN_NUMBER = 5', 'RUN_NUMBER = 6'))
    set_source(cells[3], source(cells[3]).replace(
        "    scope = ('standalone checkpoint evaluation' if metrics.get('checkpoint') else",
        """    # Both feedback cohorts reuse round IDs, but have different saved labels.
    # Keep their comparisons separate throughout metrics, parity, and group plots.
    if 'shared_feedback_cohorts' in directory.parts:
        cohort = directory.name.rsplit('_on_', 1)[-1]
        experiment_dir = directory.parent
        experiment = f'{experiment_dir.relative_to(OUTPUTS_DIR).as_posix()}/{cohort}'
    scope = ('standalone checkpoint evaluation' if metrics.get('checkpoint') else""",
    ))
    set_source(cells[5], """## Data coverage and label audit

The audits include invalid fixed-q groups and zero-output rows. A zero label
alone cannot distinguish geometric instability from a solver or lock failure.
Runs 5 and 6 share the exact initial labels and five-row nominal/ITM+/ITM-/ETM+/ETM-
groups, but their feedback designs differ. No stability-based training filter
or g-factor objective change is part of run 6. The center band comes from the
saved loss configuration.

All ROC sample-coverage panels use the full `run6_audit` ITM/ETM ranges. Nominal
q panels likewise use its Re(q)/Im(q) ranges, allowing the selected feedback
designs to be compared with complete coverage.
""")
    set_source(cells[9], COMPARISON_INTRO)
    set_source(cells[10], source(cells[10]) + r"""
shared_cohort_dir = OUTPUTS_DIR / 'run6_comparison' / 'shared_feedback_cohorts'
if shared_cohort_dir.exists():
    display(Markdown('### Saved checkpoints on both feedback cohorts\n\n'
        'Each cohort fixes the saved geometries and labels for all four checkpoints. '
        'Cohorts are adaptively collected and have different response sizes. '
        'Round-40 checkpoints have seen their own run feedback in training.'))
    json_panel('Both feedback cohorts: provenance and scope',
               read_json(shared_cohort_dir / 'shared_feedback_cohorts.json'))
    shared_cohort_rows = read_csv(shared_cohort_dir / 'shared_feedback_cohorts.csv')
    table(shared_cohort_rows, title='Same-label evaluation in each feedback cohort')
""")
    set_source(cells[11], """## Experiment conditions and comparable results

Fresh five-group fits use local normalization and warm fits reuse the run 6
round-40 checkpoint and its normalization. Initialization and normalization
both change, so their difference cannot be attributed to either alone.
The diagnostic `paired` variant uses per-row log-power plus a difference loss,
with **λ = 1**, while run 6 production uses nominal-only direct power supervision
plus signed-difference loss with **λ = 10**. Its difference scale can also differ
from production; read the saved conditions rather than equating the objectives.
These fits test reconstruction and are not a λ = 10 production ablation.

The saved 35-group transfer evaluations use only the **fresh center-focused and
paired diagnostic fits**. Those labels are excluded from their five-group
fitting data. Warm experiments report only five-group reconstruction; their
starting checkpoint has already seen those groups during production feedback.
Both the fitting and transfer groups were adaptively collected by the online
policy, and the transfer groups extend far outside the narrow fitting region.
This evaluates spatial extrapolation within that collection process rather
than an independent test distribution. Configuration, checkpoint metadata,
and source hashes make these scopes explicit.

Five-group training errors do not guarantee transfer accuracy. The saved fresh
transfer artifacts include enormous finite power predictions under local
normalization. These are diagnostic extrapolation failures. Power, difference,
and cost plots use a signed logarithmic scale when needed; they do not clip
those predictions or attribute them to production model behavior.
""")
    set_source(cells[16], """## Diagnostic fitting trajectories and selected checkpoints

Solid curves show training; dashed curves show the monitored split. Dotted
lines mark the diagnostic selected epoch. These are five-group tiny fits;
production histories appear separately below. The diagnostic `paired` objective
combines per-row log-power and signed-difference loss with λ = 1. Its plotted
`paired_loss` is the saved raw component; it is not a λ = 10 production curve.
""")
    set_source(cells[18], PRODUCTION_INTRO)
    set_source(cells[19], production_code())
    set_source(cells[20], SELECTION_INTRO)
    set_source(cells[21], SELECTION_CODE)
    set_source(cells[14], source(cells[14]) + "\nA blank sign-accuracy cell with n = 0 has no significant response to score.\nIt does not represent zero accuracy or perfect accuracy.\n")
    set_source(cells[23], source(cells[23]).replace(
        "    axes[0, 0].legend(fontsize=8)",
        """    # Some local-normalization transfer predictions are finite but enormous.
    # Preserve them visibly without an unreadable linear parity scale.
    magnitudes = np.concatenate([np.asarray(all_power_y), np.asarray(all_delta_y)])
    if np.any(np.abs(magnitudes[np.isfinite(magnitudes)]) > 1e8):
        for ax in axes.flat:
            ax.set_xscale('symlog', linthresh=0.1)
            ax.set_yscale('symlog', linthresh=0.1)
        axes[0, 0].set_title('Absolute power · signed logarithmic axes')
        axes[0, 1].set_title('Signed perturbation response · signed logarithmic axes')
    axes[0, 0].legend(fontsize=8)""",
    ))
    set_source(cells[25], source(cells[25]).replace(
        "    axes[0].legend(fontsize=8)",
        """    if np.any(np.abs(values(rows, 'predicted_perturbation_cost')) > 1e8):
        for ax in axes:
            ax.set_xscale('symlog', linthresh=0.001)
            ax.set_yscale('symlog', linthresh=0.001)
        axes[0].set_title('Signed logarithmic axes preserve extrapolation failures')
    axes[0].legend(fontsize=8)""",
    ))
    set_source(cells[33], source(cells[33]).replace(
        "    summary = read_csv(experiment['path'] / 'summary.csv')",
        """    support_path = experiment['path'] / 'normalization_support.json'
    if support_path.exists():
        json_panel(f'{name}: normalization support and transfer extrapolation', read_json(support_path))
    summary = read_csv(experiment['path'] / 'summary.csv')""",
    ))
    notebook['metadata'].pop('run5_refresh', None)
    notebook['metadata']['language_info']['version'] = sys.version.split()[0]
    notebook['metadata']['run6_refresh'] = {
        'source_notebook': 'results_overview_run5.ipynb',
        'source_builder': 'build_run5_notebook.py',
        'python': sys.executable,
        'command': '/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_run6_notebook.py --execute',
        'production_delta_weight': 10.0,
        'reference_delta_weight': 1.0,
        'production_delta_scale_w': 8.92519708813148,
    }
    for index, cell in enumerate(cells):
        if cell['cell_type'] == 'code':
            ast.parse(source(cell), filename=f'run6 cell {index}')
    return notebook


def execute_notebook(notebook):
    os.environ.setdefault('MPLBACKEND', 'Agg')
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.display import Image, display
    from IPython.utils.capture import capture_output

    shell = InteractiveShell.instance()

    def show_figures(*args, **kwargs):
        for number in plt.get_fignums():
            figure = plt.figure(number)
            buffer = io.BytesIO()
            figure.savefig(buffer, format='png', bbox_inches='tight')
            display(Image(data=buffer.getvalue()))

    plt.show = show_figures
    execution_count = 0
    started = time.monotonic()
    for index, cell in enumerate(notebook['cells']):
        if cell['cell_type'] != 'code':
            continue
        execution_count += 1
        print(f'Executing cell {index} ({execution_count})', flush=True)
        with capture_output(stdout=True, stderr=True, display=True) as captured:
            result = shell.run_cell(source(cell), store_history=True)
        cell['execution_count'] = execution_count
        outputs = []
        for name, content in [('stdout', captured.stdout), ('stderr', captured.stderr)]:
            if content:
                outputs.append({'output_type': 'stream', 'name': name, 'text': content})
        for output in captured.outputs:
            data = {mime: base64.b64encode(value).decode('ascii') if isinstance(value, bytes) else value
                    for mime, value in output.data.items()}
            outputs.append({'output_type': 'display_data', 'data': data,
                            'metadata': output.metadata or {}})
        error = result.error_before_exec or result.error_in_exec
        if error is not None:
            outputs.append({'output_type': 'error', 'ename': type(error).__name__,
                            'evalue': str(error), 'traceback': [str(error)]})
        cell['outputs'] = outputs
        if error is not None:
            TARGET.write_text(json.dumps(notebook, indent=1) + '\n')
            raise RuntimeError(f'Notebook cell {index} failed: {error}') from error
    print(f'Executed {execution_count} code cells in {time.monotonic() - started:.1f}s', flush=True)
    notebook['metadata']['run6_refresh']['executed_code_cells'] = execution_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='Execute every code cell and save rich outputs.')
    args = parser.parse_args()
    notebook = build_notebook()
    if args.execute:
        execute_notebook(notebook)
    TARGET.write_text(json.dumps(notebook, indent=1) + '\n')
    print(TARGET)


if __name__ == '__main__':
    main()
