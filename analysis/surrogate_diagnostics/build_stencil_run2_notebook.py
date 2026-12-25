"""Build the saved-artifact overview of stencil run2 versus stencil run1.

Run with the repository's ligoopt Python executable and --execute to refresh
embedded tables and figures. No training, PSO, or optical power solves run.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys

from build_run4_notebook import make_cell, source
from build_run7_notebook import execute_notebook


HERE = Path(__file__).resolve().parent
TARGET = HERE / "results_overview_stencil_run2.ipynb"


def build_notebook():
    cells = []

    def add(kind, text):
        cells.append(make_cell(kind, text.strip() + "\n", f"stencil-run2-{len(cells):02d}"))

    add("markdown", r"""
# Stencil run2: results overview

This is **stencil run2**, stored under `MLP/stencil/`; its numbering is independent
of the historical scalar MLP runs. The reference is **stencil run1** (λ = 10).
Run all cells using the **ligoopt** Python kernel to refresh the figures from
saved diagnostic CSV/JSON files. No model fitting, PSO, or Finesse power solves
are performed by this notebook.

Both runs use the same stencil architecture, float64 precision, initial labels,
whole-design split, perturbation size, λ = 10, training budgets, and recorded
PSO seed schedule. **Run2 multiplies the training-derived response scale by
0.1**, reducing it from 8.925197088 W to 0.892519709 W. The multiplier is applied
once during base training; the effective scale is saved and reused for
fine-tuning and checkpoint selection. Their adaptive feedback designs differ.
This is one matched-seed comparison, not evidence across repeated seeds.

Read [STENCIL_RUN2_FINDINGS.html](STENCIL_RUN2_FINDINGS.html) for the written
overview and [results_overview_stencil_run1.ipynb](results_overview_stencil_run1.ipynb) for the
previous stencil reference. The tables below separate original predictions made
before each feedback update, shared-cohort replay, and validation used for
checkpoint selection. Replay of final checkpoints can include training exposure.
""")

    add("code", r"""
from pathlib import Path
import csv
import html
import json
import math
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import HTML, Image, Markdown, display

ROOT = Path.cwd().resolve()
while not (ROOT / 'MLP' / 'stencil').is_dir():
    if ROOT == ROOT.parent:
        raise RuntimeError('Open this notebook from the ligo-opt repository.')
    ROOT = ROOT.parent
HERE = ROOT / 'analysis' / 'surrogate_diagnostics'
OUTPUTS = HERE / 'outputs'
TRAJECTORY = OUTPUTS / 'stencil_run2_trajectory'
CHECKPOINTS = OUTPUTS / 'stencil_run2_checkpoints'
FIGURES = OUTPUTS / 'stencil_run2_notebook'
FIGURES.mkdir(parents=True, exist_ok=True)

def read_json(path):
    return json.loads(Path(path).read_text())

def read_csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in row.items():
            if value == '':
                row[key] = None
            elif value in ('True', 'False'):
                row[key] = value == 'True'
            else:
                try:
                    number = float(value)
                    row[key] = int(number) if math.isfinite(number) and number.is_integer() else number
                except (TypeError, ValueError):
                    pass
    return rows

def table(rows, title='', columns=None, limit=60, collapsed=False):
    if title:
        display(Markdown('**' + title + '**'))
    if not rows:
        display(Markdown('No rows saved for this table.'))
        return
    columns = columns or list(dict.fromkeys(key for row in rows for key in row))
    def fmt(value):
        return f'{value:.8g}' if isinstance(value, float) else str(value)
    body = '<table><thead><tr>' + ''.join('<th>' + html.escape(str(key)) + '</th>' for key in columns) + '</tr></thead><tbody>'
    for row in rows[:limit]:
        body += '<tr>' + ''.join('<td>' + html.escape(fmt(row.get(key, ''))) + '</td>' for key in columns) + '</tr>'
    body += '</tbody></table>'
    if len(rows) > limit:
        body += f'<p>Showing {limit} of {len(rows)} rows; complete data remain in the CSV.</p>'
    if collapsed:
        body = '<details><summary>Expand table</summary>' + body + '</details>'
    display(HTML('<div style="overflow-x:auto;max-height:700px">' + body + '</div>'))

def json_panel(title, value):
    display(HTML('<details><summary>' + html.escape(title) + '</summary><pre>' + html.escape(json.dumps(value, indent=2)) + '</pre></details>'))

def show_saved(path):
    if Path(path).exists():
        display(Image(filename=str(path)))
    else:
        display(Markdown('Figure not saved: `' + str(Path(path).relative_to(ROOT)) + '`'))

def show_figure(fig, name):
    fig.savefig(FIGURES / (name + '.png'), dpi=140, bbox_inches='tight')
    plt.show()
    plt.close(fig)

def values(rows, key):
    return np.array([row.get(key) if isinstance(row.get(key), (int, float)) else np.nan for row in rows], dtype=float)

def first_field(rows, candidates):
    return next((name for name in candidates if any(name in row for row in rows)), None)

metadata = read_json(ROOT / 'MLP/stencil/data/run2/metadata.json')
trajectory_summary = read_json(TRAJECTORY / 'summary.json')
checkpoint_summary = read_json(CHECKPOINTS / 'summary.json')
online_rounds = read_csv(TRAJECTORY / 'online_rounds.csv')
online_rows = read_csv(TRAJECTORY / 'online_rows.csv')
checkpoint_audit = read_csv(CHECKPOINTS / 'checkpoint_audit.csv')
history = read_csv(CHECKPOINTS / 'training_history.csv')
cohort_metrics = read_csv(CHECKPOINTS / 'cohort_metrics.csv')
cohort_groups = read_csv(CHECKPOINTS / 'cohort_groups.csv')
cohort_deltas = read_csv(CHECKPOINTS / 'cohort_deltas.csv')
print('Read saved run metadata and completed diagnostic audits.')
print('No training, optimization, or optical power simulations are executed.')
""")

    add("markdown", r"""
## Model, targets, and experiment controls

The float64 stencil network is `2 → 64 → SiLU → 64 → SiLU → 5`. The inputs are
the **nominal ITM and ETM ROCs**. Nominal input q is the cavity eigenmode and is
held fixed for the four partners; it is not an arbitrary independent q input.
The outputs are nominal log-power plus odd/even responses in watts:

\[
\hat P_0=\exp(\hat z_0)-1,\qquad
\widehat{\Delta P}_{m+}=\hat b_m+\hat a_m,\quad
\widehat{\Delta P}_{m-}=\hat b_m-\hat a_m.
\]

Only the nominal head is positive. Signed response heads do not impose symmetry,
negativity, or a derivative approximation. The fixed step is ±0.33% of the ROC
magnitude. Training compares nominal power and the four **decoded responses**:

\[
L=L_{\mathrm{nominal}}+
\frac{10}{4}\sum_{d=1}^{4}
\operatorname{SmoothL1}\!\left((\widehat{\Delta P}_d-\Delta P_d)/s\right),
\qquad s_{\rm run2}=0.1\,s_{\rm reference}
=0.892519709\ \mathrm W.
\]

The nominal term retains the center-focused criterion. Checkpoint selection uses
the same nominal-plus-response score; all-row power loss is a diagnostic.
`batch_size=32` is a simulation-row-equivalent optimizer-update budget, not
32 five-row designs. Both runs use nominal-design normalization fitted on the
same original training split and freeze it during fine-tuning. The original
split, effective response scale, replay, and newest-feedback weighting follow
the saved training policy. Decreasing the scale strengthens response errors;
within the quadratic Smooth-L1 region, a tenfold smaller scale produces a
hundredfold larger response term for the same error. The change is smaller
when a normalized error reaches Smooth-L1's linear region. Joint loss values
between runs use different denominators and are not directly comparable as
prediction accuracy.
""")

    add("code", r"""
settings = metadata['settings']
condition_rows = [
    {'condition': 'variant / independent run ID', 'value': 'stencil / 2'},
    {'condition': 'reference', 'value': 'stencil / 1'},
    {'condition': 'architecture', 'value': str(settings['stencil']['model_config'])},
    {'condition': 'input names', 'value': str(settings['stencil']['input_names'])},
    {'condition': 'output names', 'value': str(settings['stencil']['output_names'])},
    {'condition': 'beam policy', 'value': settings['stencil']['beam_policy']},
    {'condition': 'base epochs / fine-tune epochs', 'value': str(settings['training']['base']['n_epochs']) + ' / ' + str(settings['training']['finetune']['n_epochs'])},
    {'condition': 'checkpoint selection', 'value': settings['training']['base']['checkpoint_selection']},
    {'condition': 'lambda', 'value': settings['training']['base']['loss']['delta_weight']},
    {'condition': 'delta scale multiplier (applied once)', 'value': settings['training']['base']['delta_scale_multiplier']},
    {'condition': 'reference scale (W)', 'value': checkpoint_summary['controls']['stencil2']['delta_scale_reference_recomputed_w']},
    {'condition': 'effective frozen scale (W)', 'value': checkpoint_summary['controls']['stencil2']['delta_scale_effective_recomputed_w']},
    {'condition': 'PSO base seed', 'value': settings['pso']['seed']},
    {'condition': 'PSO round seeds', 'value': str(settings['pso']['round_seeds'])},
    {'condition': 'PSO population / iterations', 'value': str(settings['pso']['pop']) + ' / ' + str(settings['pso']['max_iter'])},
    {'condition': 'initial data source', 'value': metadata['files']['initial_data_source']},
    {'condition': 'split seed', 'value': settings['sampling']['seed']},
]
table(condition_rows, 'Saved experimental conditions')
json_panel('Complete run metadata, provenance, and package versions', metadata)
for filename in ('controls.json',):
    path = TRAJECTORY / filename
    if path.exists():
        json_panel('Trajectory controls: ' + filename, read_json(path))
json_panel('Checkpoint / split / normalization controls', checkpoint_summary.get('controls', checkpoint_summary))
""")

    add("markdown", r"""
## Initial design coverage and data boundaries

The shared base dataset has 100 whole designs and five rows per design. Its
original split holds out 20 designs for monitoring/checkpoint selection. Those
designs are validation, not an independent test set. Complete initial groups
include failed nominal designs whose partners may have independently traced q;
the valid-fixed-q subset is therefore reported separately.

Zeros do not distinguish geometric instability from a lock/solver failure.
Nominal-only feedback, if present, supplies no fabricated response labels.
The following chart places the shared initial sample designs in the full run
bounds; the later online-geometry chart shows the adaptive selected designs.
""")

    add("code", r"""
manifest = read_csv(ROOT / 'MLP/stencil/data/run2/initial_samples.csv')
table(manifest, 'Initial sample manifest (complete CSV remains in the run directory)', limit=10, collapsed=True)
nominal_manifest = [row for row in manifest if row.get('sample_type', 'design') == 'design']
itm_field = first_field(manifest, ['ITM_Rc', 'itm_roc', 'itm_roc_m', 'ITM_ROC', 'ITM ROC', 'ITM'])
etm_field = first_field(manifest, ['ETM_Rc', 'etm_roc', 'etm_roc_m', 'ETM_ROC', 'ETM ROC', 'ETM'])
if itm_field and etm_field:
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    ax.scatter(values(nominal_manifest, itm_field), values(nominal_manifest, etm_field), s=25, alpha=.7)
    ax.set(xlabel='Nominal ITM ROC (m)', ylabel='Nominal ETM ROC (m)', title='Shared initial sampling coverage',
           xlim=settings['sampling']['itm_roc_bounds_m'], ylim=settings['sampling']['etm_roc_bounds_m'])
    ax.grid(alpha=.2)
    show_figure(fig, 'initial_design_coverage')
else:
    display(Markdown('Coverage coordinates are available under the manifest headers shown above.'))
table([{'cohort': cohort, **counts} for cohort, counts in checkpoint_summary.get('data_counts', {}).items()],
      'Data and split counts, including invalid and fixed-q subsets')
for key in ('data', 'data_counts', 'trace_summary', 'dataset', 'split', 'initial_data', 'checkpoint_audit'):
    if key in checkpoint_summary:
        json_panel('Checkpoint audit: ' + key, checkpoint_summary[key])
table(read_csv(CHECKPOINTS / 'support.csv'), 'Input-normalization support for each saved cohort', limit=30, collapsed=True)
""")

    add("markdown", r"""
## Original online PSO predictions and Finesse-verified results

These are the predictions actually used to select each design **before that
round's Finesse labels were added to training**. The true cost is recomputed
from the saved five Finesse powers. Lower cost is better; the cumulative minimum
shows the best verified design found so far. Each run visits its own designs,
so these online errors do not constitute a common-input accuracy comparison.

Compare response error with the zero-response baseline **on that run's same
labels**. Very flat physical responses can make low absolute ΔP error look
impressive even if predicting no change is better. Accuracy on a significance
threshold with zero qualifying responses is undefined, rather than 0% or 100%.
Sign agreement and response magnitude are separate checks: a prediction can
correctly show both perturbations reducing power while exaggerating their
size. The tables retain odd (asymmetric) and even (symmetric) response errors.
""")

    add("code", r"""
comparison_metrics = read_csv(TRAJECTORY / 'comparison_metrics.csv')
table(comparison_metrics, 'Original online performance: stencil run2 versus stencil run1')
threshold_rows, shape_rows = [], []
for run_label, summary in trajectory_summary['online'].items():
    for threshold, metrics in summary.get('sign_thresholds', {}).items():
        threshold_rows.append({'run': run_label, 'threshold_W': threshold, **metrics})
    for mirror, metrics in summary.get('shape_metrics', {}).items():
        shape_rows.append({'run': run_label, 'mirror': mirror, **metrics})
table(threshold_rows, 'Original online response signs at explicit significance thresholds')
table(shape_rows, 'Original online response shape: odd/even components and both-negative pairs')
json_panel('Complete original-online summary', trajectory_summary)
show_saved(TRAJECTORY / 'online_cost_power.png')
show_saved(TRAJECTORY / 'online_responses.png')
show_saved(TRAJECTORY / 'online_geometry.png')
table(online_rounds, 'All 40 original decisions per run', limit=80, collapsed=True)
""")

    add("markdown", r"""
## Base training and checkpoint selection

Training and validation curves below use the **saved production histories**.
Nominal and λ-weighted delta losses are shown separately; λ is applied once to
form the joint selection score. Dotted lines mark the actual selected epochs.
The minimum on an all-row power-loss curve can be a different epoch.
History validation metrics cover all 20 initial validation designs; the common-
cohort section separately evaluates the 15 valid fixed-q validation designs.

Loss magnitudes between runs have different response denominators; compare
physical-unit MAE and the same-label zero baseline for accuracy. Joint selection
on a small fixed validation cohort does not establish accuracy across the
full ROC region.
""")

    add("code", r"""
table(checkpoint_audit, 'Checkpoint conditions and selection audit (all saved stages)', limit=90, collapsed=True)
stage_field = first_field(history, ['stage', 'stage_name', 'round'])
base_history = [row for row in history if row.get(stage_field) in ('base', 'base_training', 0, '0')] if stage_field else history
model_field = first_field(base_history, ['model_label', 'run_label', 'model', 'run', 'variant'])
history_labels = list(dict.fromkeys(row.get(model_field, 'stencil_run2') for row in base_history))
for row in base_history:
    for prefix in ('training', 'validation'):
        component = row.get(prefix + '_delta_loss')
        if isinstance(component, (int, float)):
            row[prefix + '_weighted_delta_loss'] = 10 * component
fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
panels = [
    (axes[0, 0], [('training_loss', 'training'), ('selection_score', 'joint validation')], 'Joint loss'),
    (axes[0, 1], [('validation_nominal_loss', 'nominal'), ('validation_weighted_delta_loss', 'lambda × delta')], 'Validation components'),
    (axes[0, 2], [('nominal_power_mae', 'nominal'), ('power_mae', 'all-row')], 'Power MAE (W)'),
    (axes[1, 0], [('delta_mae', 'prediction'), ('delta_zero_baseline_mae', 'zero baseline'), ('zero_delta_mae', 'zero baseline')], 'Signed response MAE (W)'),
    (axes[1, 1], [('perturbation_cost_mae', 'perturbation cost')], 'Perturbation cost MAE'),
    (axes[1, 2], [('training_nominal_loss', 'nominal'), ('training_weighted_delta_loss', 'lambda × delta')], 'Training components'),
]
for label in history_labels:
    rows = sorted([row for row in base_history if row.get(model_field, 'stencil_run2') == label], key=lambda row: row.get('epoch', 0))
    selected_candidates = [row for row in checkpoint_audit if row.get('round') == 0
                           and (row.get('model_label') == label or row.get('variant') == rows[0].get('variant'))]
    selected_epoch = selected_candidates[0].get('best_epoch') if selected_candidates else None
    for ax, fields, ylabel in panels:
        for index, (field, component) in enumerate(fields):
            y = values(rows, field)
            if np.isfinite(y).any():
                ax.plot(values(rows, 'epoch'), y, '-' if index == 0 else '--', label=str(label) + ' · ' + component)
        if isinstance(selected_epoch, (int, float)):
            ax.axvline(selected_epoch, ls=':', alpha=.6)
        ax.set(xlabel='Epoch', ylabel=ylabel)
        ax.set_yscale('symlog', linthresh=1e-5)
for ax in axes.flat:
    if ax.lines:
        ax.legend(fontsize=7)
    else:
        ax.text(.5, .5, 'Diagnostic not saved in these histories', ha='center', va='center', transform=ax.transAxes)
    ax.grid(alpha=.2)
show_figure(fig, 'base_training_histories')
table(base_history, 'Complete base history values', limit=15, collapsed=True)
""")

    add("markdown", r"""
## Common-cohort accuracy: base and final checkpoints

Each saved checkpoint is evaluated on the **same labels within a cohort**.
Compare base/final stencil run2 and base/final stencil run1 separately on
initial validation and on each run's feedback designs. The initial validation
was used for checkpoint selection. Original training and each model's own
feedback are exposed data; the other run's feedback is a useful cross-cohort
check but remains adaptively collected rather than an independent test.

The audits distinguish raw network reconstruction from the production adapter's
stability handling. This matters outside the valid fixed-q domain. Raw negative
or extreme predictions are retained in accuracy diagnostics; invalid predicted
power would be rejected by the production objective. Small response error
alone does not imply correct nominal power, cost, or usable search behavior.

In particular, five initial validation designs have an invalid nominal trace.
The production adapter returns zero for those designs independently of their
saved zero-power labels. **Run2 improves the valid 15-design subset but has
worse raw power MAE across all 20 validation designs than run1**; the guard
masks its large raw predictions on the invalid designs. The explicit table
below separates these two policies rather than treating guarded zeros as
learned predictions.
""")

    add("code", r"""
table(cohort_metrics, 'Same-cohort metrics: inspect policy and exposure columns', limit=100, collapsed=True)
table([row for row in cohort_metrics if row.get('cohort') == 'initial_validation'],
      'All 20 initial validation designs: raw network versus production guard',
      columns=['model_label', 'policy', 'exposure', 'groups', 'power_mae', 'nominal_power_mae',
               'delta_mae', 'zero_delta_mae', 'full_cost_mae', 'predicted_invalid_cost_count'])
model_field = first_field(cohort_metrics, ['model_label', 'model', 'checkpoint_label', 'run_label'])
cohort_field = first_field(cohort_metrics, ['cohort', 'cohort_label', 'dataset'])
policy_field = first_field(cohort_metrics, ['policy', 'prediction_policy'])
display(Markdown('Available metric columns: `' + '`, `'.join(cohort_metrics[0].keys() if cohort_metrics else []) + '`.'))
if model_field and cohort_field:
    selected_cohorts = [name for name in dict.fromkeys(row[cohort_field] for row in cohort_metrics)
                        if (name == 'initial_validation_fixed_q' or 'feedback' in str(name))]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    metric_choices = [(['nominal_power_mae', 'nominal_mae', 'nominal_mae_w'], 'Nominal power MAE (W)'),
                      (['delta_mae', 'delta_mae_w'], 'Signed response MAE (W)'),
                      (['cost_mae', 'full_cost_mae', 'full_cost_mae_w'], 'Full cost MAE')]
    plotted_rows = [row for row in cohort_metrics if row[cohort_field] in selected_cohorts
                    and (not policy_field or row.get(policy_field) in ('raw', 'raw_network', 'production'))]
    # Plot production behavior on valid fixed-q cohorts; keep raw diagnostics in the complete table.
    if policy_field:
        plotted_rows = [row for row in plotted_rows if row.get(policy_field) == 'production']
    display(Markdown('Chart policy: **production adapter**. All three plotted cohorts use valid fixed-q labels.'))
    models = ['stencil2_base', 'stencil2_final', 'stencil1_base', 'stencil1_final']
    cohort_labels = [str(name).replace('initial_validation_fixed_q', 'Initial validation\n15 valid fixed-q designs')
                     .replace('stencil1_feedback', 'Run1 feedback\n40 designs')
                     .replace('stencil2_feedback', 'Run2 feedback\n40 designs') for name in selected_cohorts]
    x = np.arange(len(selected_cohorts))
    bar_width = .18
    for ax, (choices, ylabel) in zip(axes, metric_choices):
        metric = first_field(plotted_rows, choices)
        if metric:
            for index, model_label in enumerate(models):
                series = [next((row.get(metric) for row in plotted_rows
                                if row[model_field] == model_label and row[cohort_field] == cohort), np.nan)
                          for cohort in selected_cohorts]
                ax.bar(x + (index - 1.5) * bar_width, series, width=bar_width,
                       label=model_label.replace('_', ' '))
            if metric in ('delta_mae', 'delta_mae_w'):
                baseline = first_field(plotted_rows, ['zero_delta_mae', 'delta_zero_baseline_mae'])
                if baseline:
                    for index, cohort in enumerate(selected_cohorts):
                        value = next(row[baseline] for row in plotted_rows if row[cohort_field] == cohort)
                        ax.plot([x[index] - .42, x[index] + .42], [value, value], 'k--', lw=1.3,
                                label='Zero-response baseline' if index == 0 else None)
            ax.set_xticks(x, cohort_labels, fontsize=8)
            ax.legend(fontsize=7)
            ax.set_yscale('log')
        else:
            ax.text(.5, .5, 'See complete metric table', ha='center', va='center', transform=ax.transAxes)
        ax.set(ylabel=ylabel)
        ax.grid(axis='y', alpha=.2)
    show_figure(fig, 'shared_cohort_metrics')
""")

    add("markdown", r"""
## Inspect an individual signed-response stencil

Change `SELECTED_ROUND` below (1–40) to inspect one design from the **stencil
run2 feedback cohort**. The default is its best verified round. The original
online prediction preceded that round's
labels. The final replay has seen all completed feedback and measures
reconstruction, not a prospective prediction. Responses on ITM and ETM use
different ROC steps; a five-point stencil samples two coordinate axes and
does not include cross-mirror perturbations.
""")

    add("code", r"""
SELECTED_ROUND = int(trajectory_summary['online']['stencil_run2']['best_true_full_cost_round'])

# Detailed audit rows retain the original targets and all checkpoint predictions.
def row_round(row):
    for key in ('round', 'round_number', 'group_round'):
        if isinstance(row.get(key), (int, float)):
            return int(row[key])
    for key in ('group_id', 'design_id', 'group', 'source'):
        text = str(row.get(key, ''))
        import re
        match = re.search(r'round[_-]?(\d+)', text)
        if match:
            return int(match.group(1))
    return None

selected_online = [row for row in online_rows if row_round(row) == SELECTED_ROUND
                   and row.get('run_label', row.get('run', '')) == 'stencil_run2']
table(selected_online, f'Original online saved powers: stencil round {SELECTED_ROUND}', limit=20)
if selected_online:
    by_direction = {row['direction']: row for row in selected_online}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, mirror in zip(axes, ('ITM', 'ETM')):
        def direction_row(sign):
            names = (mirror + '_' + sign, mirror + sign, mirror.lower() + '_' + sign)
            return next((by_direction[name] for name in names if name in by_direction), None)
        minus, plus = direction_row('minus'), direction_row('plus')
        if minus and plus:
            ax.plot([-1, 0, 1], [minus['delta_power'], 0, plus['delta_power']], 'o-', label='Finesse')
            ax.plot([-1, 0, 1], [minus['predicted_delta_power'], 0, plus['predicted_delta_power']], 's--', label='Original online prediction')
        ax.axhline(0, color='gray', lw=.8)
        ax.set(xlabel='ROC perturbation / step magnitude', ylabel='Power change from nominal (W)', title=mirror + f' · round {SELECTED_ROUND}')
        ax.set_xticks([-1, 0, 1])
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    show_figure(fig, f'selected_round_{SELECTED_ROUND}_online_response')
selected_replay = [row for row in cohort_deltas if row_round(row) == SELECTED_ROUND
                   and row.get('cohort', row.get('cohort_label', '')) == 'stencil2_feedback']
table(selected_replay, f'Common-cohort replay responses: stencil round {SELECTED_ROUND}', limit=50)
if selected_replay:
    raw_replay = [row for row in selected_replay if row.get('policy') == 'raw']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, mirror in zip(axes, ('ITM', 'ETM')):
        for model_label in ('stencil2_final', 'stencil1_final'):
            selected = {row['direction']: row for row in raw_replay if row['model_label'] == model_label}
            minus, plus = selected.get(mirror + '_minus'), selected.get(mirror + '_plus')
            if minus and plus:
                ax.plot([-1, 0, 1], [minus['predicted_delta'], 0, plus['predicted_delta']], 'o--', label=model_label)
        selected = {row['direction']: row for row in raw_replay}
        minus, plus = selected.get(mirror + '_minus'), selected.get(mirror + '_plus')
        if minus and plus:
            ax.plot([-1, 0, 1], [minus['true_delta'], 0, plus['true_delta']], 'k.-', lw=2, label='Finesse')
        ax.axhline(0, color='gray', lw=.8)
        ax.set(xlabel='ROC perturbation / step magnitude', ylabel='Power change from nominal (W)', title=mirror + f' · round {SELECTED_ROUND}')
        ax.set_xticks([-1, 0, 1])
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    show_figure(fig, f'selected_round_{SELECTED_ROUND}_final_response_replay')
if not selected_replay:
    table(cohort_deltas, 'Response table sample (use saved group identifiers to select a group)', limit=12, collapsed=True)
pre_post = read_csv(CHECKPOINTS / 'feedback_pre_post.csv')
table([row for row in pre_post if row_round(row) == SELECTED_ROUND and row.get('variant') == 'stencil2'],
      'Immediate before/after fine-tuning on this feedback design', limit=20)
""")

    add("markdown", r"""
## Feedback reconstruction, transfer, and ranking

Improvement immediately after fitting a design is a reconstruction result. It
does not establish response accuracy on the next PSO-selected design. The
saved replay/transfer records and cost ranking should be interpreted with their
exposure information. A final model can prefer a different archived candidate
without having found that candidate prospectively.

In the aggregate table, **pre** is the original checkpoint before the current
label, **post** is that round's selected fine-tuned checkpoint, and **final** is
the round-40 checkpoint replayed on all designs. Pre/post means average over
different model states; the final mean uses one model. Each variant's rows use
its own feedback cohort. Equal complete group sizes make these means directly
comparable within a variant.

The original-online chart above remains the measure of what the optimizer
actually selected. Same-cohort tables are the accuracy comparison on identical
labels. Neither one seed pair nor reused validation establishes a general
improvement across independent runs.
""")

    add("code", r"""
feedback_rows = read_csv(CHECKPOINTS / 'feedback_pre_post.csv')
aggregate_feedback = []
for variant in dict.fromkeys(row['variant'] for row in feedback_rows):
    for stage in ('pre', 'post', 'final'):
        selected = [row for row in feedback_rows if row['variant'] == variant and row['stage'] == stage]
        if not selected:
            continue
        aggregate_feedback.append({'variant': variant, 'stage': stage, 'designs': len(selected),
            **{metric: float(np.nanmean(values(selected, metric))) for metric in
               ('power_mae', 'nominal_power_mae', 'delta_mae', 'zero_delta_mae', 'full_cost_mae')}})
table(aggregate_feedback, 'Mean feedback errors before fitting, immediately after fitting, and at final replay')
for filename, title in [('feedback_pre_post.csv', 'Immediate feedback reconstruction'),
                        ('feedback_transfer.csv', 'Feedback transfer / replay audit')]:
    rows = read_csv(CHECKPOINTS / filename)
    table(rows, title, limit=80, collapsed=True)
ranking = [row for row in cohort_groups if row.get('cohort') == 'stencil2_feedback'
           and row.get('model_label') == 'stencil2_final' and row.get('policy') == 'production'
           and isinstance(row.get('predicted_full_cost'), (int, float))
           and np.isfinite(row['predicted_full_cost'])]
if ranking:
    table(sorted(ranking, key=lambda row: row['predicted_full_cost']),
          'Final stencil model re-ranking of its archived feedback: replay, not a new PSO run',
          columns=['round', 'ITM_Rc', 'ETM_Rc', 'true_full_cost', 'predicted_full_cost', 'delta_mae', 'zero_delta_mae'],
          limit=10)
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    ax.scatter(values(ranking, 'true_full_cost'), values(ranking, 'predicted_full_cost'), s=25)
    low = min(np.nanmin(values(ranking, 'true_full_cost')), np.nanmin(values(ranking, 'predicted_full_cost')))
    high = max(np.nanmax(values(ranking, 'true_full_cost')), np.nanmax(values(ranking, 'predicted_full_cost')))
    ax.plot([low, high], [low, high], 'k--', lw=1)
    ax.set(xlabel='Finesse full cost', ylabel='Final-model predicted full cost', title='Archived stencil feedback · exposed replay')
    ax.grid(alpha=.2)
    show_figure(fig, 'final_feedback_cost_replay')
for directory in (TRAJECTORY, CHECKPOINTS):
    for path in sorted(directory.glob('*.png')):
        if path.name not in ('online_cost_power.png', 'online_responses.png', 'online_geometry.png'):
            display(Markdown('**Saved diagnostic: ' + path.stem.replace('_', ' ') + '**'))
            show_saved(path)
json_panel('Complete checkpoint audit summary, metric definitions, and limitations', checkpoint_summary)
""")

    add("markdown", r"""
## Cached-grid search diagnostic

When available, this section evaluates the saved stencil checkpoints against
the existing **50 × 50 cached Finesse grid**. It helps distinguish a good
archived PSO candidate from a calibrated cost landscape. The regular grid
covers the ROC domain more broadly than the adaptive feedback cohort, but is
not asserted to be spatially independent of training locations. A coarse grid
can miss a narrow optimum.

The full-grid prediction uses an analytic G-factor guard; saved native-adapter
spot checks examine that approximation at selected points. It is not a native
beam-trace verification of every grid point. No new Finesse powers are solved.
The cache records detector/objective/step settings but lacks a complete optical-
model source hash. Its provenance and independence are weaker than the run's
saved initial-validation and feedback records. Initial validation has traceable
provenance but was repeatedly used for checkpoint selection; it is not an
independent final test. This grid is reused across analyses, not a new simulation.
""")

    add("code", r"""
GRID = OUTPUTS / 'stencil_run2_grid'
if (GRID / 'summary.json').exists():
    grid_summary = read_json(GRID / 'summary.json')
    json_panel('Cached-grid conditions, metrics, minima, and limitations', grid_summary)
    show_saved(GRID / 'overview.png')
    table(read_csv(GRID / 'native_guard_spotchecks.csv'), 'Analytic-G guard versus native-adapter spot checks', limit=30, collapsed=True)
else:
    display(Markdown('No cached-grid diagnostic was saved at refresh time. The online and same-cohort results above remain available.'))
""")

    add("markdown", r"""
## Evidence and reproducibility

This notebook reads the original metadata and derived audit files. The audits
retain source hashes, split/normalization checks, and complete records. Run
directories and checkpoint formats remain under the separate stencil namespace.
Refreshing this notebook does not regenerate labels or change model weights.

To regenerate the executed notebook from the repository root:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_stencil_run2_notebook.py --execute
```

Consult the written findings for the interpretation and next experiment. An
scale comparison should consider both verified search outcomes and
same-label errors relative to the flat-response baseline.
""")

    add("code", r"""
evidence = []
for directory in (TRAJECTORY, CHECKPOINTS, GRID):
    if not directory.exists():
        continue
    for path in sorted(directory.iterdir()):
        if path.is_file():
            evidence.append({'artifact': str(path.relative_to(ROOT)), 'bytes': path.stat().st_size})
table(evidence, 'Complete diagnostic artifact inventory', limit=120, collapsed=True)
print('Refresh complete. Notebook computations used saved labels and predictions only.')
""")

    for index, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            ast.parse(source(cell), filename=f"stencil run2 cell {index}")
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python (ligoopt)", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": sys.version.split()[0]},
            "stencil_run2_refresh": {
                "python": sys.executable,
                "command": "/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_stencil_run2_notebook.py --execute",
                "target_variant": "stencil", "target_run": 2,
                "reference_variant": "stencil", "reference_run": 1,
                "reads_saved_artifacts_only": True,
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    notebook = build_notebook()
    if args.execute:
        execute_notebook(notebook, TARGET)
    TARGET.write_text(json.dumps(notebook, indent=1) + "\n")
    print(TARGET)


if __name__ == "__main__":
    main()
