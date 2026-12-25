"""Build and optionally execute the saved-artifact stencil run3 overview.

Run with the repository's ligoopt Python. No fitting, PSO or power solves run.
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
TARGET = HERE / "results_overview_stencil_run3.ipynb"


def build_notebook():
    cells = []

    def add(kind, text):
        cells.append(make_cell(kind, text.strip() + "\n", f"stencil-run3-{len(cells):02d}"))

    add("markdown", r"""
# Stencil run3: results overview

This is **stencil run3**, under `MLP/stencil/`, compared with stencil runs 1 and 2.
The new intervention requires **all five geometries** to satisfy strict
\(0<G<1\) before NN prediction or Finesse power evaluation, and excludes
unstable whole stencils from training and checkpoint selection. Geometric
stability does not guarantee locking or high power; stable zero-power labels
remain eligible.

Run3 retains run2's architecture, float64 precision, λ = 10, scale multiplier
0.1, effective scale 0.892519708813148 W, original normalization, split seed,
PSO seed schedule, and optimizer-update budgets. Weights start fresh. Original
labels and original 80/20 split identities remain on disk; the eligible subset
contains **63 training and 15 validation designs**. This is a combined search-
domain and training-domain change, not a separate test of each component.

Run all cells with the **ligoopt** kernel to refresh from completed saved-artifact
audits. This notebook does not train, launch PSO, or solve new optical powers.
Read [STENCIL_RUN3_FINDINGS.html](STENCIL_RUN3_FINDINGS.html) for the interpretation
and [the run2 report](STENCIL_RUN2_FINDINGS.html) for the preceding scale test.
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
TRAJECTORY = OUTPUTS / 'stencil_run3_trajectory'
CHECKPOINTS = OUTPUTS / 'stencil_run3_checkpoints'
GRID = OUTPUTS / 'stencil_run3_grid'
FIGURES = OUTPUTS / 'stencil_run3_notebook'
FIGURES.mkdir(parents=True, exist_ok=True)

def read_json(path):
    return json.loads(Path(path).read_text())

def read_csv(path):
    with Path(path).open(newline='') as handle:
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
                except (ValueError, TypeError):
                    pass
    return rows

def table(rows, title='', columns=None, limit=60, collapsed=False):
    if title:
        display(Markdown('**' + title + '**'))
    if not rows:
        display(Markdown('No rows for this table.'))
        return
    columns = columns or list(dict.fromkeys(key for row in rows for key in row))
    def fmt(value):
        return f'{value:.8g}' if isinstance(value, float) else str(value)
    text = '<table><thead><tr>' + ''.join('<th>' + html.escape(str(k)) + '</th>' for k in columns) + '</tr></thead><tbody>'
    text += ''.join('<tr>' + ''.join('<td>' + html.escape(fmt(row.get(k, ''))) + '</td>' for k in columns) + '</tr>' for row in rows[:limit])
    text += '</tbody></table>'
    if len(rows) > limit:
        text += f'<p>Showing {limit} of {len(rows)} rows; complete records remain in the CSV.</p>'
    if collapsed:
        text = '<details><summary>Expand table</summary>' + text + '</details>'
    display(HTML('<div style="overflow:auto;max-height:700px">' + text + '</div>'))

def panel(title, value):
    display(HTML('<details><summary>' + html.escape(title) + '</summary><pre>' + html.escape(json.dumps(value, indent=2)) + '</pre></details>'))

def show_saved(path):
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    display(Image(filename=str(path)))

def show_figure(fig, name):
    fig.savefig(FIGURES / (name + '.png'), dpi=140, bbox_inches='tight')
    plt.show()
    plt.close(fig)

metadata = read_json(ROOT / 'MLP/stencil/data/run3/metadata.json')
trajectory = read_json(TRAJECTORY / 'summary.json')
checkpoints = read_json(CHECKPOINTS / 'summary.json')
grid = read_json(GRID / 'summary.json')
online = trajectory['online']
rounds = read_csv(TRAJECTORY / 'online_rounds.csv')
online_rows = read_csv(TRAJECTORY / 'online_rows.csv')
cohorts = read_csv(CHECKPOINTS / 'cohort_metrics.csv')
audit = read_csv(CHECKPOINTS / 'checkpoint_audit.csv')
history = read_csv(CHECKPOINTS / 'training_history.csv')
updates = read_csv(CHECKPOINTS / 'feedback_pre_post.csv')
deltas = read_csv(CHECKPOINTS / 'cohort_deltas.csv')
LABELS = {f'stencil{n}_{stage}': f'Run{n} {stage}' for n in (1, 2, 3) for stage in ('base', 'final')}
print('Loaded saved metadata, labels, and completed audit evidence. No fitting or optical power solves.')
""")

    add("markdown", r"""
## Saved controls and the stability mask

For this repository's signed ROCs,
\[
G=(1+L/R_\mathrm{ITM})(1-L/R_\mathrm{ETM}),\quad L=3994.47\ \mathrm m.
\]
The mask checks the nominal and four actual ±0.33% partner geometries. Both
critical boundaries are excluded. Whole groups are filtered independently of
their power labels. Run3 copies only run2's preprocessing, not its learned
weights. Filtering changes sample coverage and validation membership; the
original reference row counts preserve the number of optimizer updates.
""")

    add("code", r"""
settings = metadata['settings']
table([
    {'control': 'variant / run', 'value': 'stencil / 3'},
    {'control': 'architecture', 'value': str(settings['stencil']['model_config'])},
    {'control': 'base training', 'value': str(settings['training']['base'])},
    {'control': 'fine-tuning', 'value': str(settings['training']['finetune'])},
    {'control': 'original / eligible train / eligible validation designs', 'value': '100 / 63 / 15'},
    {'control': 'PSO seed / per-round seeds', 'value': str(settings['pso']['seed']) + ' / ' + str(settings['pso']['round_seeds'])},
], 'Recorded experiment controls')
panel('Complete saved run3 metadata', metadata)
panel('Audited trajectory controls', trajectory.get('controls', {}))
panel('Audited checkpoint controls and eligibility', checkpoints.get('controls', checkpoints))
for name in ('initial_eligibility.csv', 'data_counts.csv'):
    if (CHECKPOINTS / name).exists():
        table(read_csv(CHECKPOINTS / name), name, collapsed=True, limit=110)
""")

    add("markdown", r"""
## Original online predictions and Finesse-verified optimization

Each prediction below was recorded **before** fitting that round's feedback.
The searches choose different designs, so online errors are not paired accuracy
comparisons. A zero-response baseline predicts ΔP = 0 on the same labels.
The best verified cost ranks actual Finesse results; the lowest NN prediction
need not identify the best verified design.
""")

    add("code", r"""
online_table = []
for n in (1, 2, 3):
    result = online[f'stencil_run{n}']
    online_table.append({'run': n, **{key: result[key] for key in (
        'best_true_full_cost', 'best_true_full_cost_round', 'true_full_cost_mean',
        'last_true_full_cost', 'nominal_power_mae', 'power_mae', 'delta_mae',
        'zero_response_delta_mae_w', 'delta_mae_divided_by_zero_response_mae',
        'full_cost_mae', 'all_five_geometrically_stable_groups')}})
table(online_table, 'Original online outcomes on each run’s own chosen designs')
for name in ('online_cost_power.png', 'online_geometry.png', 'online_responses.png'):
    if (TRAJECTORY / name).exists():
        show_saved(TRAJECTORY / name)
table([row for row in rounds if row['run_label'] == 'stencil_run3'], 'Run3: all forty original rounds',
      columns=['round', 'checkpoint_round', 'itm_roc', 'etm_roc', 'predicted_total_cost',
               'true_total_cost', 'nominal_power', 'predicted_nominal_power', 'delta_mae',
               'zero_response_delta_mae', 'g_min_five', 'g_max_five'], limit=40, collapsed=True)
""")

    add("markdown", r"""
## Same-design validation and feedback comparisons

`initial_validation_stable` contains the same **15 selection-holdout designs**
for all six checkpoints. These labels were repeatedly used for checkpoint
selection, so they are not an untouched test set. The five excluded validation
designs lie outside run3's permitted domain; raw outputs there are extrapolation,
and infinite guarded costs are exclusions rather than accuracy failures.

Feedback tables compare models **within** each common labeled cohort. A final
checkpoint has fitted its own feedback through replay. Cross-run labels may be
unseen but remain adaptive and spatially correlated.
""")

    add("code", r"""
columns = ['model_label', 'cohort', 'policy', 'exposure', 'groups', 'nominal_power_mae',
           'power_mae', 'delta_mae', 'zero_delta_mae', 'delta_to_zero_ratio',
           'delta_sign_accuracy_1e4', 'full_cost_mae', 'predicted_invalid_cost_count']
table([row for row in cohorts if row['cohort'] == 'initial_validation_stable' and row['policy'] == 'production'],
      'Common all-five-stable validation designs', columns=columns)
for n in (1, 2, 3):
    table([row for row in cohorts if row['cohort'] == f'stencil{n}_feedback' and row['policy'] == 'production'],
          f'Same-design comparison: run{n} feedback', columns=columns)
table([row for row in cohorts if row['cohort'] == 'initial_validation_excluded'],
      'Excluded validation geometries: inspect raw versus production policy', columns=columns, collapsed=True)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, cohort in zip(axes, ['initial_validation_stable', 'stencil2_feedback', 'stencil3_feedback']):
    selected = [row for row in cohorts if row['cohort'] == cohort and row['policy'] == 'production']
    x = np.arange(len(selected))
    ax.bar(x, [1000 * row['delta_mae'] for row in selected], color=['C0', 'C0', 'C1', 'C1', 'C2', 'C2'][:len(selected)])
    if selected:
        ax.axhline(1000 * selected[0]['zero_delta_mae'], color='black', ls='--', label='Zero response')
    ax.set_xticks(x, [LABELS.get(row['model_label'], row['model_label']) for row in selected], rotation=50, ha='right')
    ax.set(title=cohort.replace('_', ' '), ylabel='Signed-response MAE [mW]')
    ax.grid(axis='y', alpha=.2)
    ax.legend()
fig.tight_layout()
show_figure(fig, 'shared_response_metrics')
""")

    add("markdown", r"""
## Fine-tuning and checkpoint selection

Pre/post errors refer to the **same newest design** before and immediately
after its update. Final replay includes fitting exposure. Checkpoint scores use
nominal loss plus ten times scaled difference loss on each run's own validation
domain. Run3's eligible validation domain differs from the earlier runs, so
their recorded joint scores do not share the same label population.
""")

    add("code", r"""
update_table = []
for n in (1, 2, 3):
    for stage in ('pre', 'post', 'final'):
        current = [row for row in updates if row['variant'] == f'stencil{n}' and row['stage'] == stage]
        assert len(current) == 40, (n, stage, len(current))
        update_table.append({'run': n, 'stage': stage, **{key: float(np.mean([row[key] for row in current]))
            for key in ('nominal_power_mae', 'delta_mae', 'full_cost_mae', 'delta_to_zero_ratio')}})
table(update_table, 'Mean errors on each run’s own forty designs')
table([row for row in audit if row['round'] == 0], 'Base checkpoint checks', collapsed=True)
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for n in (1, 2, 3):
    rows = [row for row in history if row['variant'] == f'stencil{n}' and row['round'] == 0]
    for ax, key in zip(axes, ('selection_score', 'validation_delta_loss')):
        valid = [row for row in rows if isinstance(row.get(key), (int, float)) and row[key] > 0]
        ax.semilogy([row['epoch'] for row in valid], [row[key] for row in valid], label=f'Run{n}')
        ax.set(xlabel='Epoch', ylabel=key.replace('_', ' '))
        ax.grid(alpha=.2)
        ax.legend()
fig.suptitle('Recorded base histories · different scales/domain across runs')
fig.tight_layout()
show_figure(fig, 'base_training_histories')
""")

    add("markdown", r"""
## Inspect one feedback round

Set `SELECTED_ROUND` to any integer from 1 through 40, then rerun this cell.
The left panel uses the originally recorded pre-update NN responses. The right
uses the final model on that same design and includes training exposure.
Signed responses are shown directly; power-error cancellation can hide
nominal bias. ITM and ETM use their actual distinct ROC step sizes.
""")

    add("code", r"""
SELECTED_ROUND = None  # None selects run3's best Finesse-verified round.
selected_round = SELECTED_ROUND or int(online['stencil_run3']['best_true_full_cost_round'])
assert 1 <= selected_round <= 40
selected = [row for row in online_rows if row['run_label'] == 'stencil_run3' and row['round'] == selected_round]
replay = [row for row in deltas if row['model_label'] == 'stencil3_final' and row['cohort'] == 'stencil3_feedback'
          and row['policy'] == 'production' and row['round'] == selected_round]
table([row for row in rounds if row['run_label'] == 'stencil_run3' and row['round'] == selected_round],
      f'Original round {selected_round} record', collapsed=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, rows, pred_key, true_key, title in (
    (axes[0], selected, 'predicted_delta_power', 'delta_power', 'Original online NN: before fitting this design'),
    (axes[1], replay, 'predicted_delta', 'true_delta', 'Final NN: exposed replay')):
    by_direction = {row['direction']: row for row in rows}
    for mirror, color in [('ITM', 'C0'), ('ETM', 'C1')]:
        names = [mirror + '_minus', mirror + '_plus']
        if all(name in by_direction for name in names):
            truth = [1000 * by_direction[names[0]][true_key], 0, 1000 * by_direction[names[1]][true_key]]
            prediction = [1000 * by_direction[names[0]][pred_key], 0, 1000 * by_direction[names[1]][pred_key]]
            ax.plot([-1, 0, 1], truth, 'o-', color=color, label=mirror + ' Finesse')
            ax.plot([-1, 0, 1], prediction, 's--', color=color, label=mirror + ' NN')
    ax.axhline(0, color='gray', lw=.7)
    ax.set(title=title, xlabel='Signed perturbation step', ylabel='ΔP [mW]')
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
fig.suptitle(f'Stencil run3 round {selected_round}: signed responses')
fig.tight_layout()
show_figure(fig, f'selected_round_{selected_round}_responses')
""")

    add("markdown", r"""
## Existing 50 × 50 Finesse cost grid

This is the same cached grid used in the previous reports. Comparisons use the
**common all-five-stable mask** for every checkpoint; rejected geometries are
counted separately from invalid predictions inside the permitted domain.
The cache stores costs, not the five powers, so grid ΔP MAE is unavailable.
The best cached point is the best sampled Finesse cost, not a continuous optimum.
The NN grid minimum is the point minimizing a model's prediction; its cached
true cost checks whether that preference is justified. The online best instead
ranks the forty Finesse-verified PSO candidates.

Grid inference uses the analytic guard followed by native beam tracing and NN
inference on every permitted point for every checkpoint; it does not rerun
Finesse power simulations. This reused grid is a retrospective
calibration diagnostic, with weaker provenance than the saved run labels and
no asserted spatial independence from training locations.
""")

    add("code", r"""
panel('Grid masks, metrics, minima, provenance, and limitations', grid)
for path in sorted(GRID.glob('*.csv')):
    if path.name not in ('grid_predictions.csv', 'grid_points.csv'):
        table(read_csv(path), path.name, limit=20, collapsed=True)
for path in sorted(GRID.glob('*.png')):
    display(Markdown('**' + path.stem.replace('_', ' ') + '**'))
    show_saved(path)
""")

    add("markdown", r"""
## Complete evidence and reproducibility

The audit summaries record exact source hashes, checks, policies, and metric
denominators. Original HDF5 files, checkpoints, and production cost logs are
unchanged. Feedback replay is not an independent test. Matching recorded seeds
allows different adaptive paths; this is one schedule, not repeated-seed evidence.

Regenerate this executed notebook from the repository root:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_stencil_run3_notebook.py --execute
```
""")

    add("code", r"""
for title, summary in [('Trajectory', trajectory), ('Checkpoints', checkpoints)]:
    panel(title + ': complete audit summary', summary)
table([{'artifact': str(path.relative_to(ROOT)), 'bytes': path.stat().st_size}
       for directory in (TRAJECTORY, CHECKPOINTS, GRID) for path in sorted(directory.iterdir()) if path.is_file()],
      'Complete artifact inventory', limit=150, collapsed=True)
print('Refresh complete: saved-artifact analysis only.')
""")

    for index, cell in enumerate(cells):
        if cell['cell_type'] == 'code':
            ast.parse(source(cell), filename=f'stencil run3 cell {index}')
    return {
        'cells': cells,
        'metadata': {
            'kernelspec': {'display_name': 'Python (ligoopt)', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': sys.version.split()[0]},
            'stencil_run3_refresh': {
                'python': sys.executable,
                'command': '/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_stencil_run3_notebook.py --execute',
                'target_variant': 'stencil', 'target_run': 3, 'reference_runs': [1, 2],
                'reads_saved_artifacts_only': True,
            },
        },
        'nbformat': 4, 'nbformat_minor': 5,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    notebook = build_notebook()
    if args.execute:
        execute_notebook(notebook, TARGET)
    TARGET.write_text(json.dumps(notebook, indent=1) + '\n')
    print(TARGET)


if __name__ == '__main__':
    main()
