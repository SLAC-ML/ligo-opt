"""Build the executed stencil run4 replenishment overview from saved audits."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys

from build_run4_notebook import make_cell, set_source, source
from build_run7_notebook import execute_notebook
from build_stencil_run3_notebook import build_notebook as previous_notebook


HERE = Path(__file__).resolve().parent
TARGET = HERE / 'results_overview_stencil_run4.ipynb'


def build_notebook():
    notebook = previous_notebook()
    for index, cell in enumerate(notebook['cells']):
        text = source(cell)
        for old, new in (
            ('stencil_run3', 'stencil_run4'), ('stencil-run3', 'stencil-run4'),
            ('stencil run3', 'stencil run4'), ('STENCIL_RUN3', 'STENCIL_RUN4'),
            ('stencil3', 'stencil4'), ('Run3', 'Run4'),
            ('for n in (1, 2, 3)', 'for n in (1, 2, 3, 4)'),
        ):
            text = text.replace(old, new)
        text = text.replace("['C0', 'C0', 'C1', 'C1', 'C2', 'C2']", "['C0', 'C0', 'C1', 'C1', 'C2', 'C2', 'C3', 'C3']")
        set_source(cell, text)
        cell['id'] = f'stencil-run4-{index:02d}'
    cells = notebook['cells']
    set_source(cells[0], r"""# Stencil run4: results overview

This is **stencil run4**, under `MLP/stencil/`, compared with completed stencil
runs 1–3. Run4 adds **17 new stable training stencils** to run3's existing 63,
keeps the **same 15 validation designs**, and reserves **five new test designs**
outside fitting and checkpoint selection. The effective dataset is **80 training
+ 15 validation + 5 test designs**. Each complete design contains five powers.

The original 500-row dataset is unchanged, including excluded unstable groups.
The training extension is separate; the test labels were generated after all
forty feedback rounds and checkpoint selection finished. Roles and geometries
were recorded before generating any new powers. New coordinates were selected
for coverage using geometry only. This tests added stable-region coverage; it
does not isolate sample count from the positions or label difficulty of additions.

Run4 retains run3's all-five stability gate, architecture, float64 precision,
λ = 10, multiplier 0.1, effective response scale 0.892519708813148 W, run2 input
normalization, update budgets, newest-feedback weight 100, and PSO seed schedule.
Weights start fresh. This is one adaptive schedule, not repeated-seed evidence.

Run all cells with the **ligoopt** kernel to refresh saved evidence. No fitting,
PSO, or new Finesse power solves run. See [the written report](STENCIL_RUN4_FINDINGS.html)
and [the run3 report](STENCIL_RUN3_FINDINGS.html).
""")
    set_source(cells[2], r"""## Saved controls and stable training additions

For the repository's signed ROCs, \(G=(1+L/R_{\rm ITM})(1-L/R_{\rm ETM})\),
with \(L=3994.47\ \mathrm m\). Nominal and all four ±0.33% partner geometries
must satisfy strict \(0<G<1\). This is geometric eligibility, not a guarantee
of locking or high power. Stable zero-power labels remain eligible.

The original 80/20 split has 63 stable training and 15 stable validation groups.
Only training receives the 17 additions. Preprocessing is copied from run2 and
stays fixed; original reference row counts preserve optimizer updates. Test
labels never enter replay or selection, and five tests provide limited evidence.
""")
    controls = source(cells[3]).replace(
        "{'control': 'original / eligible train / eligible validation designs', 'value': '100 / 63 / 15'},",
        "{'control': 'original designs / original eligible training', 'value': '100 / 63'},\n"
        "    {'control': 'supplemental training / total training / unchanged validation / reserved test', 'value': '17 / 80 / 15 / 5'},",
    )
    controls += "\nmanifest = read_json(ROOT / 'MLP/stencil/experiments/run4/manifest.json')\n"
    controls += "panel('Predetermined geometry roles and source hashes', manifest)\n"
    controls += "table(read_csv(ROOT / 'MLP/stencil/experiments/run4/designs.csv'), 'The 17 new training and five reserved test geometries', limit=22)\n"
    controls += r"""
distribution_rows = [{'cohort': name, **row} for name, row in checkpoints['label_distributions'].items()]
table(distribution_rows, 'True label ranges: added coverage includes harder response regimes', columns=[
    'cohort', 'design_count', 'nominal_power_min_w', 'delta_abs_median_w', 'delta_rms_w',
    'delta_abs_max_w', 'response_abs_above_effective_scale_count', 'response_count', 'all_five_g_min'])
all_groups = read_csv(CHECKPOINTS / 'cohort_groups.csv')
fig, ax = plt.subplots(figsize=(8, 6))
for cohort, title, marker in [('initial_train_stable', 'Original stable training: 63', 'o'),
                              ('initial_validation_stable', 'Unchanged validation: 15', 'x'),
                              ('supplemental_training', 'New training: 17', 's'),
                              ('reserved_test', 'Reserved tests: 5', 'D')]:
    rows = [row for row in all_groups if row['model_label'] == 'stencil4_base'
            and row['policy'] == 'production' and row['cohort'] == cohort]
    ax.scatter([row['ITM_Rc'] for row in rows], [row['ETM_Rc'] for row in rows],
               label=title, marker=marker, s=40, alpha=.85)
ax.set(xlabel='Nominal ITM ROC [m]', ylabel='Nominal ETM ROC [m]',
       title='Initial stable cohorts and predetermined new designs', xlim=(-4134, -1434), ylim=(1745, 4245))
ax.grid(alpha=.2)
ax.legend(fontsize=9)
show_figure(fig, 'initial_and_supplemental_coverage')
"""
    set_source(cells[3], controls)
    set_source(cells[6], r"""## Same-design validation, supplemental training, and feedback

`initial_validation_stable` contains the **same fifteen selection-holdout
designs** for every model. They were excluded from fitting but repeatedly used
to select checkpoints, so they are not an independent final test.

The 17 `supplemental_training` designs are fitted by run4 base/final models.
Comparisons with earlier models on those labels involve different training
exposure. Likewise, each final model has fitted its own feedback through replay.
Cross-run feedback is label-unseen but adaptive and spatially correlated.
The reserved-test section separately compares all models on the five new labels.
""")
    shared = source(cells[7])
    shared += "\ntable([row for row in cohorts if row['cohort'] == 'supplemental_training' and row['policy'] == 'production'], 'New training extension: run4 has fitting exposure', columns=columns)\n"
    set_source(cells[7], shared)

    test_markdown = r"""## Five new reserved test designs

These five designs supplied **25 Finesse powers and twenty signed responses**.
Their labels were excluded from all models' fitting and checkpoint selection.
The post-run comparison uses exactly the same labels for all eight base/final
models. The diagnostic audit independently reconstructs these results and checks
their saved provenance. No new simulations are needed to refresh this section.

The geometry-only coverage selection makes this a small, targeted test cohort,
not a random estimate over the entire domain. Per-design results help show
whether a single difficult location dominates the mean. A zero-response baseline
predicts no perturbation change on the same labels. Now that these results have
been inspected, future reuse should be treated as a development comparison.
"""
    test_code = r"""
TEST = ROOT / 'MLP/stencil/data/run4/evaluation'
test_summary = read_json(TEST / 'summary.json')
test_metrics = read_csv(TEST / 'metrics.csv')
test_powers = read_csv(TEST / 'powers.csv')
table(test_metrics, 'Same five reserved test designs: all eight frozen checkpoints', columns=[
    'model_label', 'nominal_power_mae_w', 'power_mae_w', 'delta_mae_w',
    'zero_response_delta_mae_w', 'delta_to_zero_response_ratio', 'full_cost_mae',
    'predicted_invalid_cost_on_true_finite_count'])
panel('Saved post-training test comparison and exposure checks', test_summary)
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
x = np.arange(len(test_metrics))
labels = [row['model_label'].replace('stencil_run', 'Run').replace('_', ' ') for row in test_metrics]
for ax, key, title in zip(axes,
    ('nominal_power_mae_w', 'delta_mae_w', 'full_cost_mae'),
    ('Nominal power MAE [W]', 'Signed-response MAE [W]', 'Full-cost MAE')):
    ax.bar(x, [row[key] for row in test_metrics], color=[f'C{n}' for n in range(4) for _ in range(2)])
    if key == 'delta_mae_w':
        ax.axhline(test_metrics[0]['zero_response_delta_mae_w'], color='black', ls='--', label='Zero response')
        ax.legend()
    ax.set_xticks(x, labels, rotation=50, ha='right')
    ax.set(ylabel=title, title='Same five reserved designs')
    ax.grid(axis='y', alpha=.2)
fig.tight_layout()
show_figure(fig, 'reserved_test_metrics')

per_design = []
for n in (1, 2, 3, 4):
    for design in range(5):
        current = [row for row in test_powers if row['model_label'] == f'stencil_run{n}_final'
                   and row['design_index'] == design and row['direction'] != 'nominal']
        assert len(current) == 4
        per_design.append({'run': n, 'design_index': design,
            'itm_roc_m': current[0]['itm_roc_m'], 'etm_roc_m': current[0]['etm_roc_m'],
            'delta_mae_w': float(np.mean([abs(row['predicted_delta_w'] - row['true_delta_w']) for row in current])),
            'zero_response_delta_mae_w': float(np.mean([abs(row['true_delta_w']) for row in current]))})
table(per_design, 'Final models on each reserved test geometry', limit=20)
fig, ax = plt.subplots(figsize=(9, 4))
for n in (1, 2, 3, 4):
    rows = [row for row in per_design if row['run'] == n]
    ax.plot([row['design_index'] for row in rows], [row['delta_mae_w'] for row in rows], 'o-', label=f'Run{n} final')
ax.plot(range(5), [row['zero_response_delta_mae_w'] for row in per_design if row['run'] == 4], 'k--', label='Zero response')
ax.set(xlabel='Reserved design index', ylabel='Signed-response MAE [W]', xticks=range(5))
ax.grid(alpha=.2)
ax.legend()
show_figure(fig, 'reserved_test_per_design')
"""
    cells[4:4] = [make_cell('markdown', test_markdown, 'stencil-run4-test-intro'),
                   make_cell('code', test_code.strip() + '\n', 'stencil-run4-test-results')]
    for index, cell in enumerate(cells):
        if cell['cell_type'] == 'code':
            ast.parse(source(cell), filename=f'stencil run4 cell {index}')
    notebook['metadata'] = {
        'kernelspec': {'display_name': 'Python (ligoopt)', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': sys.version.split()[0]},
        'stencil_run4_refresh': {
            'python': sys.executable, 'target_variant': 'stencil', 'target_run': 4,
            'reference_runs': [1, 2, 3], 'reads_saved_artifacts_only': True,
            'command': '/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_stencil_run4_notebook.py --execute',
        },
    }
    return notebook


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
