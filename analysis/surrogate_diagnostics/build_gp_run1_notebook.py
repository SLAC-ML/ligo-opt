"""Build the first GP-run overview from saved diagnostics and online records only."""

import argparse
import json
from pathlib import Path

from build_run4_notebook import make_cell
from build_run7_notebook import execute_notebook


HERE = Path(__file__).resolve().parent
TARGET = HERE / "results_overview_gp_run1.ipynb"


def build_notebook():
    sections = [
        ("markdown", """# GP stencil run1: first-run results overview

The best new online design has verified cost **0.002474690869**, reached in
round **8**. The initial-training incumbent remains better at
**0.002473962582**, so this run does not improve the best verified design.

This report reads the saved base/final diagnostics, cached grid, and forty
online-round records. It does not fit a model, launch PSO, or run optical
simulations. Use the **ligoopt** Python kernel to refresh the tables and embedded
figures. The validation cohort contains fifteen designs; the previously
examined cached grid is a development diagnostic, not an independent test.
See [the full written findings](GP_RUN1_FINDINGS.html).
"""),
        ("code", """from pathlib import Path
from collections import Counter
import hashlib
import html
import json
import numpy as np
from IPython.display import display, Image, HTML

def table(rows, columns=None):
    if not rows:
        return
    columns = columns or list(dict.fromkeys(k for row in rows for k in row))
    header = ''.join('<th>' + html.escape(str(k)) + '</th>' for k in columns)
    body = ''.join('<tr>' + ''.join('<td>' + html.escape(str(row.get(k, ''))) + '</td>'
                                   for k in columns) + '</tr>' for row in rows)
    display(HTML('<table><tr>' + header + '</tr>' + body + '</table>'))

def show_saved(path, caption):
    display(HTML('<p><strong>' + html.escape(caption) + '</strong></p>'))
    if path.is_file():
        display(Image(filename=str(path)))
    else:
        print('Optional saved figure not available:', path.relative_to(ROOT))

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'run.py').is_file())
DIAGNOSTICS = ROOT / 'analysis/surrogate_diagnostics'
SAVED = DIAGNOSTICS / 'outputs/gp_stencil_run1'
REPORT = DIAGNOSTICS / 'outputs/gp_stencil_run1_report'
RUN = ROOT / 'archive/GP/stencil/data/run1'
summaries = {name: json.loads((SAVED / name / 'summary.json').read_text())
             for name in ('base', 'final')}
result = json.loads((RUN / 'final_result.json').read_text())
rounds = sorted((json.loads(path.read_text()) for path in (RUN / 'rounds').glob('round*.json')
                 if path.stem.removeprefix('round').isdigit()),
                key=lambda row: row['round'])
assert [r['round'] for r in rounds] == list(range(1, 41)), 'Expected forty complete rounds'
assert [(r['round'], r['physical_record']['cost']) for r in rounds] == [
    (r['round'], r['physical_record']['cost']) for r in result['rounds']]
display(result['physics'])
table([{'checkpoint': name, 'training_designs': summary['training']['design_count'],
        'validation_designs': summary['validation']['design_count'],
        'kernel': summary['model']['config']['kernel'],
        'noise_variance': summary['model']['config']['noise_variance'],
        'prediction_kind': summary['prediction_kind']}
       for name, summary in summaries.items()])
"""),
        ("markdown", """## Saved training and validation accuracy

Compare each signed-response error with the zero-response predictor on the
same labels. The final validation response MAE is approximately **2.214 W**,
versus **0.039697 W** for zero response. Nearly exact training interpolation
does not establish accuracy on the held-out designs. Base and final training
metrics cover different numbers of designs because feedback expands training.
"""),
        ("code", """metric_keys = ['design_count', 'nominal_power_mae_w', 'power_mae_w', 'delta_mae_w',
               'zero_response_delta_mae_w', 'delta_to_zero_response_ratio',
               'response_sign_accuracy', 'full_cost_mae',
               'jointly_finite_cost_design_count', 'invalid_power_prediction_count']
table([{'checkpoint': name, 'cohort': cohort,
        **{key: summary[cohort].get(key) for key in metric_keys}}
       for cohort in ('validation', 'training') for name, summary in summaries.items()])
show_saved(REPORT / 'validation_errors.png', 'Base and final validation errors')
"""),
        ("markdown", """## Uncertainty by target head

These intervals describe the latent GP target functions in their raw target
units. They are not calibrated confidence intervals for the nonlinear physical
cost. Each validation head has only fifteen observations; one design changes
coverage by about 6.7 percentage points. The saved coverage fields are fractions
despite their `percent` suffix; the table converts them to percentages.
"""),
        ("code", """uncertainty_rows = []
for cohort in ('validation', 'training'):
    for name, summary in summaries.items():
        for head, metrics in summary[cohort]['target_uncertainty']['per_output'].items():
            uncertainty_rows.append({
                'checkpoint': name, 'cohort': cohort, 'head': head,
                'observed_count': metrics['observed_count'],
                'target_mae': metrics['mae'], 'mean_latent_std': metrics['mean_latent_std'],
                'coverage_68_pct': 100 * metrics['coverage_68_percent'],
                'coverage_95_pct': 100 * metrics['coverage_95_percent'],
                'mean_95_interval_width': metrics['mean_95_interval_width']})
table(uncertainty_rows)
"""),
        ("markdown", """## Original online search and the retained incumbent

Proposal predictions precede each round's feedback update. The reported online
errors therefore use the original prospective predictions. `best_online` is
the best newly evaluated design; `best_verified` also includes the initial
training designs. Keep those records separate when judging improvement.
"""),
        ("code", """online_cost = np.array([r['physical_record']['cost'] for r in rounds], dtype=float)
proposal_cost = np.array([r['proposal']['cost_at_mean_targets'] for r in rounds], dtype=float)
power_order = ['nominal', 'ITM_plus', 'ITM_minus', 'ETM_plus', 'ETM_minus']
true_power = np.array([[r['physical_record']['powers'][key] for key in power_order]
                       for r in rounds], dtype=float)
pred_power = np.array([r['proposal']['predicted_powers'] for r in rounds], dtype=float)
true_response = true_power[:, 1:] - true_power[:, :1]
pred_response = pred_power[:, 1:] - pred_power[:, :1]
table([{'record': key, 'source': result[key]['source'], 'round': result[key]['round'],
        'cost': result[key]['cost'], 'ITM_ROC_m': result[key]['params'][0],
        'ETM_ROC_m': result[key]['params'][1]}
       for key in ('best_online', 'best_verified')])
table([{'rounds': len(rounds),
        'accepted_feedback_designs': sum(r['accepted_for_training'] for r in rounds),
        'recorded_online_power_labels': true_power.size,
        'finite_verified_costs': int(np.isfinite(online_cost).sum()),
        'mean_verified_cost': float(np.mean(online_cost)),
        'median_verified_cost': float(np.median(online_cost)),
        'worst_verified_cost': float(np.max(online_cost)),
        'last_verified_cost': float(online_cost[-1]),
        'best_online_above_incumbent_pct': 100 * (result['best_online']['cost'] /
                                                result['best_verified']['cost'] - 1),
        'prospective_nominal_power_mae_w': float(np.mean(abs(pred_power[:, 0] - true_power[:, 0]))),
        'prospective_delta_mae_w': float(np.mean(abs(pred_response - true_response))),
        'zero_response_delta_mae_w': float(np.mean(abs(true_response))),
        'prospective_plugin_cost_mae': float(np.mean(abs(proposal_cost - online_cost)))}])
show_saved(REPORT / 'online_trajectory.png', 'Verified online trajectory and initial incumbent')
show_saved(REPORT / 'finesse_chosen_points.png',
           'Original GP proposals from rounds 1–40 on the cached Finesse true full-cost '
           'ITM/ETM ROC background. Point colors indicate iteration; the connecting '
           'trajectory follows evaluation order. Full domain and close-up of repeated choices.')
"""),
        ("markdown", """## Acquisition behavior and round records

The acquisition uses sampled improvement over the incumbent. Cost at mean
targets is a plug-in estimate and differs from the posterior mean cost.
The recorded sampled 10th–90th percentile range is diagnostic; its empirical
coverage below is measured on adaptively selected candidates.
"""),
        ("code", """rules = Counter(r['proposal']['selection_rule'] for r in rounds)
ei = np.array([r['proposal']['expected_improvement'] for r in rounds], dtype=float)
q10 = np.array([r['proposal']['sampled_cost_q10'] for r in rounds], dtype=float)
q90 = np.array([r['proposal']['sampled_cost_q90'] for r in rounds], dtype=float)
table([{'selection_rule': rule, 'round_count': count} for rule, count in rules.items()])
table([{'zero_EI_rounds': int(np.count_nonzero(ei == 0)),
        'positive_EI_rounds': int(np.count_nonzero(ei > 0)),
        'maximum_EI': float(np.max(ei)),
        'verified_cost_inside_q10_q90_count': int(np.count_nonzero((online_cost >= q10) & (online_cost <= q90))),
        'verified_cost_below_q10_count': int(np.count_nonzero(online_cost < q10)),
        'verified_cost_above_q90_count': int(np.count_nonzero(online_cost > q90)),
        'minimum_valid_sample_fraction': min(r['proposal']['valid_sample_fraction'] for r in rounds)}])
show_saved(REPORT / 'acquisition_diagnostics.png', 'Saved acquisition and uncertainty diagnostics')
round_rows = []
for row in rounds:
    proposal = row['proposal']
    round_rows.append({'round': row['round'], 'verified_cost': row['physical_record']['cost'],
                       'cost_at_mean_targets': proposal['cost_at_mean_targets'],
                       'cost_q10': proposal['sampled_cost_q10'],
                       'cost_median': proposal['sampled_cost_median'],
                       'cost_q90': proposal['sampled_cost_q90'],
                       'expected_improvement': proposal['expected_improvement'],
                       'selection_rule': proposal['selection_rule'],
                       'training_designs': row['training_designs'],
                       'validation_delta_mae_w': row['validation']['delta_mae_w']})
table(round_rows)
"""),
        ("markdown", """## Fixed cached grid: accuracy and low-cost region

The shared grid contains 2,500 designs, including 1,946 eligible stable designs
and a true low-cost core of 697. Low-cost overlap compares equally sized sets
on the saved benchmark definition. Recall falls from **66.6%** at base to
**59.4%** at final. Lower global prediction error and better coverage of the
useful low-cost region are different outcomes. These cached costs do not
provide five-power labels or a continuous optimum.
"""),
        ("code", """grid_rows = []
for name, summary in summaries.items():
    shape = summary['grid']['shape']
    grid_rows.append({'checkpoint': name,
        **{key: shape[key] for key in ['eligible_design_count', 'true_core_design_count',
                                      'global_spearman', 'core_spearman',
                                      'global_cost_mae_finite_only', 'core_cost_mae_finite_only']},
        'low_cost_overlap_pct': 100 * shape['low_cost_region_overlap']['recall'],
        'low_cost_intersection': shape['low_cost_region_overlap']['intersection']})
table(grid_rows)
grids = {}
for name in summaries:
    with np.load(SAVED / name / 'predictions.npz', allow_pickle=False) as archive:
        grids[name] = {key: archive[key] for key in archive.files}
assert np.array_equal(grids['base']['inputs'], grids['final']['inputs'])
assert np.array_equal(grids['base']['all_five_stable'], grids['final']['all_five_stable'])
assert np.array_equal(grids['base']['cached_finesse_cost'],
                      grids['final']['cached_finesse_cost'], equal_nan=True)
grid_minima = []
for name, grid in grids.items():
    values = grid['plugin_cost'].ravel()
    stable = grid['all_five_stable'].ravel()
    eligible = stable & np.isfinite(values)
    index = np.flatnonzero(eligible)[np.argmin(values[eligible])]
    grid_minima.append({'checkpoint': name,
                        'ITM_ROC_m': float(grid['inputs'][index, 0]),
                        'ETM_ROC_m': float(grid['inputs'][index, 1]),
                        'minimum_plugin_cost_on_grid': float(values[index]),
                        'cached_true_cost_at_predicted_minimum': float(grid['cached_finesse_cost'].ravel()[index])})
table(grid_minima)
display(summaries['base']['grid']['benchmark'])
show_saved(REPORT / 'grid_comparison.png', 'Base and final predictions on the common cached grid')
"""),
        ("markdown", """## Saved base and final diagnostic maps

These figures preserve the original saved target parity, power and response,
cost, and uncertainty diagnostics. Their source directories identify the
checkpoint; use the common-grid comparison above for controlled comparisons.
"""),
        ("code", """for name in ('base', 'final'):
    for filename, caption in [
        ('saved_target_parity.png', 'saved target parity'),
        ('power_response_maps.png', 'power and response maps'),
        ('cost_maps.png', 'cost maps'),
        ('target_uncertainty_maps.png', 'target uncertainty maps')]:
        show_saved(SAVED / name / 'figures' / filename, name.capitalize() + ': ' + caption)
"""),
        ("markdown", """## Audit artifacts and provenance

The optional independent audit recomputes saved quantities without retraining
or new simulation. Source hashes below identify the primary report inputs.
"""),
        ("code", """audit_path = DIAGNOSTICS / 'outputs/gp_stencil_run1_audit/summary.json'
if audit_path.is_file():
    display(json.loads(audit_path.read_text()))
else:
    print('Independent audit summary is not present in this saved-data snapshot.')
sources = [RUN / 'final_result.json']
sources += [SAVED / name / filename for name in ('base', 'final')
            for filename in ('summary.json', 'predictions.npz')]
table([{'source': str(path.relative_to(ROOT)),
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest()} for path in sources])
"""),
        ("markdown", """## Interpretation

Retain the initial-training incumbent. The GP finds a nearby-quality online
candidate by round 8 but never beats the initial verified cost. Final validation
response error remains far above the zero-response baseline, while overlap
with the cached low-cost region worsens. The interpolation quality on training
data therefore does not establish useful response generalization.

Inspect the acquisition fallback counts, per-head uncertainty coverage, and
original prospective response errors together before changing the next run.
One adaptive run does not establish repeatability. See the
[full findings and proposed next checks](GP_RUN1_FINDINGS.html).
"""),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python (ligoopt)", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "gp_run1_refresh": {
                "target_variant": "gp_stencil",
                "target_run": 1,
                "reads_saved_artifacts_only": True,
                "command": "/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_gp_run1_notebook.py --execute",
            },
        },
        "cells": [make_cell(kind, text, f"gp-run1-{index}")
                  for index, (kind, text) in enumerate(sections)],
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
