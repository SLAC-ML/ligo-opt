"""Build stencil run2 findings from completed saved-artifact audits."""

import math
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

from MLP.losses import PowerPredictionLoss
from .build_stencil_run1_report import metric, number, read_csv, read_json
from .dataset import write_json
from .render_findings import render


HERE = Path(__file__).resolve().parent
OUTPUTS = HERE / 'outputs'
LABELS = {'stencil1_base': 'Run1 base', 'stencil1_final': 'Run1 final',
          'stencil2_base': 'Run2 base', 'stencil2_final': 'Run2 final'}


def table(headers, rows):
    def cell(value):
        return str(value).replace('|', r'\|').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(map(cell, headers)) + ' |',
                      '| ' + ' | '.join('---' for _ in headers) + ' |',
                      *['| ' + ' | '.join(map(cell, row)) + ' |' for row in rows]])


def build_report():
    trajectory_dir = OUTPUTS / 'stencil_run2_trajectory'
    checkpoint_dir = OUTPUTS / 'stencil_run2_checkpoints'
    grid_dir = OUTPUTS / 'stencil_run2_grid'
    report_dir = OUTPUTS / 'stencil_run2_report'
    report_dir.mkdir(parents=True, exist_ok=True)
    trajectory = read_json(trajectory_dir / 'summary.json')
    checkpoint = read_json(checkpoint_dir / 'summary.json')
    grid = read_json(grid_dir / 'summary.json')
    old_grid = read_json(OUTPUTS / 'stencil_run1_grid/summary.json')
    if old_grid['cached_grid']['sha256'] != grid['cached_grid']['sha256']:
        raise ValueError('Grid comparisons must use the same cached Finesse source.')
    cohorts = read_csv(checkpoint_dir / 'cohort_metrics.csv')
    stages = read_csv(checkpoint_dir / 'checkpoint_audit.csv')
    histories = read_csv(checkpoint_dir / 'training_history.csv')
    updates = read_csv(checkpoint_dir / 'feedback_pre_post.csv')
    online_rows = read_csv(trajectory_dir / 'online_rows.csv')
    new, old = [trajectory['online'][name] for name in ('stencil_run2', 'stencil_run1')]
    best = new['best_round_record']
    best_change = new['best_true_full_cost'] / old['best_true_full_cost'] - 1
    mean_change = new['true_full_cost_mean'] / old['true_full_cost_mean'] - 1
    delta_change = new['delta_mae'] / old['delta_mae'] - 1
    controls = trajectory['controls']['runs']
    scales = {n: controls[f'stencil_run{n}']['delta_scale_w'] for n in (1, 2)}

    online_table = table(['Metric', 'Stencil run1', 'Stencil run2'], [
        [label, number(old[key]), number(new[key])] for label, key in (
            ('Best Finesse-verified full cost', 'best_true_full_cost'),
            ('Round of best verified design', 'best_true_full_cost_round'),
            ('Mean verified full cost', 'true_full_cost_mean'),
            ('Median verified full cost', 'median_true_full_cost'),
            ('Final verified full cost', 'last_true_full_cost'),
            ('Original online nominal-power MAE [W]', 'nominal_power_mae'),
            ('Original online all-row power MAE [W]', 'power_mae'),
            ('Original online signed ΔP MAE [W]', 'delta_mae'),
            ('Zero-response ΔP MAE on own designs [W]', 'zero_response_delta_mae_w'),
            ('ΔP MAE / zero-response MAE', 'delta_mae_divided_by_zero_response_mae'),
            ('Original online full-cost MAE', 'full_cost_mae'),
            ('Optimistic predicted costs / 40', 'optimistic_cost_groups'))])
    sign_table = table(['Metric', 'Run1', 'Run2'], [
        ['Correct response signs at 0.0001 W threshold',
         *[f"{run['sign_thresholds']['0.0001']['correct']}/{run['sign_thresholds']['0.0001']['count']}"
           for run in (old, new)]],
        *[[f'NN predicts both {mirror} perturbations decrease power / 40',
           *[run['shape_metrics'][mirror]['predicted_both_negative_count'] for run in (old, new)]]
          for mirror in ('ITM', 'ETM')],
        *[[f'{mirror} odd-response MAE [mW]',
           *[number(run['shape_metrics'][mirror]['odd_response_mae_w'] * 1000) for run in (old, new)]]
          for mirror in ('ITM', 'ETM')],
        *[[f'{mirror} even-response MAE [mW]',
           *[number(run['shape_metrics'][mirror]['even_response_mae_w'] * 1000) for run in (old, new)]]
          for mirror in ('ITM', 'ETM')]])
    validation_table = table(['Checkpoint', 'Power MAE [W]', 'ΔP MAE [W]', 'Zero ΔP MAE [W]',
                              'ΔP / zero', 'Full-cost MAE'], [
        [label, *[number(row[key]) for key in ('power_mae', 'delta_mae', 'zero_delta_mae',
                                               'delta_to_zero_ratio', 'full_cost_mae')]]
        for model, label in LABELS.items()
        for row in [metric(cohorts, model, 'initial_validation_fixed_q')]])
    full_validation_table = table(['Checkpoint', 'Raw all-20 power MAE [W]',
                                  'Production all-20 power MAE [W]'], [
        [label, number(metric(cohorts, model, 'initial_validation', 'raw')['power_mae']),
         number(metric(cohorts, model, 'initial_validation', 'production')['power_mae'])]
        for model, label in LABELS.items()])
    shared_table = table(['Shared feedback cohort', 'Checkpoint', 'Nominal MAE [W]', 'ΔP MAE [W]',
                         'ΔP / zero', 'Exposure'], [
        [name, label, number(row['nominal_power_mae']), number(row['delta_mae']),
         number(row['delta_to_zero_ratio']),
         'Own feedback replay' if row['exposure'] == 'own_feedback_replay_fit' else 'No fitting of these feedback labels']
        for cohort, name in [('stencil1_feedback', 'Run1: 40 designs'), ('stencil2_feedback', 'Run2: 40 designs')]
        for model, label in LABELS.items() for row in [metric(cohorts, model, cohort)]])

    update_stats = {}
    for variant in ('stencil1', 'stencil2'):
        update_stats[variant] = {}
        grouped = {stage: [row for row in updates if row['variant'] == variant and row['stage'] == stage]
                   for stage in ('pre', 'post', 'final')}
        for stage, rows in grouped.items():
            if len(rows) != 40:
                raise ValueError(f'Expected forty {variant} {stage} evaluations.')
            update_stats[variant][stage] = {key: mean(float(row[key]) for row in rows)
                for key in ('nominal_power_mae', 'delta_mae', 'full_cost_mae', 'delta_sign_accuracy_1e4')}
        pre, post = [{row['round']: row for row in grouped[stage]} for stage in ('pre', 'post')]
        update_stats[variant]['improved_count'] = {key: sum(float(post[n][key]) < float(pre[n][key]) for n in pre)
            for key in ('nominal_power_mae', 'delta_mae', 'full_cost_mae')}
    update_table = table(['Run', 'Evaluation on its own chosen design', 'Nominal MAE [W]',
                          'ΔP MAE [W]', 'Full-cost MAE'], [
        [variant.replace('stencil', 'Run'), label, *[number(update_stats[variant][stage][key])
            for key in ('nominal_power_mae', 'delta_mae', 'full_cost_mae')]]
        for variant in ('stencil1', 'stencil2')
        for stage, label in [('pre', 'Before its own update'), ('post', 'Immediately after its own update'),
                             ('final', 'Final model revisits all forty designs')]])
    selection, selection_rows, online_balance, response_magnitudes = {}, [], {}, {}
    for n in (1, 2):
        variant = f'stencil{n}'
        base = next(row for row in stages if row['variant'] == variant and int(row['round']) == 0)
        selected = next(row for row in histories if row['variant'] == variant and int(row['round']) == 0
                        and int(row['epoch']) == int(base['best_epoch']))
        weight = controls[f'stencil_run{n}']['loss_config']['delta_weight']
        response = weight * float(selected['validation_delta_loss'])
        nominal = float(selected['validation_nominal_loss'])
        selection[variant] = {'epoch': int(base['best_epoch']), 'nominal_loss': nominal,
            'weighted_delta_loss': response, 'joint_score': float(base['best_selection_score']),
            'response_fraction': response / (nominal + response)}
        selection_rows.append([f'Run{n}', base['best_epoch'], base['all_row_power_minimum_epoch'],
            number(nominal), number(response), number(base['best_selection_score']),
            f'{100 * response / (nominal + response):.2f}%'])
        original = [row for row in online_rows if row['run_label'] == f'stencil_run{n}']
        centers = [row for row in original if row['direction'] == 'nominal']
        partners = [row for row in original if row['direction'] != 'nominal']
        nominal = PowerPredictionLoss(controls[f'stencil_run{n}']['loss_config'])(
            torch.tensor([[math.log1p(float(row['predicted_power']))] for row in centers], dtype=torch.float64),
            torch.tensor([[math.log1p(float(row['power']))] for row in centers], dtype=torch.float64)).mean().item()
        errors = torch.tensor([float(row['delta_error']) for row in partners], dtype=torch.float64)
        predicted_delta = torch.tensor([float(row['predicted_delta_power']) for row in partners], dtype=torch.float64)
        true_delta = torch.tensor([float(row['delta_power']) for row in partners], dtype=torch.float64)
        response_magnitudes[variant] = {
            'magnitude_only_mae_w': (predicted_delta.abs() - true_delta.abs()).abs().mean().item(),
            'mean_absolute_predicted_delta_w': predicted_delta.abs().mean().item(),
            'mean_absolute_true_delta_w': true_delta.abs().mean().item(),
        }
        response = weight * F.smooth_l1_loss(errors / scales[n], torch.zeros_like(errors)).item()
        online_balance[variant] = {'nominal_loss': nominal, 'weighted_delta_loss': response,
            'response_fraction': response / (nominal + response),
            'note': 'Criterion applied diagnostically to original online predictions; not a validation score or gradient-balance measurement.'}
    selection_table = table(['Run', 'Selected base epoch', 'All-row power minimum epoch',
        'Nominal loss', 'Weighted Δ loss', 'Joint score', 'Δ fraction'], selection_rows)

    grid_rows, minima_rows = [], []
    for n, current_grid in [(1, old_grid), (2, grid)]:
        for key, label in [('stencil_base', 'base'), ('stencil_final', 'final')]:
            model = current_grid['models'][key]
            metrics = model['metrics']
            grid_rows.append([f'Run{n} {label}', metrics['jointly_finite_count'], metrics['invalid_prediction_count'],
                number(metrics['mean_absolute_cost_error']),
                number(model['core_true_cost_below_0_003']['mean_absolute_cost_error']),
                number(metrics['median_absolute_relative_cost_error'])])
            minimum = model['predicted_minimum']
            minima_rows.append([f'Run{n} {label}', number(minimum['itm_roc']), number(minimum['etm_roc']),
                number(minimum['predicted_cost']), number(minimum['cached_finesse_cost']),
                minimum['cached_true_cost_rank_among_finite']])
    grid_table = table(['Checkpoint', 'Joint finite comparisons', 'Invalid on true-finite points',
        'Cost MAE', 'Core cost MAE (true C < 0.003)', 'Median abs(predicted−true) / true'], grid_rows)
    minima_table = table(['NN grid minimum', 'ITM ROC [m]', 'ETM ROC [m]', 'Predicted cost',
                          'Cached Finesse cost', 'True-cost rank'], minima_rows)
    counts_table = table(['Cohort', 'Designs', 'Rows', 'Valid fixed-q designs', 'Zero-power rows'], [
        [name, counts['groups'], counts['rows'], counts['fixed_q_groups'], counts['zero_power_rows']]
        for name, counts in checkpoint['data_counts'].items()
        if name in ('initial_all', 'initial_train', 'initial_validation', 'stencil1_feedback', 'stencil2_feedback')])
    control_table = table(['Saved control', 'Matches between runs'], [
        [key.replace('_', ' '), value] for key, value in trajectory['controls']['matches'].items()])
    replay = metric(cohorts, 'stencil2_final', 'stencil2_feedback')
    validation_improvements = {
        stage: 1 - float(metric(cohorts, f'stencil2_{stage}', 'initial_validation_fixed_q')['delta_mae'])
                   / float(metric(cohorts, f'stencil1_{stage}', 'initial_validation_fixed_q')['delta_mae'])
        for stage in ('base', 'final')}
    gm = grid['cached_grid']['minimum']
    derived = {'cost_change_fraction_run2_relative_to_run1': {'best': best_change, 'mean': mean_change},
        'online_delta_mae_change_fraction': delta_change, 'base_selection': selection,
        'feedback_updates': update_stats, 'online_loss_balance': online_balance,
        'online_response_magnitude_diagnostics': response_magnitudes,
        'valid_validation_delta_mae_reduction_fraction': validation_improvements,
        'best_design': best, 'effective_scales_w': scales,
        'run2_best_relative_gap_from_cached_best': best['true_total_cost'] / gm['cached_finesse_cost'] - 1}
    write_json(report_dir / 'interpretation_metrics.json', derived)

    text = f"""# Stencil run2: better response signs, no verified cost gain

## Main result

**Reducing the response scale tenfold did not improve Finesse-verified optimization on this saved seed schedule.**
Run2's best verified cost is **{number(new['best_true_full_cost'])}**, **{100 * best_change:.3f}% higher** than run1.
Mean verified cost is **{100 * mean_change:.3f}% higher**. The two searches remain in good, narrow regions.
All forty rounds finished; no additional training, PSO, or optical power simulations were performed for this analysis.

The response change is mixed: **signs improve from 93/160 to 155/160**, but original online signed-response
MAE increases from **{1000 * old['delta_mae']:.3f} to {1000 * new['delta_mae']:.3f} mW**
(**{100 * delta_change:.2f}% higher**). Run2 still exceeds its **{1000 * new['zero_response_delta_mae_w']:.3f} mW**
zero-response baseline. Correct direction alone does not imply accurate response magnitude or cost.

There is nevertheless a substantial **same-design validation improvement**: on fifteen valid fixed-q
selection-holdout designs, base ΔP MAE falls **{100 * validation_improvements['base']:.1f}%** and final
ΔP MAE falls **{100 * validation_improvements['final']:.1f}%**. The cached grid also shows better median
cost calibration. The smaller scale is a useful surrogate improvement in these regions; it has not yet
produced a better verified search result.

Open [the executed overview notebook](results_overview_stencil_run2.ipynb) for editable round inspection and
complete plots. [The run1 report](STENCIL_RUN1_FINDINGS.html) describes the earlier pointwise comparison.

{online_table}

Each online accuracy column uses that run's own adaptively selected designs. Differences in those errors
combine model behavior and location; the same-design comparisons below address that distinction.

![Original online costs and powers](outputs/stencil_run2_trajectory/online_cost_power.png)

## What changed, and what was checked

These are **stencil run1 and stencil run2**, under `MLP/stencil/`, rather than historical pointwise MLP runs.
Both use the geometry-only, float64 `2 → 64 → 64 → 5` SiLU model and the same nominal/odd/even heads.
The intended training change is the top-level **`delta_scale_multiplier = 0.1`**:

`reference_scale = max(1 W, RMS of original training ΔP)`

`effective_scale = multiplier × reference_scale`

The shared reference is **8.92519708813148 W**. Effective scales are **{scales[1]:.12f} W** in run1
and **{scales[2]:.12f} W** in run2. The floor applies before multiplication. Run2 saves reference,
multiplier, and effective scale; fine-tuning restores that effective scale without multiplying it again.
Legacy run1 checkpoints predate the explicit multiplier and correspond to a multiplier of one.

The audits compare actual initial HDF5 and sample-manifest hashes, saved splits, normalization, architecture,
precision, objective, budgets, and recorded settings. λ remains **10**, split seed **9302**,
PSO seed **1729**, and round seeds **1730–1769**. Both use 20 particles × 100 iterations × 40 rounds,
1000 base epochs, 20 fine-tuning epochs, and automatic newest-feedback weight 100.

{control_table}

Scale and multiplier differences are intentional. Exact equality of their raw configuration dictionaries
is not the criterion for control matching. This is one recorded schedule, with no repeated seed pairs.
Saved metadata and hashes cannot independently reconstruct historical initial swarms, per-step random draws,
or a complete source snapshot; those artifacts were not archived. Matching seeds permits different adaptive paths.

{counts_table}

Invalid/zero-label initial groups remain in training. Production inference validity is independently
reconstructed from beam traces; zero Finesse labels are not used as an oracle to force zero predictions.

![Initial and feedback coverage](outputs/stencil_run2_notebook/initial_design_coverage.png)

## Best design and trajectory

Run2 finds its best verified design in **round {best['round']}**, using the model from checkpoint stage
**{best['checkpoint_round']}**. Run1's best remains its round1 design.

| Quantity | Run2 best verified design |
| --- | --- |
| ITM ROC | {best['itm_roc']:.9f} m |
| ETM ROC | {best['etm_roc']:.9f} m |
| Nominal Finesse power | {best['nominal_power']:.12f} W |
| Verified full cost | {best['true_total_cost']:.12f} |
| Original predicted full cost | {best['predicted_total_cost']:.12f} |
| Nominal G | {best['g_nominal']:.9f} |

Run2's selected designs span ITM **{new['itm_range_m'][0]:.3f} to {new['itm_range_m'][1]:.3f} m**,
ETM **{new['etm_range_m'][0]:.3f} to {new['etm_range_m'][1]:.3f} m**,
and nominal **G = {new['g_nominal_range'][0]:.6f}–{new['g_nominal_range'][1]:.6f}**.
The audit counts **{new['all_five_geometrically_stable_groups']}/40** complete geometrically stable neighborhoods.
Geometric stability alone does not prove lockability or a continuous global optimum.

![Selected ROC trajectories](outputs/stencil_run2_trajectory/online_geometry.png)

## Signed responses: direction versus magnitude

The stencil decodes `ΔP+ = b + a` and `ΔP− = b − a`. Here a is the odd response and b is the even response.
Both Finesse perturbations lower power for all forty designs of both mirrors in each run.
Run2 reproduces that qualitative shape much more often:

{sign_table}

Sign accuracy at the older **0.1 W** threshold is unavailable because no online response qualifies.
The 0.0001 W threshold resolves all 160 responses in each run. Even with improved signs, run2's
signed-response MAE remains **{new['delta_mae_divided_by_zero_response_mae']:.3f}×** its zero baseline.
The separate magnitude-only MAE, `mean(abs(abs(predicted ΔP) − abs(true ΔP)))`, is
**{1000 * response_magnitudes['stencil2']['magnitude_only_mae_w']:.3f} mW** in run2 versus
**{1000 * response_magnitudes['stencil1']['magnitude_only_mae_w']:.3f} mW** in run1.
Run2 predicts a mean absolute response of
**{1000 * response_magnitudes['stencil2']['mean_absolute_predicted_delta_w']:.3f} mW**, compared with
the true **{1000 * response_magnitudes['stencil2']['mean_absolute_true_delta_w']:.3f} mW** on its designs.
Its mean absolute odd responses are **{1000 * new['shape_metrics']['ITM']['predicted_mean_abs_odd_w']:.3f} mW**
for ITM and **{1000 * new['shape_metrics']['ETM']['predicted_mean_abs_odd_w']:.3f} mW** for ETM, whereas
the true odd components are only **{1e6 * new['shape_metrics']['ITM']['true_mean_abs_odd_w']:.3f} µW**
and **{1e6 * new['shape_metrics']['ETM']['true_mean_abs_odd_w']:.3f} µW**. Spurious asymmetry remains large.
The objective uses absolute magnitudes, and `abs(b+a) + abs(b−a) = 2 max(abs(a), abs(b))`.
The sign statistic therefore measures a different aspect of fit from the quantity minimized by PSO.

![Original signed responses](outputs/stencil_run2_trajectory/online_responses.png)

## Same-design model comparisons

### Fifteen complete valid fixed-q initial validation designs

All four checkpoints below see the same 75 rows and sixty signed responses. These designs were excluded
from weight updates but repeatedly used for checkpoint selection. They are a selection holdout, not an
untouched final test. The table uses independent production beam-validity checks.

{validation_table}

On this shared cohort, base ΔP MAE improves from **0.445599 to 0.110999 W** and final ΔP MAE
from **0.501447 to 0.105760 W**. Power and cost accuracy improve as well. The final response MAE
still exceeds the zero-response baseline by **2.664×**, so the improvement does not establish accurate
response fitting on the broader valid domain.

### Raw scores versus guarded production behavior on all twenty validation designs

{full_validation_table}

Five validation designs have invalid nominal geometries and zero labels. Run2's unguarded network
predicts large positive powers there, so **raw all-design power accuracy is worse**, even though valid-region
accuracy improves. Production beam-validity checks return zero on those designs, producing the much
smaller guarded errors. Raw checkpoint scores still include their labels. This dependence on the validity
guard is a real limitation, and valid-only or production scores should not be substituted for raw scores.

### Both adaptive feedback cohorts

{shared_table}

The base checkpoints have not fitted feedback labels. A final checkpoint has seen its own feedback cohort
through replay; this exposure is marked explicitly. Cross-run feedback is label-unseen but remains adaptive
and spatially correlated. Compare models within each cohort rather than treating different trajectories as
an independent, identically distributed test set.

The regional tradeoff is visible even between these two stencil runs: run2 final achieves ΔP MAE
**{1000 * float(replay['delta_mae']):.3f} mW** on its own forty designs, versus run1 final's
**{1000 * float(metric(cohorts, 'stencil1_final', 'stencil2_feedback')['delta_mae']):.3f} mW** on exactly those designs.
On run1's forty designs, run2 final instead has **{1000 * float(metric(cohorts, 'stencil2_final', 'stencil1_feedback')['delta_mae']):.3f} mW**
error versus run1 final's **{1000 * float(metric(cohorts, 'stencil1_final', 'stencil1_feedback')['delta_mae']):.3f} mW**.
Each own-final result includes fitting exposure.

![Common-cohort comparisons](outputs/stencil_run2_notebook/shared_cohort_metrics.png)

## Fine-tuning: before, immediately after, and final replay

Each pre/post comparison uses the same newly selected design and its matching update. The averages below
give each of the forty designs equal weight. Final replay revisits those designs with round40 and includes exposure.

{update_table}

For run2, immediate updates improve nominal error on
**{update_stats['stencil2']['improved_count']['nominal_power_mae']}/40** designs, ΔP error on
**{update_stats['stencil2']['improved_count']['delta_mae']}/40**, and full-cost error on
**{update_stats['stencil2']['improved_count']['full_cost_mae']}/40**.
The final model's own-feedback ΔP MAE is **{1000 * float(replay['delta_mae']):.3f} mW**,
or **{float(replay['delta_to_zero_ratio']):.3f}×** the zero baseline.
Run2's average immediate ΔP error rises from **{1000 * update_stats['stencil2']['pre']['delta_mae']:.3f}**
to **{1000 * update_stats['stencil2']['post']['delta_mae']:.3f} mW**. Later replay improves that aggregate,
but an individual fine-tuning step does not reliably improve the newest response.
Run2's sign accuracy likewise changes from
**{100 * update_stats['stencil2']['pre']['delta_sign_accuracy_1e4']:.3f}%** before updates to
**{100 * update_stats['stencil2']['post']['delta_sign_accuracy_1e4']:.3f}%** immediately after them and
**{100 * update_stats['stencil2']['final']['delta_sign_accuracy_1e4']:.3f}%** in final exposed replay.

At run2's best verified geometry, the final model predicts cost
**{number(grid['models']['stencil_final']['at_online_best']['predicted_cost'])}** versus the true
**{number(best['true_total_cost'])}**. Retention is better calibrated than run1's final-model replay of
its own best, but predicted costs still should not replace the verified ranking.

![Selected-round original response](outputs/stencil_run2_notebook/selected_round_{best['round']}_online_response.png)

![Selected-round final-model replay](outputs/stencil_run2_notebook/selected_round_{best['round']}_final_response_replay.png)

Per-round evidence is in [the pre/post table](outputs/stencil_run2_checkpoints/feedback_pre_post.csv).
[Later-feedback transfer](outputs/stencil_run2_checkpoints/feedback_transfer.csv) evaluates checkpoint stages
on later adaptive labels they had not yet fitted, without claiming independent spatial generalization.

## Checkpoint selection and loss balance

The checkpoint audit checks all **82 checkpoints**, including the saved scale, reference/multiplier contract,
normalization, split, replay chronology, source hashes, update counts, selected epochs, and reconstructed
selection scores. Raw training scores retain all original initial labels; production inference uses feasibility guards.

{selection_table}

The base selected epoch changes from **{selection['stencil1']['epoch']} to {selection['stencil2']['epoch']}**.
The weighted Δ contribution changes from **{100 * selection['stencil1']['response_fraction']:.2f}%**
to **{100 * selection['stencil2']['response_fraction']:.2f}%** of each run's selected base score.
These joint scores use different scales and should not be ranked against each other as a shared accuracy metric.

For the same error below 0.89252 W, reducing the denominator tenfold increases Smooth-L1's quadratic loss
and response gradient by 100×. Larger errors can enter its linear branch, so this is not a uniform 100×
reweighting of every training example. It changes which errors dominate optimization and selection together.

Applying each run's criterion diagnostically to its original online predictions gives weighted-response
fractions of **{100 * online_balance['stencil1']['response_fraction']:.4f}%** for run1 and
**{100 * online_balance['stencil2']['response_fraction']:.4f}%** for run2. These are loss-value fractions,
not measured gradient fractions or additional validation scores.

![Base training and selected epochs](outputs/stencil_run2_notebook/base_training_histories.png)

Only selected checkpoint weights and recorded history/rule minima are available. Comparing recorded
winning epochs does not replay alternative-epoch weights or a counterfactual full PSO run.

## Existing 50×50 Finesse grid

Both run summaries use the exact same cached grid bytes: **1997 finite costs**, **503 infinite costs**,
and **697 points with true cost below 0.003**. Detector, full-cost weights, and perturbation fraction match.
The best sampled cached cost is **{gm['cached_finesse_cost']:.12f}**, at ITM **{gm['itm_roc']:.6f} m**,
ETM **{gm['etm_roc']:.6f} m**. Run2's best online verified cost is
**{100 * derived['run2_best_relative_gap_from_cached_best']:.3f}% above** this discrete cached minimum.

{grid_table}

Median relative error means `abs(predicted−true) / true`, not `predicted / true`.
Cost-error averages include only jointly finite comparisons; invalid predictions are counted separately.
Core-region mean errors and full-grid median relative errors improve substantially. Overall mean cost
errors remain strongly affected by large-error edge points, and even run2's final median relative error
of **{grid['models']['stencil_final']['metrics']['median_absolute_relative_cost_error']:.3f}** is substantial.

{minima_table}

The full grid uses analytic G guards for all five geometries. Run2's
**{grid['native_spotcheck_count']} native beam-trace/cost-adapter spot checks** are reported separately;
all agree with the analytic costs. They do not amount to native beam tracing of every grid point.
No power solves are performed.
The cache lacks a complete optical-model/source hash and has no asserted spatial independence from
training locations. It is a retrospective calibration diagnostic, not proof of a continuous global optimum.

![Cached true costs and run2 predictions](outputs/stencil_run2_grid/overview.png)

## Recommendation

1. **Retain run1's best Finesse-verified design as the current incumbent.** The smaller scale has not
   established a search improvement on this schedule, despite much better response signs.
2. **Assess magnitude and nominal-power tradeoffs before reducing the global scale again.** Use the shared
   cohorts, zero-response baseline, odd/even errors, and actual verified costs. Smaller global scale alone
   does not ensure accurate milliwatt responses across a dataset that also contains large responses.
3. **Use prespecified additional shared PSO seeds for a stronger full-run comparison.** A result from one
   paired schedule cannot establish that sub-percent cost differences are systematic. If testing a new loss,
   change one component at a time and retain a genuinely unused evaluation cohort for the final claim.

Relative-response or signed-asinh supervision with a training-derived floor remains a candidate if the aim
is to balance small and large responses. It is a different loss intervention, not the same as this global
multiplier. Changes to G filtering or invalid-group training should be tested separately.

## Reproduce and inspect

All analysis reads use restricted numeric/graph artifact loading and safe torch checkpoint loading.
No production training, optimizer search, power solves, or shared production cost-log writes are performed.
The audits record source hashes and check that their inputs remain unchanged.

- [Controls](outputs/stencil_run2_trajectory/controls.json)
- [Trajectory summary](outputs/stencil_run2_trajectory/summary.json)
- [Original online rounds](outputs/stencil_run2_trajectory/online_rounds.csv)
- [Checkpoint summary](outputs/stencil_run2_checkpoints/summary.json)
- [Checkpoint checks](outputs/stencil_run2_checkpoints/checkpoint_audit.csv)
- [Common-cohort metrics](outputs/stencil_run2_checkpoints/cohort_metrics.csv)
- [Per-update metrics](outputs/stencil_run2_checkpoints/feedback_pre_post.csv)
- [Later-feedback metrics](outputs/stencil_run2_checkpoints/feedback_transfer.csv)
- [Support](outputs/stencil_run2_checkpoints/support.csv)
- [Run2 grid summary](outputs/stencil_run2_grid/summary.json)
- [Run1 grid summary](outputs/stencil_run1_grid/summary.json)
- [Run2 native spot checks](outputs/stencil_run2_grid/native_guard_spotchecks.csv)
- [Derived interpretation metrics](outputs/stencil_run2_report/interpretation_metrics.json)

Choose new output directories when repeating audits; original completed outputs remain separate.

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_run_audit --stencil-data MLP/stencil/data/run2 --reference-data MLP/stencil/data/run1 --output analysis/surrogate_diagnostics/outputs/stencil_run2_trajectory_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_scaling_checkpoint_audit --output analysis/surrogate_diagnostics/outputs/stencil_run2_checkpoints_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_grid_audit --stencil-data MLP/stencil/data/run2 --trajectory-summary analysis/surrogate_diagnostics/outputs/stencil_run2_trajectory/summary.json --output analysis/surrogate_diagnostics/outputs/stencil_run2_grid_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_stencil_run2_notebook.py --execute
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_stencil_run2_report
```

The builders read the canonical completed audit folders. A repeated audit in a new folder does not silently
replace the evidence used here. The HTML embeds its figures and linked CSV/JSON evidence for sharing.
"""
    source = HERE / 'STENCIL_RUN2_FINDINGS.md'
    source.write_text(text)
    render(source, source.with_suffix('.html'))
    return source


if __name__ == '__main__':
    print(build_report())
