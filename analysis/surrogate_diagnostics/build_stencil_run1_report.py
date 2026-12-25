"""Build stencil run1 findings from saved audits, without fitting or power solves."""

import csv
import json
import math
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

from MLP.losses import PowerPredictionLoss
from .render_findings import render


HERE = Path(__file__).resolve().parent
OUTPUTS = HERE / 'outputs'


def read_json(path):
    return json.loads(Path(path).read_text())


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def number(value, digits=7):
    return 'Unavailable' if value is None or value == '' else f'{float(value):.{digits}g}'


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join('---' for _ in headers) + ' |',
                      *['| ' + ' | '.join(str(value) for value in row) + ' |' for row in rows]])


def metric(metrics, model, cohort, policy='production'):
    return next(row for row in metrics if row['model_label'] == model
                and row['cohort'] == cohort and row['policy'] == policy)


def build_report():
    trajectory_dir = OUTPUTS / 'stencil_run1_trajectory'
    checkpoint_dir = OUTPUTS / 'stencil_run1_checkpoints'
    grid_dir = OUTPUTS / 'stencil_run1_grid'
    report_dir = OUTPUTS / 'stencil_run1_report'
    report_dir.mkdir(parents=True, exist_ok=True)
    trajectory = read_json(trajectory_dir / 'summary.json')
    checkpoint = read_json(checkpoint_dir / 'summary.json')
    grid = read_json(grid_dir / 'summary.json')
    cohorts = read_csv(checkpoint_dir / 'cohort_metrics.csv')
    stages = read_csv(checkpoint_dir / 'checkpoint_audit.csv')
    history = read_csv(checkpoint_dir / 'training_history.csv')
    updates = read_csv(checkpoint_dir / 'feedback_pre_post.csv')
    online_rows = read_csv(trajectory_dir / 'online_rows.csv')
    rounds = read_csv(trajectory_dir / 'online_rounds.csv')
    online = trajectory['online']
    new, old = online['stencil_run1'], online['pointwise_run8']
    best = new['best_round_record']
    labels = {'stencil1_base': 'Stencil base', 'stencil1_final': 'Stencil final',
              'pointwise8_base': 'Pointwise run8 base', 'pointwise8_final': 'Pointwise run8 final'}

    online_table = table(
        ['Metric', 'Pointwise run8', 'Stencil run1'], [
            ['Best verified full cost', number(old['best_true_full_cost']), number(new['best_true_full_cost'])],
            ['Round of best verified design', old['best_true_full_cost_round'], new['best_true_full_cost_round']],
            ['Mean verified full cost', number(old['true_full_cost_mean']), number(new['true_full_cost_mean'])],
            ['Median verified full cost', number(old['median_true_full_cost']), number(new['median_true_full_cost'])],
            ['Final verified full cost', number(old['last_true_full_cost']), number(new['last_true_full_cost'])],
            ['Original online power MAE [W]', number(old['power_mae']), number(new['power_mae'])],
            ['Original online nominal-power MAE [W]', number(old['nominal_power_mae']), number(new['nominal_power_mae'])],
            ['Original online ΔP MAE [W]', number(old['delta_mae']), number(new['delta_mae'])],
            ['Zero-response ΔP MAE on own designs [W]', number(old['zero_response_delta_mae_w']), number(new['zero_response_delta_mae_w'])],
            ['ΔP MAE / zero-response baseline', number(old['delta_mae_divided_by_zero_response_mae']), number(new['delta_mae_divided_by_zero_response_mae'])],
            ['Original online full-cost MAE', number(old['full_cost_mae']), number(new['full_cost_mae'])],
            ['Optimistic predicted costs / 40', old['optimistic_cost_groups'], new['optimistic_cost_groups']],
        ])
    validation = table(
        ['Checkpoint', 'Power MAE [W]', 'ΔP MAE [W]', 'Zero ΔP MAE [W]', 'ΔP / zero', 'Full-cost MAE'], [
            [labels[model], *[number(row[key]) for key in
                ('power_mae', 'delta_mae', 'zero_delta_mae', 'delta_to_zero_ratio', 'full_cost_mae')]]
            for model in labels for row in [metric(cohorts, model, 'initial_validation_fixed_q')]])
    shared = table(
        ['Shared feedback cohort', 'Checkpoint', 'Power MAE [W]', 'ΔP MAE [W]', 'ΔP / zero', 'Seen by this checkpoint?'], [
            [name, labels[model], number(row['power_mae']), number(row['delta_mae']),
             number(row['delta_to_zero_ratio']), 'Yes, own feedback replay' if row['exposure'] == 'own_feedback_replay_fit' else 'No feedback-label fitting']
            for cohort, name in [('stencil1_feedback', 'Stencil run1: 40 designs'), ('pointwise8_feedback', 'Pointwise run8: 40 designs')]
            for model in labels for row in [metric(cohorts, model, cohort)]])
    shape = table(
        ['Mirror', 'True both-sided decreases', 'Online NN both-sided decreases', 'True mean abs(odd) [µW]', 'NN mean abs(odd) [µW]'], [
            [mirror, f"{row['true_both_negative_count']}/40", f"{row['predicted_both_negative_count']}/40",
             number(row['true_mean_abs_odd_w'] * 1e6), number(row['predicted_mean_abs_odd_w'] * 1e6)]
            for mirror, row in new['shape_metrics'].items()])

    update_stats = {}
    for variant in ('stencil1', 'pointwise8'):
        update_stats[variant] = {}
        for stage in ('pre', 'post', 'final'):
            rows = [row for row in updates if row['variant'] == variant and row['stage'] == stage]
            update_stats[variant][stage] = {
                key: mean(float(row[key]) for row in rows)
                for key in ('nominal_power_mae', 'delta_mae', 'full_cost_mae')}
        pre = {row['round']: row for row in updates if row['variant'] == variant and row['stage'] == 'pre'}
        post = {row['round']: row for row in updates if row['variant'] == variant and row['stage'] == 'post'}
        update_stats[variant]['improved_count'] = {
            key: sum(float(post[n][key]) < float(pre[n][key]) for n in pre)
            for key in ('nominal_power_mae', 'delta_mae', 'full_cost_mae')}
    update_table = table(
        ['Stencil evaluation on each chosen feedback design', 'Nominal MAE [W]', 'ΔP MAE [W]', 'Full-cost MAE'], [
            [label, *[number(update_stats['stencil1'][stage][key]) for key in ('nominal_power_mae', 'delta_mae', 'full_cost_mae')]]
            for stage, label in [('pre', 'Before its own update'), ('post', 'Immediately after its own update'),
                                 ('final', 'Final model revisits all 40 designs (exposed replay)')]])

    base_rows = {}
    selection_rows = []
    for variant, label in [('stencil1', 'Stencil run1'), ('pointwise8', 'Pointwise run8')]:
        base = next(row for row in stages if row['variant'] == variant and int(row['round']) == 0)
        epoch = int(base['best_epoch'])
        selected = next(row for row in history if row['variant'] == variant and int(row['round']) == 0
                        and int(row['epoch']) == epoch)
        weighted = 10 * float(selected['validation_delta_loss'])
        base_rows[variant] = {'best_epoch': epoch, 'selection_score': float(base['best_selection_score']),
                              'nominal_loss': float(selected['validation_nominal_loss']),
                              'delta_loss': float(selected['validation_delta_loss']),
                              'weighted_delta_loss': weighted,
                              'weighted_delta_fraction': weighted / float(base['best_selection_score'])}
        selection_rows.append([label, epoch, base['all_row_power_minimum_epoch'],
            number(selected['validation_nominal_loss']), number(weighted),
            number(base['best_selection_score']), f"{100 * base_rows[variant]['weighted_delta_fraction']:.2f}%"])
    selection_table = table(['Run', 'Selected base epoch', 'All-row power minimum epoch',
        'Nominal validation loss', '10 × Δ validation loss', 'Joint selection score', 'Δ fraction'], selection_rows)

    config = trajectory['controls']['runs']['stencil_run1']['loss_config']
    scale = trajectory['controls']['runs']['stencil_run1']['delta_scale_w']
    original = [row for row in online_rows if row['run_label'] == 'stencil_run1']
    centers = [row for row in original if row['direction'] == 'nominal']
    partners = [row for row in original if row['direction'] != 'nominal']
    nominal_loss = PowerPredictionLoss(config)(
        torch.tensor([[math.log1p(float(row['predicted_power']))] for row in centers], dtype=torch.float64),
        torch.tensor([[math.log1p(float(row['power']))] for row in centers], dtype=torch.float64)).mean().item()
    errors = torch.tensor([float(row['delta_error']) for row in partners], dtype=torch.float64) / scale
    weighted_response_loss = 10 * F.smooth_l1_loss(errors, torch.zeros_like(errors)).item()
    objective_balance = {'nominal_loss_mean': nominal_loss, 'weighted_response_loss_mean': weighted_response_loss,
        'response_fraction_of_joint_mean': weighted_response_loss / (nominal_loss + weighted_response_loss),
        'note': 'Diagnostic application to original online predictions; not a new checkpoint-selection score.'}

    replay = metric(cohorts, 'stencil1_final', 'stencil1_feedback')
    raw_val = metric(cohorts, 'stencil1_base', 'initial_validation', 'raw')
    production_val = metric(cohorts, 'stencil1_base', 'initial_validation')
    changed = [int(row['round']) for row in stages if row['variant'] == 'stencil1'
               and row['selection_changes_epoch_vs_power'] == 'True']
    checks = table(['Control compared with pointwise run8', 'Matches'],
                   [[key.replace('_', ' '), value] for key, value in trajectory['controls']['matches'].items()])
    counts = table(['Cohort', 'Designs', 'Rows', 'Complete valid fixed-q designs', 'Zero-power rows'], [
        [label, row['groups'], row['rows'], row['fixed_q_groups'], row['zero_power_rows']]
        for key, label in [('initial_all', 'All initial data'), ('initial_train', 'Initial training'),
                           ('initial_validation', 'Initial selection holdout'), ('stencil1_feedback', 'Stencil feedback')]
        for row in [checkpoint['data_counts'][key]]])
    gm = grid['cached_grid']['minimum']
    grid_table = table(['Stencil checkpoint', 'Finite-cost comparisons', 'Invalid predictions on 1997 true-finite points',
                         'Full-grid cost MAE', 'Core cost MAE (true C < 0.003)', 'Median abs(predicted−true) / true'], [
        [label, record['metrics']['jointly_finite_count'], record['metrics']['invalid_prediction_count'],
         number(record['metrics']['mean_absolute_cost_error']),
         number(record['core_true_cost_below_0_003']['mean_absolute_cost_error']),
         number(record['metrics']['median_absolute_relative_cost_error'])]
        for key, label in [('stencil_base', 'Base'), ('stencil_final', 'Final')]
        for record in [grid['models'][key]]])
    grid_minima = table(['Selection', 'ITM ROC [m]', 'ETM ROC [m]', 'NN full cost', 'Cached Finesse full cost'], [
        ['Cached grid minimum', number(gm['itm_roc']), number(gm['etm_roc']), '—', number(gm['cached_finesse_cost'])],
        *[[label, number(record['predicted_minimum']['itm_roc']), number(record['predicted_minimum']['etm_roc']),
           number(record['predicted_minimum']['predicted_cost']), number(record['predicted_minimum']['cached_finesse_cost'])]
          for key, label in [('stencil_base', 'Base NN grid minimum'), ('stencil_final', 'Final NN grid minimum')]
          for record in [grid['models'][key]]]])
    summary = {'online': {key: {k: v for k, v in value.items() if k in
        ('best_true_full_cost', 'best_true_full_cost_round', 'true_full_cost_mean', 'power_mae', 'delta_mae',
         'zero_response_delta_mae_w', 'delta_mae_divided_by_zero_response_mae')} for key, value in online.items()},
        'base_selection': base_rows, 'feedback_updates': update_stats, 'online_loss_balance': objective_balance,
        'best_design': best, 'stencil_joint_vs_power_different_stages': changed,
        'cache_best_relative_gap_from_online': best['true_total_cost'] / gm['cached_finesse_cost'] - 1}
    (report_dir / 'interpretation_metrics.json').write_text(json.dumps(summary, indent=2) + '\n')

    text = f"""# Stencil run1: better verified search, unresolved response accuracy

## Main result

**Stencil run1 finds better Finesse-verified designs than pointwise run8 for this recorded PSO seed schedule.**
Best verified cost improves **{100 * trajectory['comparison']['best_verified_cost_reduction_fraction']:.2f}%**,
and mean verified cost improves **{100 * trajectory['comparison']['mean_verified_cost_reduction_fraction']:.2f}%**.
All 40 rounds finished and every stencil feedback group is a valid five-point fixed-q neighborhood.

The strongest qualification is that **better optimization does not mean accurate signed responses**.
The original online response MAE is **{number(new['delta_mae'])} W**, exceeding the **{number(new['zero_response_delta_mae_w'])} W**
zero-change baseline. The final checkpoint remains worse than that baseline even on its own replayed feedback,
and shared-cohort/grid checks show substantial regional errors. No new training, PSO search, or optical power
simulations were performed for this analysis; beam traces were used to reconstruct production validity.

Open [the executed overview notebook](results_overview_stencil_run1.ipynb) for plots, editable round selection,
and complete metric tables. Original trajectory evidence is in [the trajectory summary](outputs/stencil_run1_trajectory/summary.json)
and [the round table](outputs/stencil_run1_trajectory/online_rounds.csv).

{online_table}

These online accuracy columns use each run's own adaptive designs. They do not isolate architecture accuracy;
the same-cohort comparisons below address that distinction. Zero-response baselines predict ΔP = 0 only,
and do not supply nominal power or a useful optimization policy by themselves.

![Original online costs and powers](outputs/stencil_run1_trajectory/online_cost_power.png)

## What was held fixed, and what changed

This is **stencil run1 under `MLP/stencil/`**, independent of the historical pointwise MLP run1.
Pointwise run8 is the λ = 10 reference. Both use the same actual initial HDF5 and manifest hashes,
split seed 9302, 80/20 whole-design split, difference scale **{scale:.12f} W**, nominal criterion,
λ = 10, joint checkpoint selection, replay weights, and objective. Both record PSO seed **1729** and
round seeds **1730–1769**, with 20 particles, 100 iterations, and 40 feedback rounds.

{checks}

The stencil changes several things together: **two nominal ROC inputs**, **five nominal/odd/even outputs**,
**float64 arithmetic**, input normalization fitted to nominal designs, and whole-group minibatches.
Pointwise run8 has four ROC/q inputs and a float32 scalar network evaluated on each geometry.
Both use a 64×64 SiLU backbone. Row-equivalent grouping preserves 13 base updates per epoch;
each variant executes 13,000 base updates and 25,940 updates across the complete run, including fine-tuning.
Grouping changes minibatch composition and therefore gradients even when the update count matches.

There is no saved float64 pointwise control, and no repeated seed pair here. Attribute the observed difference
to the complete stencil variant for this seed schedule, rather than to output count alone.

{counts}

The initial data include 78 complete valid fixed-q designs and 22 other design groups, including invalid
nominal or partner cases. Complete groups retain their original labels during training. Production validity
is traced independently; saved zero labels are not used as an oracle for inference feasibility.

![Initial design and feedback coverage](outputs/stencil_run1_notebook/initial_design_coverage.png)

## Best design and the search trajectory

The best verified design was found in **round 1 using the base model**, before any feedback fine-tuning:

| Quantity | Value |
| --- | --- |
| ITM ROC | {best['itm_roc']:.9f} m |
| ETM ROC | {best['etm_roc']:.9f} m |
| Finesse nominal power | {best['nominal_power']:.12f} W |
| Finesse full cost | {best['true_total_cost']:.12f} |
| Original NN full cost | {best['predicted_total_cost']:.12f} |
| Nominal G | {best['g_nominal']:.9f} |

No later round improves the best verified cost. All 40 designs stay within ITM
**{new['itm_range_m'][0]:.3f} to {new['itm_range_m'][1]:.3f} m**, ETM
**{new['etm_range_m'][0]:.3f} to {new['etm_range_m'][1]:.3f} m**, and nominal
**G = {new['g_nominal_range'][0]:.6f}–{new['g_nominal_range'][1]:.6f}**.
All five geometries are stable in every feedback group. This is a consistently good, narrow search basin;
the saved rounds do not demonstrate exploration or a continuous global optimum.

![Selected ROC trajectories](outputs/stencil_run1_trajectory/online_geometry.png)

## Signed response accuracy and the odd/even heads

For each mirror, the stencil decodes **ΔP+ = b + a** and **ΔP− = b − a**, where a is odd and b is even.
The true responses in this visited region are almost symmetric: odd components are only a few µW,
whereas each power drop is about 3 mW. The NN adds much larger spurious odd responses.

{shape}

All 160 true online differences are negative and exceed 0.001 W in magnitude. NN signs are correct for
**93/160 = 58.125%**. The older 0.1 W significance threshold has **zero qualifying responses** here,
so its sign accuracy is unavailable, not evidence of success. The report also records the 0.0001 W threshold.

The cost uses absolute response magnitudes. For a mirror,
`|b+a| + |b−a| = 2 max(|a|, |b|)`. A model can find a low-cost basin while predicting the wrong signs
or asymmetry. Explicit response outputs remove the need to subtract separately learned absolute powers,
but do not guarantee that the small response function is fitted accurately.

![Original online signed responses](outputs/stencil_run1_trajectory/online_responses.png)

## Same-design comparisons

### The same 15 valid fixed-q initial validation designs

These 75 rows and 60 responses are identical for every checkpoint below. They were excluded from
weight updates but repeatedly used for checkpoint selection, so they are a selection holdout rather than
an untouched final test set. All rows have independent successful production beam traces.

{validation}

The stencil has better power calibration on these designs than pointwise run8, but response errors remain
about 11–13 times the zero-response baseline. Stencil response MAE worsens from base to final while power MAE improves.
This separates nominal-power fitting from the response accuracy that the sensitivity objective requires.

### Both saved feedback cohorts, evaluated separately

{shared}

On stencil run1's neighborhood, the stencil is much more accurate than the pointwise model in ΔP, even
before its own feedback updates. On run8's neighborhood, the pointwise model has much smaller ΔP errors.
This is a **regional advantage**, not a uniform improvement. Adaptive cohorts are correlated and occupy
different parts of the ROC space. Own final-feedback results include all those labels in replay.

![Shared-cohort model comparisons](outputs/stencil_run1_notebook/shared_cohort_metrics.png)

## What fine-tuning actually accomplished

Each row below evaluates the same newly chosen design before its update, after that update, and finally
with round40. The pre/post aggregate averages one design per round. Stencil float64 inference reproduces
the original online response errors; pointwise replay has small CPU/batch numerical differences.

{update_table}

Immediate fine-tuning improves nominal error on **{update_stats['stencil1']['improved_count']['nominal_power_mae']}/40**
designs, response error on **{update_stats['stencil1']['improved_count']['delta_mae']}/40**, and full-cost error on
**{update_stats['stencil1']['improved_count']['full_cost_mae']}/40**. The average response and cost errors get worse
after the corresponding update. The final model's own-feedback ΔP MAE is
**{number(float(replay['delta_mae']))} W**, or **{number(float(replay['delta_to_zero_ratio']))}×** the zero baseline.
It predicts both-sided ETM decreases for **{replay['predicted_both_negative_ETM_count']}/40** designs, compared
with **{replay['true_both_negative_ETM_count']}/40** in Finesse. These are final-checkpoint replay counts;
the original online ETM count is 13/40 and should not be confused with them.

At the original best design, the final model predicts cost
**{number(grid['models']['stencil_final']['at_online_best']['predicted_cost'])}**, while its verified cost remains
**{number(best['true_total_cost'])}**. Final-checkpoint re-ranking therefore does not replace the archived
Finesse ranking or prove that training retained the best design's correct response.

![Round1 original predictions](outputs/stencil_run1_notebook/selected_round_1_online_response.png)

![Final model revisits round1](outputs/stencil_run1_notebook/selected_round_1_final_response_replay.png)

Full per-update evidence is in [the pre/post table](outputs/stencil_run1_checkpoints/feedback_pre_post.csv).
[Later-feedback transfer](outputs/stencil_run1_checkpoints/feedback_transfer.csv) evaluates each stage on
later adaptive designs whose labels it had not yet seen; these remain spatially correlated adaptive data,
not independent random test designs.

## Training, checkpoint selection, and scale

All 41 stencil checkpoints preserve the original split, training-only normalization, λ, scale,
replay chronology, row-equivalent update budget, and newest-group weight 100. Their selected epochs
match the saved joint-score minima. Selection differs from the all-row power-loss minimum at stages
**{changed}**, where 0 denotes base training. This compares recorded selection-rule minima;
alternative-epoch weights and a counterfactual full run are not available.

{selection_table}

The base stencil selects epoch 260. Its full 20-design raw validation power MAE is
**{number(raw_val['power_mae'])} W**; applying production feasibility reduces this to
**{number(production_val['power_mae'])} W**. Raw training/checkpoint scores include invalid-design labels,
whereas production rejects invalid geometries. Neither figure should be silently substituted for the other.

The selected stencil base score is dominated by nominal loss: the weighted response term supplies only
**{100 * base_rows['stencil1']['weighted_delta_fraction']:.2f}%** of the joint score. Applying the same criterion
to its original online predictions gives mean nominal loss **{number(nominal_loss)}** versus weighted response
loss **{number(weighted_response_loss)}**, or **{100 * objective_balance['response_fraction_of_joint_mean']:.4f}%**
of their mean joint loss. This is a diagnostic on the online predictions, not a new selection rule.
A 3.12 mW response divided by 8.925 W is about 0.00035, and Smooth-L1 is quadratic at that scale.
This provides a concrete reason to test response scaling rather than assuming λ = 10 makes plateau
responses sufficiently important.

The reference model uses float32. Its original CUDA device and 32-row validation batches reproduce
all 41 saved selection scores exactly. Matching those batches on CPU gives absolute score drift up to
6.25e-6. The smallest recorded runner-up score gap is 9.32e-5; unsaved epoch weights are unavailable
for additional comparisons.
See [the checkpoint audit](outputs/stencil_run1_checkpoints/checkpoint_audit.csv) and
[its summary](outputs/stencil_run1_checkpoints/summary.json) for exact residuals and device/batching policy.

![Base training histories and chosen epochs](outputs/stencil_run1_notebook/base_training_histories.png)

## Cached 50×50 grid: good basin, poor broad cost calibration

The existing complete Finesse grid has **1997 finite costs** and **503 infinite costs**, with the same
detector, full-cost weights, and 0.0033 perturbation fraction. Its best sampled cost is
**{gm['cached_finesse_cost']:.12f}**, at ITM **{gm['itm_roc']:.6f} m**, ETM **{gm['etm_roc']:.6f} m**.
Stencil run1's best verified cost is **{100 * summary['cache_best_relative_gap_from_online']:.3f}% higher**.
The discrete grid minimum is not a continuous global optimum.

{grid_minima}

Both stencil models place their coarse-grid predicted minimum in a genuinely good region. That does
not imply that their cost surfaces are calibrated away from that small basin:

{grid_table}

The last column is **absolute cost error divided by true cost**, not a predicted/true cost ratio.
There are 697 sampled points with true cost below 0.003; broad response errors remain large even there.
At the cached grid optimum, the base predicts **{number(grid['models']['stencil_base']['at_cached_grid_best']['predicted_cost'])}**
and the final model **{number(grid['models']['stencil_final']['at_cached_grid_best']['predicted_cost'])}**,
both substantially above the cached **{number(gm['cached_finesse_cost'])}**.

The 2500-point inference uses an **analytic G validity guard** for the nominal and four partner geometries.
All **{grid['native_spotcheck_count']} selected native beam-trace/cost-adapter spot checks agree**, but those
spot checks are not a full native trace audit of all grid points. The cache lacks a complete optical-model/source
hash, so this comparison has less complete provenance than the saved run artifacts. It is a retrospective
calibration diagnostic, with no asserted spatial independence from training locations.

![Cached true cost versus stencil predictions](outputs/stencil_run1_grid/overview.png)

## Suggested next experiment

1. **Keep the round1 Finesse-verified design as the incumbent.** The stencil is a promising search
   representation for this schedule, but final NN predictions should not replace verified costs.
2. **Test one response-scaling change on this stencil baseline.** Keep the architecture, λ = 10,
   nominal criterion, initial labels/split, replay, and budgets fixed. Compare relative-response or signed-asinh
   scaling with a floor derived from training data, using ΔP error against zero, odd/even shape, nominal error,
   and cost accuracy on the same cohorts. Treat these as candidate experiments, not established improvements.
3. **Use another prespecified shared PSO seed schedule for the next full comparison.** The current result
   is one complete-variant comparison, not repeated evidence. A float64 pointwise control would separately
   test how much of the change comes from numerical precision.

Keep removal of invalid training groups or a tighter G margin as a separate intervention. G already rejects
geometrically invalid predictions; tightening it would not directly repair milliwatt response fitting in the
visited stable region. A valid nominal design with an invalid partner still carries a meaningful large
perturbation penalty and should not have that label silently discarded.

## Reproduce and inspect the evidence

The diagnostic scripts read saved artifacts through restricted numeric/graph loading and safe torch checkpoint
loading. They write only new analysis outputs. Source hashes are recorded; the trajectory and grid audits
verify that their input hashes do not change. No production training, PSO, optical power solves, or shared
production cost-log writes are performed. Recorded seeds verify controls; historical initial swarms and
per-step random draws were not archived for an independent PSO replay.

- [Experiment controls](outputs/stencil_run1_trajectory/controls.json)
- [Trajectory summary](outputs/stencil_run1_trajectory/summary.json)
- [Compact run comparison](outputs/stencil_run1_trajectory/comparison_metrics.csv)
- [Original online rounds](outputs/stencil_run1_trajectory/online_rounds.csv)
- [Checkpoint audit summary](outputs/stencil_run1_checkpoints/summary.json)
- [Checkpoint checks](outputs/stencil_run1_checkpoints/checkpoint_audit.csv)
- [All same-cohort accuracy summaries](outputs/stencil_run1_checkpoints/cohort_metrics.csv)
- [Per-update response comparisons](outputs/stencil_run1_checkpoints/feedback_pre_post.csv)
- [Later adaptive-feedback comparisons](outputs/stencil_run1_checkpoints/feedback_transfer.csv)
- [Feature support](outputs/stencil_run1_checkpoints/support.csv)
- [Cached-grid summary and limitations](outputs/stencil_run1_grid/summary.json)
- [Native grid spot checks](outputs/stencil_run1_grid/native_guard_spotchecks.csv)
- [Derived interpretation metrics](outputs/stencil_run1_report/interpretation_metrics.json)

To repeat audits, choose **new output folders**; existing audit folders are protected. From the repository root:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_run_audit --output analysis/surrogate_diagnostics/outputs/stencil_run1_trajectory_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_checkpoint_audit --output analysis/surrogate_diagnostics/outputs/stencil_run1_checkpoints_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_grid_audit --output analysis/surrogate_diagnostics/outputs/stencil_run1_grid_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_stencil_run1_notebook.py --execute
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_stencil_run1_report
```

The builders use the canonical completed audit folders by default; repeating into a new folder does not
silently replace the evidence used here. The HTML embeds linked plots and CSV/JSON evidence so it can be
shared as a standalone report.
"""
    source = HERE / 'STENCIL_RUN1_FINDINGS.md'
    source.write_text(text)
    render(source, source.with_suffix('.html'))
    return source


if __name__ == '__main__':
    print(build_report())
