"""Build stencil run4 findings from completed read-only replenishment audits."""

from pathlib import Path
from statistics import mean

from .build_stencil_run1_report import metric, number, read_csv, read_json
from .build_stencil_run2_report import table
from .dataset import write_json
from .render_findings import render


HERE = Path(__file__).resolve().parent
OUTPUTS = HERE / 'outputs'
LABELS = {f'stencil{n}_{stage}': f'Run{n} {stage}' for n in (1, 2, 3, 4) for stage in ('base', 'final')}


def percent_change(new, old):
    return 100 * (float(new) / float(old) - 1)


def build_report():
    trajectory_dir = OUTPUTS / 'stencil_run4_trajectory'
    checkpoint_dir = OUTPUTS / 'stencil_run4_checkpoints'
    grid_dir = OUTPUTS / 'stencil_run4_grid'
    report_dir = OUTPUTS / 'stencil_run4_report'
    report_dir.mkdir(parents=True, exist_ok=True)
    trajectory = read_json(trajectory_dir / 'summary.json')
    checkpoints = read_json(checkpoint_dir / 'summary.json')
    grid = read_json(grid_dir / 'summary.json')
    cohorts = read_csv(checkpoint_dir / 'cohort_metrics.csv')
    audit = read_csv(checkpoint_dir / 'checkpoint_audit.csv')
    updates = read_csv(checkpoint_dir / 'feedback_pre_post.csv')
    groups = read_csv(checkpoint_dir / 'cohort_groups.csv')
    online = [trajectory['online'][f'stencil_run{n}'] for n in (1, 2, 3, 4)]
    current, previous = online[3], online[2]
    best = current['best_round_record']
    validation = {label: metric(cohorts, label, 'initial_validation_stable') for label in LABELS}
    tests = {label: metric(cohorts, label, 'reserved_test') for label in LABELS}
    test_designs = read_csv(checkpoint_dir / 'reserved_test_by_design.csv')
    by_model = {label: {int(row['group_index']): row for row in test_designs if row['model_label'] == label}
                for label in ('stencil3_final', 'stencil4_final')}
    worse_test_designs = sum(float(row['delta_mae']) > float(by_model['stencil3_final'][index]['delta_mae'])
                             for index, row in by_model['stencil4_final'].items())
    concentration = checkpoints['reserved_error_concentration']['stencil4_final']
    supplemental = {label: metric(cohorts, label, 'supplemental_training') for label in LABELS}
    distributions = checkpoints['label_distributions']
    distribution_table = table(['Cohort', 'Designs', 'Nominal minimum [W]', 'Median |ΔP| [W]',
                                'ΔP RMS [W]', 'Maximum |ΔP| [W]', '|ΔP| > frozen scale'], [
        [label, row['design_count'], *[number(row[key]) for key in (
            'nominal_power_min_w', 'delta_abs_median_w', 'delta_rms_w', 'delta_abs_max_w')],
         f"{row['response_abs_above_effective_scale_count']}/{row['response_count']}"]
        for key, label in [('initial_train_stable', 'Original stable training'),
                           ('supplemental_training', 'New supplemental training'),
                           ('initial_validation_stable', 'Fixed validation'), ('reserved_test', 'Reserved test')]
        for row in [distributions[key]]])
    changes = {key: percent_change(current[key], previous[key]) for key in (
        'best_true_full_cost', 'true_full_cost_mean', 'nominal_power_mae', 'delta_mae', 'full_cost_mae')}
    validation_change = {key: percent_change(validation['stencil4_final'][key], validation['stencil3_final'][key])
                         for key in ('nominal_power_mae', 'delta_mae', 'full_cost_mae')}
    test_change = {key: percent_change(tests['stencil4_final'][key], tests['stencil3_final'][key])
                   for key in ('nominal_power_mae', 'delta_mae', 'full_cost_mae')}
    domain = grid['comparison_domain']
    cached_best = grid['cached_grid']['minimum_on_all_five_stable_domain']
    g3, g4 = [grid['models'][f'stencil_run{n}_final'] for n in (3, 4)]
    grid_changes = {name: percent_change(g4[name]['mean_absolute_cost_error'], g3[name]['mean_absolute_cost_error'])
                    for name in ('common_all_five_stable_finite_cost', 'common_core_true_cost_below_0_003')}
    online_table = table(['Metric', 'Run1', 'Run2', 'Run3', 'Run4'], [
        [title, *[number(row[key]) for row in online]] for title, key in (
            ('Best Finesse-verified full cost', 'best_true_full_cost'),
            ('Round of best verified design', 'best_true_full_cost_round'),
            ('Mean verified full cost', 'true_full_cost_mean'),
            ('Median verified full cost', 'median_true_full_cost'),
            ('Final verified full cost', 'last_true_full_cost'),
            ('Original online nominal-power MAE [W]', 'nominal_power_mae'),
            ('Original online signed ΔP MAE [W]', 'delta_mae'),
            ('Zero-response ΔP MAE on own designs [W]', 'zero_response_delta_mae_w'),
            ('ΔP MAE / zero-response baseline', 'delta_mae_divided_by_zero_response_mae'),
            ('Original online full-cost MAE', 'full_cost_mae'),
            ('Optimistic original predicted costs / 40', 'optimistic_cost_groups'))])

    def cohort_table(rows):
        return table(['Checkpoint', 'Nominal MAE [W]', 'All-row MAE [W]', 'ΔP MAE [W]',
                      'ΔP / zero baseline', 'Full-cost MAE'], [
            [LABELS[label], *[number(row[key]) for key in (
                'nominal_power_mae', 'power_mae', 'delta_mae', 'delta_to_zero_ratio', 'full_cost_mae')]]
            for label, row in rows.items()])

    sign_table = table(['Metric', 'Run1', 'Run2', 'Run3', 'Run4'], [
        ['Correct signs at |true ΔP| > 0.0001 W',
         *[f"{row['sign_thresholds']['0.0001']['correct']}/{row['sign_thresholds']['0.0001']['count']}" for row in online]],
        *[[f'NN predicts both {mirror} partners lower power / 40',
           *[row['shape_metrics'][mirror]['predicted_both_negative_count'] for row in online]]
          for mirror in ('ITM', 'ETM')],
        *[[f'{mirror} odd-response MAE [mW]',
           *[number(1000 * row['shape_metrics'][mirror]['odd_response_mae_w']) for row in online]]
          for mirror in ('ITM', 'ETM')],
        *[[f'{mirror} even-response MAE [mW]',
           *[number(1000 * row['shape_metrics'][mirror]['even_response_mae_w']) for row in online]]
          for mirror in ('ITM', 'ETM')]])
    evolution = {}
    for n in (1, 2, 3, 4):
        variant = f'stencil{n}'
        evolution[variant] = {}
        for stage in ('pre', 'post', 'final'):
            rows = [row for row in updates if row['variant'] == variant and row['stage'] == stage]
            if len(rows) != 40:
                raise ValueError(f'Expected forty {variant} {stage} rows.')
            evolution[variant][stage] = {key: mean(float(row[key]) for row in rows)
                for key in ('nominal_power_mae', 'delta_mae', 'full_cost_mae', 'delta_sign_accuracy_1e4')}
        pre = {row['round']: row for row in updates if row['variant'] == variant and row['stage'] == 'pre'}
        post = {row['round']: row for row in updates if row['variant'] == variant and row['stage'] == 'post'}
        evolution[variant]['improved_count'] = {key: sum(float(post[r][key]) < float(pre[r][key]) for r in pre)
            for key in ('nominal_power_mae', 'delta_mae', 'full_cost_mae')}
    evolution_table = table(['Run', 'Own forty selected designs evaluated with', 'Nominal MAE [W]',
                             'ΔP MAE [mW]', 'Full-cost MAE'], [
        [f'Run{n}', title, number(row['nominal_power_mae']), number(1000 * row['delta_mae']), number(row['full_cost_mae'])]
        for n in (1, 2, 3, 4)
        for stage, title in [('pre', 'Original pre-update model'), ('post', 'Immediately updated model'),
                             ('final', 'Final model: exposed replay')]
        for row in [evolution[f'stencil{n}'][stage]]])
    shared_table = table(['Same feedback labels', 'Final checkpoint', 'Nominal MAE [W]',
                          'ΔP MAE [mW]', 'ΔP / zero', 'Fitting exposure'], [
        [f'Run{n}: 40 designs', f'Run{model} final', number(row['nominal_power_mae']),
         number(1000 * float(row['delta_mae'])), number(row['delta_to_zero_ratio']),
         'Own feedback replay' if model == n else 'No fitting of these labels']
        for n in (1, 2, 3, 4) for model in (1, 2, 3, 4)
        for row in [metric(cohorts, f'stencil{model}_final', f'stencil{n}_feedback')]])
    selected = [row for row in audit if int(row['round']) == 0]
    selection_table = table(['Run', 'Selected epoch', 'Power-loss minimum epoch', 'Nominal loss',
                             'Weighted ΔP loss', 'Joint score', 'ΔP share'], [
        [row['variant'].replace('stencil', 'Run'), row['best_epoch'], row['all_row_power_minimum_epoch'],
         *[number(row[key]) for key in ('selected_nominal_loss', 'selected_weighted_delta_loss', 'best_selection_score')],
         f"{100 * float(row['selected_delta_fraction']):.2f}%"] for row in selected])
    grid_table = table(['Checkpoint', 'Finite / eligible', 'Invalid in domain', 'Cost MAE',
                        'Core cost MAE', 'Median absolute relative error'], [
        [label.replace('stencil_run', 'Run').replace('_', ' '),
         f"{values['jointly_finite_count']}/{domain['eligible_count']}", values['invalid_prediction_count'],
         number(values['mean_absolute_cost_error']), number(model['common_core_true_cost_below_0_003']['mean_absolute_cost_error']),
         f"{100 * values['median_absolute_relative_cost_error']:.2f}%"]
        for label, model in grid['models'].items()
        for values in [model['common_all_five_stable_finite_cost']]])
    minima_table = table(['NN grid minimum', 'ITM ROC [m]', 'ETM ROC [m]', 'Predicted cost',
                          'Cached Finesse cost', 'True rank / 1946', 'Gap above cached best'], [
        [label.replace('stencil_run', 'Run').replace('_', ' '),
         *[number(point[key]) for key in ('itm_roc', 'etm_roc', 'predicted_cost', 'cached_finesse_cost')],
         point['cached_true_cost_rank_among_eligible_finite'],
         f"{100 * point['cached_cost_relative_gap_from_eligible_cached_best']:.3f}%"]
        for label, model in grid['models'].items() for point in [model['predicted_minimum_on_common_domain']]])
    old_best_replay = next(row for row in groups if row['model_label'] == 'stencil4_final'
        and row['cohort'] == 'stencil1_feedback' and row['policy'] == 'production' and int(row['round']) == 1)
    own_best_replay = next(row for row in groups if row['model_label'] == 'stencil4_final'
        and row['cohort'] == 'stencil4_feedback' and row['policy'] == 'production' and int(row['round']) == best['round'])
    derived = {
        'online_percent_changes_vs_run3': changes, 'final_validation_percent_changes_vs_run3': validation_change,
        'final_reserved_test_percent_changes_vs_run3': test_change, 'final_grid_mae_percent_changes_vs_run3': grid_changes,
        'best_verified_run4': best, 'retained_best': trajectory['retained_best'],
        'best_cost_percent_change_vs_run1': percent_change(best['true_total_cost'], online[0]['best_true_full_cost']),
        'best_cost_percent_gap_above_eligible_cached_best': percent_change(best['true_total_cost'], cached_best['cached_finesse_cost']),
        'feedback_updates': evolution, 'run4_final_replay_at_run1_best': old_best_replay,
        'run4_final_replay_at_own_best': own_best_replay,
        'sources_unchanged': trajectory['source_hashes_before_and_after_equal']
            and checkpoints['source_hashes_before_and_after_equal'] and grid['source_hashes_unchanged'],
    }
    write_json(report_dir / 'interpretation_metrics.json', derived)
    text = f"""# Stencil run4: more stable training data, mixed search gains and worse held-out responses

## Main result

**Adding seventeen stable training designs produced a small improvement over run3's verified search,
but did not improve shared-validation or reserved-test response accuracy.** Run4's best cost is
**{best['true_total_cost']:.12f}**, in **round {best['round']}**: **{-changes['best_true_full_cost']:.3f}% lower than run3**,
yet **{derived['best_cost_percent_change_vs_run1']:.3f}% higher than run1**. Run1 round1 remains the incumbent.
Run4's mean verified cost improves **{-changes['true_full_cost_mean']:.3f}%** against run3.

On the **same fifteen validation designs**, final signed-response MAE rises from
**{float(validation['stencil3_final']['delta_mae']):.6f} to {float(validation['stencil4_final']['delta_mae']):.6f} W**
(**{validation_change['delta_mae']:.2f}% worse**). On the **five new reserved test designs**, it rises from
**{float(tests['stencil3_final']['delta_mae']):.6f} to {float(tests['stencil4_final']['delta_mae']):.6f} W**
(**{test_change['delta_mae']:.2f}% worse**). Run2 final is better on both shared cohorts.
The reserved test is small; this is evidence about these labels, not a population-wide ranking.

The cached stable-grid mean cost error improves slightly, but error in the useful low-cost region worsens.
Thus restoring the training count to eighty has not solved response fitting or established a better surrogate.
This is one matched recorded seed schedule with different adaptive trajectories, not repeated-seed evidence.

All forty feedback rounds and post-training evaluation completed. This analysis reads saved powers and
weights, performs NN inference/beam tracing, and reuses an existing cost cache. It starts no fitting, PSO,
or new Finesse power simulations. Open [the executed overview notebook](results_overview_stencil_run4.ipynb)
for editable round inspection and complete plots.

{online_table}

Online error columns use each run's own chosen designs. They are not paired same-location comparisons.

![Original online costs, powers, and responses](outputs/stencil_run4_trajectory/online_cost_power.png)

## The experiment: 80 training, 15 validation, five separate tests

| Cohort | Existing stable designs | New designs | Total designs | Power labels |
| --- | ---: | ---: | ---: | ---: |
| Training | 63 | 17 | 80 | 400 |
| Validation used for checkpoint selection | 15 | 0 | 15 | 75 |
| Separate post-training evaluation | 0 | 5 | 5 | 25 |

Each design has nominal, ITM+, ITM−, ETM+, ETM− powers with nominal input q held fixed for the four partners.
The original 500-row file is byte-identical across runs1–4; its excluded groups remain on disk for provenance.
The new training file contains **85 labels**, and the test file **25 labels**. Those are power-label counts,
not design counts. Test geometry and role assignments were fixed before generating new labels.

The seventeen new training locations fill geometric coverage gaps using seeded LHS candidates and maximin
selection, seed **10402**. Every new stencil passes strict **0 < G < 1** at all five geometries, with
`G = (1 + L/R_ITM) * (1 - L/R_ETM)`, `L = 3994.47 m`, step **0.0033** of ROC magnitude.
They avoid all original and earlier feedback nominal coordinates. This is targeted coverage expansion,
not a random sample-count experiment: added positions and label difficulty change along with count.
The g gate remains a geometric constraint and does not guarantee locking or high power.

Run4 retains run3's two-input/five-output float64 `2 → 64 → 64 → 5` SiLU architecture, nominal/odd/even
heads, λ **10**, multiplier **0.1**, reference scale **8.92519708813148 W**, effective scale
**0.892519708813148 W**, and exact run2 input normalization. The denominator is not refitted on the
new labels. Training starts fresh. All **25,940 optimizer updates**, feedback weight **100**, split
seed **9302**, PSO seed **1729**, and round seeds **1730–1769** are preserved. Both strict-domain runs
select checkpoints using the exact same fifteen original stable validation groups.

All **164 checkpoints** across runs1–4 pass their population, scale, normalization, source, chain, replay,
selected-score reconstruction, and update-budget checks. Run4's training extension has frozen hashes,
roles and membership in every stage. All 200 online graphs match their original Finesse powers, exact
ROC steps, fixed input q, and stability. The saved test comparison's eight model results independently
reconstruct with **zero numeric residual**. Test-label timing is supported by the saved driver contract
and artifacts; metadata alone cannot replay historical execution. Unarchived swarms/random draws and a
complete dirty-source snapshot are unavailable, so recorded controls are not a byte-for-byte execution replay.

## Verified best design and retained incumbent

| Quantity | Run4 best verified design |
| --- | --- |
| Round / producing checkpoint stage | {best['round']} / {best['checkpoint_round']} |
| ITM ROC | {best['itm_roc']:.9f} m |
| ETM ROC | {best['etm_roc']:.9f} m |
| Nominal Finesse power | {best['nominal_power']:.12f} W |
| Original NN nominal power | {best['predicted_nominal_power']:.12f} W |
| Verified full cost | {best['true_total_cost']:.12f} |
| Original NN full cost | {best['predicted_total_cost']:.12f} |
| All-five G range | {best['g_min_five']:.9f}–{best['g_max_five']:.9f} |

Run4 improves run3 by only **0.185%** in its best verified cost. Matching seeds permits different swarm
paths and feedback locations; that small difference is not evidence of a repeatable optimization gain.
All forty saved chosen neighborhoods are stable in every stencil run, including runs1/2 before the strict gate.

Keep **run1 round1**: ITM **−2572.854884122 m**, ETM **2647.875023767 m**, verified cost
**{online[0]['best_true_full_cost']:.12f}**. That geometry already passes the all-five rule.
Run4 final replays it with predicted cost **{number(old_best_replay['predicted_full_cost'])}** and its own best
with **{number(own_best_replay['predicted_full_cost'])}**; predictions do not replace the verified ranking.
Own-best replay includes fitting exposure.

![Geometry trajectories](outputs/stencil_run4_trajectory/online_geometry.png)

## Same fifteen validation designs

These are the same 75 power labels and sixty signed responses for all eight checkpoints. The labels were
held out of weight updates but repeatedly used for checkpoint selection, so they are a selection holdout.
The flat-response baseline on this cohort is **0.039696965 W**.

{cohort_table(validation)}

Run4 final nominal-power error is **{validation_change['nominal_power_mae']:.2f}% higher** than run3,
response error **{validation_change['delta_mae']:.2f}% higher**, and cost error
**{validation_change['full_cost_mae']:.2f}% higher**. Its response MAE is
**{float(validation['stencil4_final']['delta_to_zero_ratio']):.3f}×** the zero-response baseline.
Restoring the design count did not restore the earlier valid-domain accuracy on these labels.

![Shared validation metrics](outputs/stencil_run4_checkpoints/shared_validation_metrics.png)

## Five new reserved test designs

These five designs were assigned to evaluation before any new powers were generated. Their labels did
not enter fitting, fine-tuning, or checkpoint selection. All eight saved models are compared on exactly
the same **25 powers and twenty signed differences**. Source/hash and exact-coordinate overlap checks
against original, supplemental and feedback data pass. All five have complete valid fixed-q labels.

{cohort_table(tests)}

The zero-response baseline is **{float(tests['stencil4_final']['zero_delta_mae']):.9f} W**. Run4 final response error is
**{float(tests['stencil4_final']['delta_to_zero_ratio']):.3f}×** that baseline, versus
**{float(tests['stencil3_final']['delta_to_zero_ratio']):.3f}×** for run3 and
**{float(tests['stencil2_final']['delta_to_zero_ratio']):.3f}×** for run2. Run4 has no invalid predicted costs here;
these are finite but inaccurate responses, not excluded examples or missing-label failures.

Run4 final response error exceeds run3 on **{worse_test_designs}/5** individual test designs. Its largest
single-design contribution is **{100 * concentration['delta_mae']['largest_share_of_sum_absolute_errors']:.2f}%**
of the summed response MAE, and the largest cost-error contribution is
**{100 * concentration['cost_error']['largest_share_of_sum_absolute_errors']:.2f}%**. Thus one location alone
does not account for a majority of response or cost error, although the cohort remains small.

![Reserved test comparison](outputs/stencil_run4_notebook/reserved_test_metrics.png)

![Per-design test response errors](outputs/stencil_run4_notebook/reserved_test_per_design.png)

Five geometry-selected tests are too few for a strong global claim, and nearby samples need not be
independent. Per-design evidence is shown rather than treating twenty correlated responses as twenty
independent test designs. Now that these results are examined for choosing the next experiment, future
reuse is a development comparison; a later final accuracy claim should use additional untouched labels.

## Did the seventeen additional training designs help where they were fitted?

![Original and added stable design coverage](outputs/stencil_run4_notebook/initial_and_supplemental_coverage.png)

The new cohort has much larger true responses than the online optimum region: its zero-response MAE is
**{float(supplemental['stencil4_final']['zero_delta_mae']):.6f} W**, compared with run4 online's
**{current['zero_response_delta_mae_w']:.6f} W**. These are different geometries, so their MAEs should not
be interpreted as a single accuracy scale. New training coverage includes difficult response behavior.

{distribution_table}

The supplemental response RMS is **24.48 W**, versus **8.57 W** on the original 63 stable training
designs, and maximum |ΔP| is **146.52 W**, versus **60.89 W**. The new all-five G range reaches down to
**0.0000920**, compared with **0.001432** in the original stable training subset. These are more than
seventeen additional examples from an unchanged interior distribution. They extend toward difficult
stable edges, with lower nominal powers and a wider response range. All new labels are nonzero with
valid fixed input q, so these differences are not explained by missing or failed labels.

{cohort_table(supplemental)}

Run4 final response MAE on its seventeen new training designs is **{float(supplemental['stencil4_final']['delta_mae']):.6f} W**,
an improvement over earlier models on those same labels but still **{float(supplemental['stencil4_final']['delta_to_zero_ratio']):.4f}×**
the zero-response baseline. This is exposed training replay, not held-out generalization. Substantial error
even on fitted additions means that data availability alone has not produced accurate response fitting.
Label dynamic range, representation, loss balance, and optimization remain hypotheses; this audit does
not measure gradients or prove which mechanism caused the tradeoff.

![Supplemental training cohort metrics](outputs/stencil_run4_checkpoints/supplemental_training_metrics.png)

## Online response shape and fine-tuning

Run4's original online nominal MAE improves **{-changes['nominal_power_mae']:.2f}%** and response MAE
**{-changes['delta_mae']:.2f}%** relative to run3, on different chosen designs. However, its response error is
**{current['delta_mae_divided_by_zero_response_mae']:.3f}×** its own zero-response baseline, whereas run3 was
approximately **{previous['delta_mae_divided_by_zero_response_mae']:.3f}×**. Run4 does not beat the flat baseline online.
Full-cost MAE is **{changes['full_cost_mae']:.2f}% higher**, despite the smaller watt response error.

{sign_table}

All 160 true online responses decrease power in each run. A constant negative sign would therefore
score 100%; sign accuracy alone is weak evidence here. Run4 gets **90/160**, down from run3's 107/160.
No responses exceed the older 0.1 W significance threshold. The objective uses absolute response
magnitudes, so signs and the full cost measure different aspects of fit.

![Original online responses](outputs/stencil_run4_trajectory/online_responses.png)

{evolution_table}

Each pre/post pair uses the same new design around its own update. Final replay includes exposure to
that feedback. For run4, immediate updates improve nominal error on
**{evolution['stencil4']['improved_count']['nominal_power_mae']}/40** designs, response error on
**{evolution['stencil4']['improved_count']['delta_mae']}/40**, and full-cost error on
**{evolution['stencil4']['improved_count']['full_cost_mae']}/40**. Later replay need not preserve the latest local accuracy.

{shared_table}

Compare models within each cohort. Final own-feedback entries are fitted replay; other feedback labels
are unfitted by that model but adaptive and spatially correlated. They are not interchangeable test sets.

![Checkpoint and feedback evolution](outputs/stencil_run4_checkpoints/checkpoint_and_feedback_evolution.png)

![Run4 best round: original and final responses](outputs/stencil_run4_notebook/selected_round_{best['round']}_responses.png)

## Checkpoint selection

{selection_table}

Run4 selects base epoch **235**, while the diagnostic all-row power minimum is at **585**.
The weighted response term contributes **83.28%** of the selected joint validation score, versus
**48.87%** in run3. These are loss-value shares, not measured gradient shares. Run3 and run4 use the same
fifteen validation designs, lambda and denominator, so their selected joint scores can be compared directly.
Run1 uses another response scale, and run2's selection includes five additional unstable groups.
All selected-weight component reconstructions pass; the largest run4 score residual is
**{checkpoints['controls']['stencil4']['max_selection_score_absolute_residual']:.3g}**.
Alternative-epoch weights were not saved, so this does not replay counterfactual selections or searches.

![Base training histories](outputs/stencil_run4_notebook/base_training_histories.png)

## Existing 50×50 Finesse grid

All eight models use the same **1,946 all-five-stable points**, including **697** with true cost below 0.003.
Every eligible point receives native beam tracing plus NN inference. The 554 excluded geometries are
counted separately from invalid NN costs. Run1 final has six invalid costs; all other models have zero.
A secondary eight-model complete-case comparison uses the same 1,940 finite points for every model.
All **72** production-adapter arithmetic checks agree. No new Finesse powers are solved.

{grid_table}

Run4 final's overall mean cost error improves **{-grid_changes['common_all_five_stable_finite_cost']:.2f}%** against run3,
but its core-region mean error worsens **{grid_changes['common_core_true_cost_below_0_003']:.2f}%**. Median absolute
relative error rises from **{100 * g3['common_all_five_stable_finite_cost']['median_absolute_relative_cost_error']:.2f}%** to
**{100 * g4['common_all_five_stable_finite_cost']['median_absolute_relative_cost_error']:.2f}%**.
Relative error is `abs(predicted−true)/true`. A small improvement in an edge-sensitive global mean does
not establish better calibration in the useful low-cost region.

![Eligible grid and cached Finesse costs](outputs/stencil_run4_grid/stability_domain.png)

![Run4 predicted cost surfaces and relative errors](outputs/stencil_run4_grid/overview.png)

{minima_table}

The eligible cached best remains **{cached_best['cached_finesse_cost']:.12f}**, at ITM
**{cached_best['itm_roc']:.6f} m**, ETM **{cached_best['etm_roc']:.6f} m**. Run4's online best is
**{derived['best_cost_percent_gap_above_eligible_cached_best']:.3f}% above** this sampled minimum.
Run4 final's predicted grid minimum has true cached rank **210**, versus run3's **248** and run2's **55**.
Its true cost gap is **4.832%**, versus run3's **5.817%** and run2's **1.109%**.

The cached best ranks previously simulated grid points; the predicted best minimizes NN cost; the online
best ranks forty Finesse-verified PSO candidates. None proves a continuous global optimum. The cache
stores costs rather than five powers, so true grid ΔP MAE cannot be recovered. Its objective/detector/step
are checked, but it lacks a complete optical-model source hash and has no asserted spatial independence.

## Recommendation

1. **Keep run1's best verified online design as the incumbent and retain the all-five g gate.** The
   constraint meets the specified geometry requirement. It does not guarantee a better trained model.
2. **Do not attribute run3's regression simply to having 63 rather than 80 training designs.** Restoring
   eighty with these added geometries did not improve the same validation or reserved-test responses.
   Count and chosen coverage changed together, so this also does not show that more data is harmful.
3. **A beam-size input experiment is now a reasonable next comparison.** Use exactly run4's labels,
   split, g policy, loss, normalization policy, update budget and recorded seed schedule; append only
   nominal ITM and ETM beam radii from the cheap trace. The NN continues to predict nominal power and
   four signed responses directly. These features are derived from geometry, so they add a potentially
   useful representation rather than independent physical information. Preserve the existing ROC
   normalization; fit new beam-feature statistics using training designs only and freeze them during
   feedback. Improvement remains a hypothesis.
4. **Judge any next representation on common labels and verified search costs.** Keep the existing
   fifteen-design selection cohort fixed; use the already-examined five-design test for diagnostic
   comparisons and reserve additional untouched designs for a later final claim. Additional matched seeds
   would establish whether small verified cost differences repeat.

No training, next-run preparation, production setting changes, or new simulations were performed for this analysis.

## Reproduce and inspect

Restricted numeric/graph readers and safe weights-only checkpoint loading preserve the original artifacts.
Each audit records and verifies source hashes. The notebook uses completed CSV/JSON evidence only.
All **104 diagnostics regression tests pass**. The final preservation check verifies **519 existing
run, data, model, evaluation and plan artifacts unchanged**; all nine notebook code cells execute successfully.

- [Trajectory and controls](outputs/stencil_run4_trajectory/summary.json)
- [Detailed frozen controls](outputs/stencil_run4_trajectory/controls.json)
- [Original online rounds](outputs/stencil_run4_trajectory/online_rounds.csv)
- [Checkpoint, cohort and test audit](outputs/stencil_run4_checkpoints/summary.json)
- [All checkpoint checks](outputs/stencil_run4_checkpoints/checkpoint_audit.csv)
- [Same-cohort metrics](outputs/stencil_run4_checkpoints/cohort_metrics.csv)
- [Original, supplemental and test label distributions](outputs/stencil_run4_checkpoints/label_distributions.json)
- [Reserved-test results by design](outputs/stencil_run4_checkpoints/reserved_test_by_design.csv)
- [Independent reserved-test reconstruction](outputs/stencil_run4_checkpoints/reserved_test_checks.csv)
- [Recomputed reserved-test metrics](outputs/stencil_run4_checkpoints/reserved_test_recomputed.csv)
- [Per-update metrics](outputs/stencil_run4_checkpoints/feedback_pre_post.csv)
- [Later-feedback transfer](outputs/stencil_run4_checkpoints/feedback_transfer.csv)
- [Grid metrics, minima and provenance](outputs/stencil_run4_grid/summary.json)
- [Common-domain grid metrics](outputs/stencil_run4_grid/metrics.csv)
- [NN grid minima](outputs/stencil_run4_grid/minima.csv)
- [Native adapter checks](outputs/stencil_run4_grid/native_adapter_spotchecks.csv)
- [Derived interpretation metrics](outputs/stencil_run4_report/interpretation_metrics.json)
- [Final validation and artifact-preservation checks](outputs/stencil_run4_report/validation.json)

Choose new output directories when repeating audits. Builders read the canonical completed folders above.

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_replenishment_run_audit --output analysis/surrogate_diagnostics/outputs/stencil_run4_trajectory_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_replenishment_checkpoint_audit --output analysis/surrogate_diagnostics/outputs/stencil_run4_checkpoints_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_replenishment_grid_audit --output analysis/surrogate_diagnostics/outputs/stencil_run4_grid_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_stencil_run4_notebook.py --execute
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_stencil_run4_report
```

The HTML embeds figures and linked CSV/JSON evidence for sharing. Earlier reports:
[run1](STENCIL_RUN1_FINDINGS.html), [run2](STENCIL_RUN2_FINDINGS.html), [run3](STENCIL_RUN3_FINDINGS.html).
"""
    source = HERE / 'STENCIL_RUN4_FINDINGS.md'
    source.write_text(text)
    render(source, source.with_suffix('.html'))
    return source


if __name__ == '__main__':
    print(build_report())
