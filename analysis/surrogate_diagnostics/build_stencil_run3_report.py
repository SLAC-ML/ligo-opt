"""Build stencil run3 findings from completed saved-artifact audits."""

from pathlib import Path
from statistics import mean

from .build_stencil_run1_report import metric, number, read_csv, read_json
from .build_stencil_run2_report import table
from .dataset import write_json
from .render_findings import render


HERE = Path(__file__).resolve().parent
OUTPUTS = HERE / 'outputs'
LABELS = {f'stencil{n}_{stage}': f'Run{n} {stage}'
          for n in (1, 2, 3) for stage in ('base', 'final')}


def build_report():
    trajectory_dir = OUTPUTS / 'stencil_run3_trajectory'
    checkpoint_dir = OUTPUTS / 'stencil_run3_checkpoints'
    grid_dir = OUTPUTS / 'stencil_run3_grid'
    report_dir = OUTPUTS / 'stencil_run3_report'
    report_dir.mkdir(parents=True, exist_ok=True)
    trajectory = read_json(trajectory_dir / 'summary.json')
    checkpoints = read_json(checkpoint_dir / 'summary.json')
    grid = read_json(grid_dir / 'summary.json')
    cohorts = read_csv(checkpoint_dir / 'cohort_metrics.csv')
    updates = read_csv(checkpoint_dir / 'feedback_pre_post.csv')
    audit = read_csv(checkpoint_dir / 'checkpoint_audit.csv')
    groups = read_csv(checkpoint_dir / 'cohort_groups.csv')
    online = [trajectory['online'][f'stencil_run{n}'] for n in (1, 2, 3)]
    new = online[2]
    best = new['best_round_record']
    controls = trajectory['controls']
    domain = grid['comparison_domain']
    cached_best = grid['cached_grid']['minimum_on_all_five_stable_domain']
    best_changes = {str(n): 100 * (new['best_true_full_cost'] / online[n - 1]['best_true_full_cost'] - 1)
                    for n in (1, 2)}
    mean_changes = {str(n): 100 * (new['true_full_cost_mean'] / online[n - 1]['true_full_cost_mean'] - 1)
                    for n in (1, 2)}
    stable_validation = {label: metric(cohorts, label, 'initial_validation_stable') for label in LABELS}
    holdout_delta_change = 100 * (float(stable_validation['stencil3_final']['delta_mae']) /
                                  float(stable_validation['stencil2_final']['delta_mae']) - 1)
    holdout_nominal_change = 100 * (float(stable_validation['stencil3_final']['nominal_power_mae']) /
                                    float(stable_validation['stencil2_final']['nominal_power_mae']) - 1)
    online_table = table(['Metric', 'Stencil run1', 'Stencil run2', 'Stencil run3'], [
        [label, *[number(row[key]) for row in online]] for label, key in (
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
            ('Optimistic original cost predictions / 40', 'optimistic_cost_groups'))])
    validation_table = table(['Checkpoint', 'Nominal MAE [W]', 'All-row MAE [W]',
                              'ΔP MAE [W]', 'ΔP / zero baseline', 'Full-cost MAE'], [
        [LABELS[label], *[number(row[key]) for key in ('nominal_power_mae', 'power_mae', 'delta_mae',
                                                     'delta_to_zero_ratio', 'full_cost_mae')]]
        for label, row in stable_validation.items()])
    counts_table = table(['Initial cohort', 'Designs', 'Rows', 'Zero-power rows'], [
        [name.replace('_', ' '), values['groups'], values['rows'], values['zero_power_rows']]
        for name, values in checkpoints['data_counts'].items()
        if name in ('initial_all', 'initial_train_stable', 'initial_validation_stable',
                    'initial_train_excluded', 'initial_validation_excluded')])
    shared_table = table(['Same labeled feedback cohort', 'Checkpoint', 'Nominal MAE [W]',
                          'ΔP MAE [mW]', 'ΔP / zero baseline', 'Fitting exposure'], [
        [f'Run{n}: 40 designs', LABELS[label], number(row['nominal_power_mae']),
         number(1000 * float(row['delta_mae'])), number(row['delta_to_zero_ratio']),
         'Own feedback replay' if row['exposure'] == 'own_feedback_replay_fit' else 'No feedback-label fitting']
        for n in (1, 2, 3) for label in LABELS
        for row in [metric(cohorts, label, f'stencil{n}_feedback')]])
    shape_table = table(['Metric', 'Run1', 'Run2', 'Run3'], [
        ['Correct signs at |true ΔP| > 0.0001 W',
         *[f"{row['sign_thresholds']['0.0001']['correct']}/{row['sign_thresholds']['0.0001']['count']}" for row in online]],
        *[[f'NN predicts both {mirror} perturbations lower power / 40',
           *[row['shape_metrics'][mirror]['predicted_both_negative_count'] for row in online]]
          for mirror in ('ITM', 'ETM')],
        *[[f'{mirror} odd-response MAE [mW]',
           *[number(1000 * row['shape_metrics'][mirror]['odd_response_mae_w']) for row in online]]
          for mirror in ('ITM', 'ETM')],
        *[[f'{mirror} even-response MAE [mW]',
           *[number(1000 * row['shape_metrics'][mirror]['even_response_mae_w']) for row in online]]
          for mirror in ('ITM', 'ETM')]])
    evolution = {}
    for n in (1, 2, 3):
        variant = f'stencil{n}'
        evolution[variant] = {}
        for stage in ('pre', 'post', 'final'):
            current = [row for row in updates if row['variant'] == variant and row['stage'] == stage]
            if len(current) != 40:
                raise ValueError(f'Expected forty {variant} {stage} records.')
            evolution[variant][stage] = {key: mean(float(row[key]) for row in current)
                for key in ('nominal_power_mae', 'delta_mae', 'full_cost_mae', 'delta_sign_accuracy_1e4')}
        before = {int(row['round']): row for row in updates if row['variant'] == variant and row['stage'] == 'pre'}
        after = {int(row['round']): row for row in updates if row['variant'] == variant and row['stage'] == 'post'}
        evolution[variant]['improved_count'] = {key: sum(float(after[r][key]) < float(before[r][key]) for r in before)
            for key in ('nominal_power_mae', 'delta_mae', 'full_cost_mae')}
    evolution_table = table(['Run', 'Same newest designs evaluated with', 'Nominal MAE [W]',
                             'ΔP MAE [mW]', 'Full-cost MAE'], [
        [f'Run{n}', title, number(row['nominal_power_mae']), number(1000 * row['delta_mae']), number(row['full_cost_mae'])]
        for n in (1, 2, 3)
        for stage, title in [('pre', 'Original pre-update model'), ('post', 'Immediately updated model'),
                             ('final', 'Final model: exposed replay')]
        for row in [evolution[f'stencil{n}'][stage]]])
    selected = [row for row in audit if int(row['round']) == 0]
    selected_table = table(['Run', 'Selected base epoch', 'Power-loss minimum epoch',
                            'Nominal loss', 'Weighted ΔP loss', 'Joint score', 'ΔP share'], [
        [row['variant'].replace('stencil', 'Run'), row['best_epoch'], row['all_row_power_minimum_epoch'],
         *[number(row[key]) for key in ('selected_nominal_loss', 'selected_weighted_delta_loss', 'best_selection_score')],
         f"{100 * float(row['selected_delta_fraction']):.2f}%"] for row in selected])
    grid_table = table(['Checkpoint', 'Finite / eligible', 'Invalid within domain',
                        'Cost MAE', 'Core cost MAE', 'Median absolute relative error'], [
        [label.replace('stencil_run', 'Run').replace('_', ' '),
         f"{values['jointly_finite_count']}/{domain['eligible_count']}", values['invalid_prediction_count'],
         number(values['mean_absolute_cost_error']),
         number(model['common_core_true_cost_below_0_003']['mean_absolute_cost_error']),
         f"{100 * values['median_absolute_relative_cost_error']:.2f}%"]
        for label, model in grid['models'].items()
        for values in [model['common_all_five_stable_finite_cost']]])
    minima_table = table(['NN grid minimum', 'ITM ROC [m]', 'ETM ROC [m]', 'Predicted cost',
                          'Cached Finesse cost', 'True rank / 1946', 'Gap above cached best'], [
        [label.replace('stencil_run', 'Run').replace('_', ' '),
         *[number(point[key]) for key in ('itm_roc', 'etm_roc', 'predicted_cost', 'cached_finesse_cost')],
         point['cached_true_cost_rank_among_eligible_finite'],
         f"{100 * point['cached_cost_relative_gap_from_eligible_cached_best']:.3f}%"]
        for label, model in grid['models'].items()
        for point in [model['predicted_minimum_on_common_domain']]])
    own_replay = metric(cohorts, 'stencil3_final', 'stencil3_feedback')
    old_best_replay = next(row for row in groups if row['model_label'] == 'stencil3_final'
        and row['cohort'] == 'stencil1_feedback' and row['policy'] == 'production' and int(row['round']) == 1)
    new_best_replay = next(row for row in groups if row['model_label'] == 'stencil3_final'
        and row['cohort'] == 'stencil3_feedback' and row['policy'] == 'production' and int(row['round']) == best['round'])
    derived = {
        'best_cost_percent_change_run3_relative_to': best_changes,
        'mean_cost_percent_change_run3_relative_to': mean_changes,
        'final_shared_validation_response_mae_percent_change_vs_run2': holdout_delta_change,
        'final_shared_validation_nominal_mae_percent_change_vs_run2': holdout_nominal_change,
        'online_improvement_over_zero_response_baseline_percent': 100 * (1 - new['delta_mae_divided_by_zero_response_mae']),
        'feedback_update_metrics': evolution,
        'run3_best': best,
        'retained_best': trajectory['retained_best'],
        'run3_final_replay_at_run1_best': old_best_replay,
        'run3_final_replay_at_run3_best': new_best_replay,
        'run3_best_gap_above_eligible_cached_best_percent': 100 * (best['true_total_cost'] / cached_best['cached_finesse_cost'] - 1),
        'source_artifacts_unchanged': trajectory['source_hashes_before_and_after_equal']
            and checkpoints['source_hashes_before_and_after_equal'] and grid['source_hashes_unchanged'],
    }
    write_json(report_dir / 'interpretation_metrics.json', derived)
    text = f"""# Stencil run3: stability enforced, no verified search improvement

## Main result

**The all-five g-factor policy worked as a geometric constraint, but filtering training and search did not improve the best Finesse-verified design on this seed schedule.**
Run3's best full cost is **{best['true_total_cost']:.12f}**, in **round {best['round']}**:
**{best_changes['2']:.3f}% higher than run2** and **{best_changes['1']:.3f}% higher than run1**.
Mean verified cost is **{mean_changes['2']:.3f}% higher than run2**.
Run1's round1 design remains the best verified online candidate and already satisfies the new all-five rule.

The surrogate results are mixed. Original online signed-response MAE drops to
**{1000 * new['delta_mae']:.3f} mW**, but the same designs' zero-response baseline is
**{1000 * new['zero_response_delta_mae_w']:.3f} mW**: only
**{derived['online_improvement_over_zero_response_baseline_percent']:.2f}% better than predicting no change**.
On the same fifteen stable validation designs, the final model's response MAE is
**{holdout_delta_change:.2f}% worse than run2**, and nominal-power MAE is **{holdout_nominal_change:.2f}% worse**.
Stable-grid mean cost error improves, while the final model's median relative error and preferred grid minimum worsen.
This supports keeping the hard stability constraint when required, without treating stable-only training as an established accuracy improvement.

All forty feedback rounds finished. This analysis reads saved labels and checkpoints, runs NN inference and
beam traces, and reuses the existing cached Finesse grid. It launches no training, PSO, or new power solves.
Open [the executed overview notebook](results_overview_stencil_run3.ipynb) for editable round inspection and complete evidence.

{online_table}

Online metrics use each run's own adaptively selected geometries; they are not paired accuracy comparisons.
The same-label validation and feedback comparisons below address that distinction.

![Original online costs and errors](outputs/stencil_run3_trajectory/online_cost_power.png)

## What changed and what was verified

Run3 remains in the existing `MLP/stencil/` namespace. Its float64 network is
`2 → 64 → SiLU → 64 → SiLU → 5`, with nominal ROCs as inputs and nominal log-power plus
odd/even responses as outputs. The decoder is `ΔP+ = b + a`, `ΔP− = b − a`.
The nominal input beam is held fixed across each ±0.33% partner stencil.

For the signed-ROC convention used by this repository, the shared analytic gate is:

`G = (1 + L / R_ITM) * (1 - L / R_ETM)`, with `L = 3994.47 m`.

The nominal and all four actual partner geometries must satisfy **strict 0 < G < 1**.
Failure gives infinite objective cost before NN/beam-trace or Finesse power evaluation.
The same geometry mask excludes whole training and validation groups.
Geometric stability is not a classifier for every lock failure and does not imply high power.

The complete initial HDF5 remains **500 rows / 100 designs**, with exactly the same bytes and sample
manifest as runs1/2. The original 80/20 split identities remain unchanged. Eligibility leaves:

{counts_table}

The filter uses geometry alone. There happen to be **zero zero-power rows in the 78 eligible initial
groups**; the implementation would retain stable zero-power labels if present. Six positive-power rows
also lie in excluded groups, so this intervention is not equivalent to deleting rows whose labels are zero.

Run3 starts from fresh weights; run2's base checkpoint supplies only checked preprocessing.
Input mean and scale are copied exactly, along with reference response scale **8.92519708813148 W**
and effective scale **0.892519708813148 W**. Lambda remains **10**, multiplier **0.1**.
The scale and normalization are not refitted after filtering. The pre-run initialization check verified
fresh seeded weights; different saved trained weights alone cannot prove initialization history.

The audit verifies all **123 saved checkpoints** across runs1–3: selection-score reconstruction,
data hashes, original splits, run3 eligibility masks, frozen preprocessing, scale provenance, replay chronology,
and row counts. All checks pass. Each run keeps **25,940 optimizer updates**, including thirteen updates
per base epoch; newest complete feedback weight stays **100**. Split seed is **9302**,
PSO seed **1729**, round seeds **1730–1769**, with 20 particles × 100 iterations × 40 rounds.
Saved software versions also match. Recorded controls and hashes do not recover unarchived initial swarms,
per-step random draws, or a complete historical dirty-source snapshot.

Run3 changes both allowed search geometries and the fitting/selection populations. It is a combined
intervention, so it cannot isolate the effect of the objective gate from the effect of removing training groups.
Matching seeds does not force identical adaptive trajectories, and one schedule is not repeated-seed evidence.

## Verified best designs and stability

| Quantity | Run3 best verified design |
| --- | --- |
| Round / producing checkpoint stage | {best['round']} / {best['checkpoint_round']} |
| ITM ROC | {best['itm_roc']:.9f} m |
| ETM ROC | {best['etm_roc']:.9f} m |
| Nominal Finesse power | {best['nominal_power']:.12f} W |
| Nominal predicted power | {best['predicted_nominal_power']:.12f} W |
| Verified full cost | {best['true_total_cost']:.12f} |
| Original predicted full cost | {best['predicted_total_cost']:.12f} |
| All-five G range | {best['g_min_five']:.9f}–{best['g_max_five']:.9f} |

All **200 run3 feedback geometries** pass the strict rule, and their saved powers, exact ROC steps, and
fixed q match the original records. No post-hoc zero-power oracle is used to establish that agreement.
Run1 and run2 also happened to choose all-five-stable geometries in all forty saved rounds.
Thus this comparison does not demonstrate an observed reduction in unstable selected candidates.

Retain **run1, round1**, ITM **−2572.854884122 m**, ETM **2647.875023767 m**,
with verified full cost **{online[0]['best_true_full_cost']:.12f}**. Its all-five G range is approximately
**0.278258–0.283760**; the new gate does not rule it out.

Run3's final checkpoint replays that run1 best with predicted cost
**{number(old_best_replay['predicted_full_cost'])}**, and its own round14 best with predicted cost
**{number(new_best_replay['predicted_full_cost'])}**. Neither changes the verified ranking.
The own-best replay includes fitting exposure; the cross-run design is label-unseen but adaptively chosen.

![Chosen geometry trajectories](outputs/stencil_run3_trajectory/online_geometry.png)

## Response direction, magnitude, and nominal power

{shape_table}

All 160 original true responses in each trajectory are negative. A predictor that always chooses a
negative sign would score 100% here, so sign accuracy alone is a weak diagnostic. At the older 0.1 W
significance threshold no online response qualifies. The 0.0001 W threshold resolves all 160 responses.

Run3's lower online response MAE does not establish broadly correct response physics: it is only
**{new['delta_mae_divided_by_zero_response_mae']:.4f}×** the zero-response baseline, and its signs are
less accurate than run2's. The nominal prediction error rises from run2's
**{online[1]['nominal_power_mae']:.3f} W** to **{new['nominal_power_mae']:.3f} W**.
Actual nominal powers remain near 282.09411 W across the run3 trajectory.

Run3's first ten versus last ten rounds show response MAE falling from
**{1000 * new['segments']['rounds_1_10']['delta_mae']:.3f} to {1000 * new['segments']['rounds_31_40']['delta_mae']:.3f} mW**,
while nominal MAE rises from **{new['segments']['rounds_1_10']['nominal_power_mae']:.3f} to
{new['segments']['rounds_31_40']['nominal_power_mae']:.3f} W**. The original predicted full cost is optimistic
in **31/40 rounds**; the median true/predicted ratio is **{new['median_true_to_predicted_cost_ratio']:.4f}**.
These trends show a response/nominal tradeoff on changing designs, not an isolated causal measurement.
The objective uses absolute response magnitudes; good magnitude cost can coexist with incorrect signs.

![Original online signed responses](outputs/stencil_run3_trajectory/online_responses.png)

## Same fifteen stable validation designs

All six checkpoints below predict the same 75 rows and sixty signed responses. These designs were
excluded from weight fitting, but repeatedly used for checkpoint selection; they are a selection holdout,
not an untouched final test. Run3 excludes five additional original validation groups from selection.
The other models' metrics below use the same fifteen-design stable subset for a fair comparison.

{validation_table}

The shared zero-response MAE is **0.039696965 W**. Run3 base response MAE is slightly better than run2
base, but nominal-power error is substantially larger. After feedback, run3's response MAE grows to
**0.160710905 W**, versus run2 final's **0.105759940 W**, and is **4.0484×** the flat-response baseline.
Its full-cost MAE also increases. Removing unstable groups has not solved valid-domain response fitting.

The excluded five validation groups are reported separately as out-of-domain extrapolation. Raw NN
outputs can be inspected there, but run3 production rejects the groups and makes no power prediction.
NaN exclusion sentinels and infinite costs are not counted as accurate zero-power predictions.

![Common validation metrics](outputs/stencil_run3_checkpoints/shared_validation_metrics.png)

## Same-design feedback comparisons and online updating

{shared_table}

Compare models within each labeled cohort. Final own-feedback entries include fitting exposure through
replay. Cross-run feedback labels have not been fitted by that checkpoint, but remain adaptive and spatially
correlated. Run3 fits its own region better than run2 on response error, while shared validation and earlier
feedback regions expose transfer limitations. These are not interchangeable generalization claims.

{evolution_table}

For run3, immediate updates improve nominal error on
**{evolution['stencil3']['improved_count']['nominal_power_mae']}/40** designs, response error on
**{evolution['stencil3']['improved_count']['delta_mae']}/40**, and cost error on
**{evolution['stencil3']['improved_count']['full_cost_mae']}/40**.
Average response MAE improves slightly immediately after the update, but final exposed replay reaches
**{1000 * float(own_replay['delta_mae']):.3f} mW**, worse than the original online average and
**{float(own_replay['delta_to_zero_ratio']):.3f}×** its zero-response baseline. Later updates do not consistently
retain earlier local response accuracy.

![Checkpoint and feedback evolution](outputs/stencil_run3_checkpoints/checkpoint_and_feedback_evolution.png)

![Run3 best round: original and final signed responses](outputs/stencil_run3_notebook/selected_round_{best['round']}_responses.png)

## Checkpoint selection and loss balance

The loss remains nominal supervision plus ten times scaled signed-response loss. Checkpoint selection
uses that same joint score on the eligible validation groups. The audits independently recompute the
selected weights' nominal and response components; maximum score residual across run3 is
**{checkpoints['controls']['stencil3']['max_selection_score_absolute_residual']:.3g}**.

{selected_table}

Run3's base model selects epoch **260**, rather than the diagnostic all-row power minimum at **365**.
The response term contributes about **48.87%** of that selected score. Run2's selected base epoch is 25.
Run1 has a different effective response scale, and run3 has a different validation population; the raw
joint scores cannot be ranked as if they were the same accuracy metric. These loss-value shares do not
measure gradient shares. Selected checkpoints and recorded histories cannot replay unsaved alternative
epoch weights or establish a counterfactual full PSO trajectory.

![Recorded base histories](outputs/stencil_run3_notebook/base_training_histories.png)

## The existing 50×50 Finesse grid

The cached grid has 2,500 completed points, 1,997 finite costs and 503 infinite costs.
The strict all-five mask keeps **{domain['eligible_count']} points**, all with finite cached cost, and removes
**{domain['geometry_excluded_count']}**. Of those excluded points, **51 have finite cached costs and a stable
nominal geometry but an unstable partner**. This is an intended consequence of requiring every partner
to be stable; the earlier objective could assign those points a finite cost.
All **{domain['eligible_core_true_cost_below_0_003_count']} points with true cost below 0.003** remain eligible.

All six models are evaluated on this same permitted domain, using **full native beam tracing plus NN
inference at every eligible point**, not an analytic-only approximation. There are no native trace rejections
inside that domain. Network-invalid costs are counted separately from geometric exclusions.
All checked adapter costs agree; no new Finesse power solves or production cost-log writes occur.

{grid_table}

Core means true cost below 0.003. Means include only jointly finite comparisons; the six invalid costs
from run1 final are reported explicitly. Every run2/run3 comparison uses all 1,946 common points.
The grid summary also supplies an exact six-model complete-case denominator of 1,940 points; the
run3-versus-run2 mean-error trend remains the same there.
Run3 improves mean cost error and core mean error versus run2. However, run3 final median absolute
relative error is **353.48%**, versus **308.01%** for run2 final. Mean-error improvements are not evidence
that the most promising designs are ranked correctly; errors are still large relative to useful costs.

![Stable domain and excluded partners](outputs/stencil_run3_grid/stability_domain.png)

![Run3 predicted costs and errors against the cache](outputs/stencil_run3_grid/overview.png)

{minima_table}

**Cached best** means the point with the smallest already-simulated Finesse cost on this discrete grid.
It remains eligible: ITM **{cached_best['itm_roc']:.6f} m**, ETM **{cached_best['etm_roc']:.6f} m**,
cost **{cached_best['cached_finesse_cost']:.12f}**. It is not a continuous global optimum.
Run3's best online verified cost is **{derived['run3_best_gap_above_eligible_cached_best_percent']:.3f}% above** this sampled minimum.

**Predicted grid best** minimizes a checkpoint's NN cost. Run3 final chooses a point ranked **248th** by
cached true cost, **5.817% above** the sampled optimum; run2 final chooses true rank **55**, **1.109% above**.
At the actual cached best, run3 final predicts cost **0.012695827**, versus true **0.002462142**.
The optimum remains permitted but is poorly calibrated by the final model.
**Online best** instead ranks the forty actual Finesse-verified PSO designs, which need not coincide with grid points.

The grid cache stores total costs, not five powers or signed ΔP, so response MAE and a labeled zero-response
baseline cannot be recovered from it. A separate diagnostic sets predicted responses to zero while retaining
each model's predicted nominal power. It is a cost-only ablation, not the true-label zero-response MAE used
elsewhere. Grid metrics retain that distinction. The reused cache records detector, objective and step but
lacks a complete optical-model/source hash; spatial independence from fitting locations is not asserted.

## Recommendation

1. **Keep run1's best Finesse-verified online design as the incumbent.** It satisfies all-five stability,
   and neither run2 nor run3 improves its verified cost on this schedule.
2. **Keep the all-five gate if stability of every perturbed geometry is a requirement.** Its purpose is
   to enforce that domain. Run3 does not establish that removing unstable groups improves the surrogate.
   Treat stable-only training as an experimental policy with mixed results, rather than an accuracy fix.
3. **Before another feature or loss change, isolate the training-domain effect.** A controlled comparison
   can use the same all-five search gate in both arms, with original mixed-domain training versus stable-only
   training, and the **same fifteen stable validation designs for checkpoint selection in both arms**.
   Match run2 preprocessing, loss, update budget, and prespecified seed schedules. This keeps selection
   membership fixed while changing which groups update the weights. Holdout accuracy and verified search
   cost should both be reported. Additional shared seeds would test repeatability.
4. **If moving to beam-trace features, test them as NN inputs in a separate ablation.** Nominal beam size
   and g values can supply inexpensive geometry information while the NN still predicts the five powers/
   responses. Compare on the same stable selection cohort and reserve new labeled designs for a final test.
   The current evidence does not identify whether features, response scaling, replay weighting, or optimizer
   behavior is the dominant remaining limitation; changing all of them together would obscure that question.

No next run or production settings were changed as part of this analysis.

## Reproduce and inspect

All original model, data, and trajectory artifacts remain unchanged. Audits use restricted numeric/graph
artifact readers and safe weights-only checkpoint loading, and record source hashes before and after.
The final preservation check verifies all 381 existing stencil run1/run2/run3 artifacts; all 93 diagnostics
regression tests pass, and all eight notebook code cells execute without errors.

- [Trajectory and integrity summary](outputs/stencil_run3_trajectory/summary.json)
- [Run3 frozen controls](outputs/stencil_run3_trajectory/controls.json)
- [Original online rounds](outputs/stencil_run3_trajectory/online_rounds.csv)
- [Checkpoint and cohort summary](outputs/stencil_run3_checkpoints/summary.json)
- [All 123 checkpoint checks](outputs/stencil_run3_checkpoints/checkpoint_audit.csv)
- [Initial whole-group eligibility](outputs/stencil_run3_checkpoints/initial_eligibility.csv)
- [Same-cohort metrics](outputs/stencil_run3_checkpoints/cohort_metrics.csv)
- [Per-update metrics](outputs/stencil_run3_checkpoints/feedback_pre_post.csv)
- [Later-feedback transfer](outputs/stencil_run3_checkpoints/feedback_transfer.csv)
- [Grid summary and provenance](outputs/stencil_run3_grid/summary.json)
- [Common-domain grid metrics](outputs/stencil_run3_grid/metrics.csv)
- [NN grid minima](outputs/stencil_run3_grid/minima.csv)
- [Native adapter checks](outputs/stencil_run3_grid/native_adapter_spotchecks.csv)
- [Derived interpretation metrics](outputs/stencil_run3_report/interpretation_metrics.json)
- [Final validation and preservation checks](outputs/stencil_run3_report/validation.json)

Choose new output directories when repeating the audits. The notebook and report builders read the canonical
folders above; repeat outputs do not silently replace their evidence.

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_stability_run_audit --output analysis/surrogate_diagnostics/outputs/stencil_run3_trajectory_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_stability_checkpoint_audit --output analysis/surrogate_diagnostics/outputs/stencil_run3_checkpoints_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_stability_grid_audit --output analysis/surrogate_diagnostics/outputs/stencil_run3_grid_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_stencil_run3_notebook.py --execute
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_stencil_run3_report
```

The HTML embeds figures and linked CSV/JSON evidence for sharing. Previous findings:
[stencil run1](STENCIL_RUN1_FINDINGS.html), [stencil run2](STENCIL_RUN2_FINDINGS.html).
"""
    source = HERE / 'STENCIL_RUN3_FINDINGS.md'
    source.write_text(text)
    render(source, source.with_suffix('.html'))
    return source


if __name__ == '__main__':
    print(build_report())
