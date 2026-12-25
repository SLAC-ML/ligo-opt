"""Build run5 findings from saved diagnostics; never train or simulate optics."""

import csv
import json
from collections import defaultdict
from pathlib import Path

from .build_run4_report import read_csv, read_json, metric_row
from .render_findings import render


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / 'outputs'


def number(value):
    return '—' if value is None or value == '' else f'{float(value):.6g}'


def change(new, old):
    percent = 100 * (new / old - 1)
    return f'{abs(percent):.1f}% {"higher" if percent > 0 else "lower" if percent < 0 else "unchanged"}'


def main():
    comparison_dir = OUTPUTS / 'run5_comparison'
    comparison = read_json(comparison_dir / 'comparison.json')
    audit = read_json(OUTPUTS / 'run5_audit/audit.json')
    feature = read_json(OUTPUTS / 'run5_selected_feature_audit/audit.json')
    training = read_json(OUTPUTS / 'run5_training_audit/training_audit.json')
    selection = read_json(OUTPUTS / 'run5_selection_audit/selection_audit.json')
    checkpoints = selection['checkpoints']
    run5_checkpoints = [row for row in checkpoints if int(row['run']) == 5]
    changed = [row for row in run5_checkpoints if int(row['round']) > 0
               and row['power_best_epoch'] != row['nominal_delta_best_epoch']]
    tradeoffs = read_csv(OUTPUTS / 'run5_selection_audit/changed_winners.csv')
    nominal_better = sum(float(row['nominal_delta_choice_validation_nominal_loss'])
                         < float(row['power_choice_validation_nominal_loss']) for row in tradeoffs)
    delta_loss_better = sum(float(row['nominal_delta_choice_validation_delta_loss'])
                            < float(row['power_choice_validation_delta_loss']) for row in tradeoffs)
    delta_mae_better = sum(float(row['nominal_delta_choice_delta_mae'])
                           < float(row['power_choice_delta_mae']) for row in tradeoffs)
    base = training['base_training']
    old = comparison['own_initial']['run4_base_on_initial']['validation_valid_fixed_q']
    new = comparison['own_initial']['run5_base_on_initial']['validation_valid_fixed_q']
    same = comparison['same_geometry']
    old_online, new_online = comparison['online']['run4'], comparison['online']['run5']
    new_base = same['run5_base_on_run5_feedback']['feedback']
    old_final = same['run4_round40_on_run5_feedback']['feedback']
    new_final = same['run5_round40_on_run5_feedback']['feedback']
    selected_base = base['run5']['best_validation_scores']
    delta_share = selected_base['validation_delta_loss'] / base['run5']['best_selection_score']

    initial_table = '\n'.join(metric_row(label, stats)
                              for label, stats in (('Run 4 base', old), ('Run 5 base', new)))
    feedback_table = '\n'.join(metric_row(label, same[key]['feedback']) for label, key in (
        ('Run 4 base', 'run4_base_on_run5_feedback'),
        ('Run 5 base', 'run5_base_on_run5_feedback'),
        ('Run 4 round 40', 'run4_round40_on_run5_feedback'),
        ('Run 5 round 40 (replay)', 'run5_round40_on_run5_feedback'),
    ))
    base_table = '\n'.join(
        f"| Run {run} | {base[f'run{run}']['checkpoint_selection']} | "
        f"{base[f'run{run}']['best_epoch']} | {number(base[f'run{run}']['best_validation_loss'])} | "
        f"{number(base[f'run{run}'].get('best_selection_score'))} |" for run in (4, 5)
    )
    changed_table = '\n'.join(
        f"| {row['round']} | {row['power_best_epoch']} | {row['nominal_delta_best_epoch']} | "
        f"{row['best_epoch']} | {number(row['selected_validation_power_loss'])} | "
        f"{number(row['selected_validation_nominal_delta_loss'])} |" for row in changed
    ) or '| None | — | — | — | — | — |'
    online_table = '\n'.join(
        f"| Run {run} | {number(stats['best_true_full_cost'])} (round {stats['best_true_full_cost_round']}) | "
        f"{number(stats['true_full_cost_mean'])} | {number(stats['last_true_full_cost'])} | "
        f"{number(stats['nominal_power_mae'])} | {number(stats['delta_mae'])} | "
        f"{stats['sign_correct']}/{stats['sign_count']} |"
        for run, stats in ((4, old_online), (5, new_online))
    )
    baseline_rows = []
    for label, stats in (
        ('Run 4 base / valid initial validation', old),
        ('Run 5 base / valid initial validation', new),
        ('Run 5 base / run5 feedback', new_base),
        ('Run 4 final / run5 feedback', old_final),
        ('Run 5 final / run5 feedback replay', new_final),
        ('Run 5 original online', new_online),
    ):
        baseline_rows.append({
            'evaluation': label, 'response_count': stats['count'],
            'model_delta_mae_w': stats['delta_mae'],
            'zero_response_delta_mae_w': stats['true_mean_abs_delta'],
            'predicted_mean_abs_delta_w': stats['predicted_mean_abs_delta'],
            'note': 'Zero-response baseline predicts delta=0, without predicting nominal power.',
        })
    with (comparison_dir / 'response_baselines.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(baseline_rows[0]))
        writer.writeheader()
        writer.writerows(baseline_rows)
    baseline_table = '\n'.join(
        f"| {row['evaluation']} | {number(row['model_delta_mae_w'])} | "
        f"{number(row['zero_response_delta_mae_w'])} |" for row in baseline_rows
    )

    replay_rows = read_csv(comparison_dir / 'run5_round40_on_run5_feedback/predictions.csv')
    shape = {}
    for mirror in ('ITM', 'ETM'):
        pairs = defaultdict(list)
        for row in replay_rows:
            if row['direction'].startswith(mirror):
                pairs[row['group_id']].append(row)
        shape[mirror] = {
            'groups': len(pairs),
            'true_both_decrease': sum(all(float(r['delta_power']) < 0 for r in pair) for pair in pairs.values()),
            'predicted_both_decrease': sum(all(float(r['predicted_delta_power']) < 0 for r in pair) for pair in pairs.values()),
        }
    (comparison_dir / 'final_response_shape.json').write_text(json.dumps({
        'checkpoint': 'run5_round40', 'split': 'feedback_replay', 'mirrors': shape,
    }, indent=2) + '\n')
    r40 = [row for row in replay_rows if row['group_id'] == 'round:40:0']
    example = '\n'.join(
        f"| {row['direction']} | {number(row['power'])} | {number(row['predicted_power'])} | "
        f"{number(row['delta_power'])} | {number(row['predicted_delta_power'])} |" for row in r40
    )
    replay_costs = read_json(comparison_dir / 'run5_round40_on_run5_feedback/costs.json')['feedback']
    r40_cost = next(row for row in replay_costs if row['group_id'] == 'round:40:0')
    details = training['feedback_updates']['details']
    pre_nominal = sum(abs(row['pre']['predicted_powers'][0] - row['true_powers'][0]) for row in details) / len(details)
    post_nominal = sum(abs(row['post']['predicted_powers'][0] - row['true_powers'][0]) for row in details) / len(details)
    pre_delta = sum(row['pre']['metrics']['delta_mae'] for row in details) / len(details)
    post_delta = sum(row['post']['metrics']['delta_mae'] for row in details) / len(details)

    fit_rows, retained = [], []
    for folder, label in (('run5_five_groups_fresh', 'Fresh / local scaling'),
                          ('run5_five_groups_warm', 'Round 40 / original scaling')):
        for row in read_csv(OUTPUTS / folder / 'summary.csv'):
            fit_rows.append(f"| {label} | {row['variant']} | {row['best_epoch']} | "
                            f"{number(row['power_mae'])} | {number(row['delta_mae'])} |")
            if int(row['best_epoch']) == 0:
                retained.append(row)
    transfers, transfer_metrics = [], {}
    for folder, label in (('run5_transfer_center_focused', 'Fresh row-power'),
                          ('run5_transfer_paired', 'Fresh paired')):
        stats = read_json(OUTPUTS / folder / 'metrics.json')['splits']['transfer']
        transfer_metrics[folder] = stats
        transfers.append(f"| {label} | {number(stats['power_mae'])} | {number(stats['power_max_abs_error'])} | "
                         f"{number(stats['delta_mae'])} | {number(stats['delta_max_abs_error'])} |")
    transfer_predictions = read_csv(OUTPUTS / 'run5_transfer_paired/predictions.csv')
    transfer_deltas = [abs(float(row['delta_power'])) for row in transfer_predictions
                       if row['direction'] != 'nominal']
    transfer_zero_mae = sum(transfer_deltas) / len(transfer_deltas)
    paired_transfer = transfer_metrics['run5_transfer_paired']
    with (comparison_dir / 'local_transfer_baseline.csv').open('w', newline='') as stream:
        baseline = {
            'prediction_source': 'outputs/run5_transfer_paired/predictions.csv',
            'response_count': len(transfer_deltas),
            'paired_delta_mae_w': paired_transfer['delta_mae'],
            'zero_response_delta_mae_w': transfer_zero_mae,
        }
        writer = csv.DictWriter(stream, fieldnames=list(baseline))
        writer.writeheader()
        writer.writerow(baseline)
    original_rounds = read_csv(comparison_dir / 'online_rounds.csv')
    run5_rounds = [row for row in original_rounds if int(row['run']) == 5]
    best_round = min(run5_rounds, key=lambda row: float(row['true_total_cost']))
    last_round = run5_rounds[-1]
    equality = selection['base_equivalence']

    report = f"""# Run 5 surrogate diagnostics

Run 5 tests checkpoint selection while keeping run 4's training objective and
initial data fixed. **It does not improve the saved PSO outcome:** best verified
full cost is **{number(new_online['best_true_full_cost'])}**, {change(new_online['best_true_full_cost'], old_online['best_true_full_cost'])}
than run 4, and mean verified cost is **{number(new_online['true_full_cost_mean'])}**,
{change(new_online['true_full_cost_mean'], old_online['true_full_cost_mean'])}.
Both rules select the same base epoch, **{base['run5']['best_epoch']}**. The rules choose
different epochs in **{len(changed)}/40** run 5 fine-tuning updates.
These findings do not show that the new selection rule improves optimization.
One pair of adaptive, stochastic search trajectories also cannot establish that
the rule caused the worse costs.

This report uses saved Finesse labels, production checkpoints, original online
evaluations, and separately saved local fitting diagnostics. Refreshing this
report or the notebook performs no training or optical power solves.

## What changed, and what stayed fixed

Run 5 selects base and fine-tuned checkpoints with **validation nominal-power
loss plus signed-difference loss** (`nominal_delta_loss`). Run 4 selected using
power loss averaged over all validation samples (`all_row_power_loss`).
Training remains `nominal_delta`: the NN predicts power from ITM ROC, ETM ROC,
Re(q), and Im(q). It directly supervises nominal power and uses the four
perturbed power labels to calculate signed differences relative to nominal.
The loss penalizes errors between the NN and Finesse differences.

Both runs use the same copied initial HDF5 data, 80 training / 20 validation
designs, normalization, architecture, seed 9302, 1,000 base epochs, 20 feedback
epochs, and newest-feedback weight 100. The fixed training-derived difference
scale remains **{number(base['run5']['delta_scale_w'])} W**, with delta weight 1.
The data hash, parsed tensors, split, scale, and recorded settings are checked
in the [selection audit](outputs/run5_selection_audit/selection_audit.json).
Source manifests record dirty working trees. No matched PSO random seed/state
is recorded, so identical initial data does not imply identical searches.

The full data audit has **{audit['groups']} groups / {audit['rows']} samples**:
500 initial and 200 feedback samples, {audit['valid_fixed_q_groups']} valid fixed-q groups,
and {audit['zero_output_rows']} zero-power samples. Initial data retains the same
78 valid and 22 invalid groups; all 40 feedback groups are valid. There are
{audit['center_rows']} samples in the saved 282.09 ± 0.01 W center band. Zero labels alone
do not identify instability versus a solver failure.
All {feature['inference_check']['rows']} selected feature checks pass the saved
`rtol=2e-4, atol=0.05` tolerances; these checks use beam tracing, not optical power solves.

Evidence: [full data audit](outputs/run5_audit/audit.json),
[feature reconstruction](outputs/run5_selected_feature_audit/audit.json),
[training audit](outputs/run5_training_audit/training_audit.json).

## Did checkpoint selection actually change the saved models?

The base checkpoints select the same epoch and produce identical predictions.
The independent checkpoint audit records exact state-dictionary equality as
**{equality['state_dict_exact_match']}**. Changing the selection formula did not
produce a different starting surrogate for PSO.

| Base checkpoint | Selection rule | Saved epoch | All-row power loss at saved epoch | Selection score |
| --- | --- | ---: | ---: | ---: |
{base_table}

For run 5 at epoch {base['run5']['best_epoch']}, the joint score is
**{number(selected_base['validation_nominal_loss'])} nominal loss +
{number(selected_base['validation_delta_loss'])} difference loss =
{number(selected_base['validation_nominal_delta_loss'])}**. The difference term contributes
about {100 * delta_share:.2f}% of that score. The two rules have different formulas;
their raw score sizes should not be used to rank the rules.

All **41** run 5 saved checkpoints are checked against the recorded selection
score and rule-specific minima. The fine-tuning updates where the two rules
would choose different epochs along run 5's realized training trajectory are:

| Round | Power-rule best epoch | Joint-rule best epoch | Actually saved epoch | Power loss at saved epoch | Joint score at saved epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
{changed_table}

These are counterfactual choices among the monitored epochs of the same update,
not a second complete run of the old policy. If a different checkpoint had been
used, later training and PSO geometries could also differ.
[All checkpoint-selection records](outputs/run5_selection_audit/checkpoints.csv).

Among the {len(changed)} updates with different winners, the new choice reduces nominal-power
loss in **{nominal_better}/{len(changed)}**, difference loss in **{delta_loss_better}/{len(changed)}**,
and difference MAE in only **{delta_mae_better}/{len(changed)}**. The combined score therefore often
changes selection through its nominal term, without guaranteeing a better response.
[Changed-epoch metric tradeoffs](outputs/run5_selection_audit/changed_winners.csv).

**Reading the logs:** `validation_loss` and `best_validation_loss` retain their
all-row power-loss meaning. Actual selection uses `selection_score`,
`best_selection_score`, and the saved `best_epoch`. Marking run 5's checkpoint
by the minimum historical `validation_loss` can therefore mark the wrong epoch.

## Matched initial validation is unchanged

Both base models are evaluated on the same **15 valid fixed-q validation designs**
(75 samples / 60 signed responses). These designs were excluded from weight
updates but used for checkpoint selection, so this is not an independent test.
Both production selectors use all 20 validation designs; the five invalid-q
groups are excluded only from this explicitly identified response-analysis subset.

| Base checkpoint | Power MAE (W) | ΔPower MAE (W) | Perturbation-cost MAE (W/m) | Significant signs correct |
| --- | ---: | ---: | ---: | ---: |
{initial_table}

Only 10 responses in this subset exceed the 0.1 W sign threshold. Its
zero-response baseline has difference MAE **{number(new['true_mean_abs_delta'])} W**, while
the saved base model has **{number(new['delta_mae'])} W**. Selecting by the combined
loss at the original scale has not fixed this initial response problem.

## The actual PSO trajectory performs worse than run 4

The saved full objective is:

`0.5 / nominal_power + 0.5 * sum(abs(ΔPower) / ROC_step)`.

| Run | Best verified cost | Mean verified cost | Last verified cost | Online nominal MAE (W) | Online ΔPower MAE (W) | Significant signs correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{online_table}

Run 5's best saved design occurs at round **{new_online['best_true_full_cost_round']}**,
with nominal power **{number(best_round['nominal_power'])} W** at ITM ROC
**{number(best_round['itm_roc'])} m** / ETM ROC **{number(best_round['etm_roc'])} m**.
Its original predicted cost is {number(best_round['predicted_total_cost'])}, compared
with verified cost {number(best_round['true_total_cost'])}.
At round 40, original online prediction is **{number(last_round['predicted_total_cost'])}**
versus true **{number(last_round['true_total_cost'])}**, a ratio of
**{number(last_round['true_to_predicted_cost_ratio'])}**. Median true/predicted cost ratio
is **{number(new_online['median_true_to_predicted_cost_ratio'])}**, versus
{number(old_online['median_true_to_predicted_cost_ratio'])} in run 4.

The selected ITM range is {number(new_online['itm_range_m'][0])} to
{number(new_online['itm_range_m'][1])} m and ETM range is
{number(new_online['etm_range_m'][0])} to {number(new_online['etm_range_m'][1])} m.
The first PSO geometries already differ between runs, before any feedback update,
despite the identical base surrogate. Comparisons of these online averages measure
the actual selected trajectories, not controlled same-point model accuracy.
All online costs were reconstructed from original powers, exact ROC steps, and
weights and checked against saved values.

![Original online costs and nominal powers](outputs/run5_comparison/online_cost_and_power.png)

Each plot column has its own y-axis range.
[All original online selections](outputs/run5_comparison/online_rounds.csv).

## Compare checkpoints on identical run 5 feedback geometries

The following table evaluates all models on the same 40 saved run 5 designs.
The final run 5 model has trained on these labels; its result is replay fit.
Run 4 models have not trained on the run 5 feedback labels, but the designs remain
adaptively selected by the run 5 search. These are not independent test designs.

| Checkpoint | Power MAE (W) | ΔPower MAE (W) | Perturbation-cost MAE (W/m) | Significant signs correct |
| --- | ---: | ---: | ---: | ---: |
{feedback_table}

On these identical geometries, final run 5 power MAE is {change(new_final['power_mae'], old_final['power_mae'])}
than final run 4, while difference MAE is {change(new_final['delta_mae'], old_final['delta_mae'])}.
Thus nominal/absolute-power improvements do not translate into a clear signed-response
advantage. The models also trained on different feedback histories, so this table
does not isolate checkpoint selection as the cause of their differences.

| Evaluation | Model ΔPower MAE (W) | Zero-response ΔPower MAE (W) |
| --- | ---: | ---: |
{baseline_table}

The baseline predicts zero change; it does not predict nominal power. Run 5's
online difference MAE is close to this baseline. The final replay does better
than the zero-response baseline on its feedback cohort, but substantial response
and cost errors remain. [Response baseline records](outputs/run5_comparison/response_baselines.csv).

For final run 5 replay, significant ETM+ signs are correct in
**{new_final['by_direction']['ETM_plus']['sign_correct']}/{new_final['by_direction']['ETM_plus']['sign_count']}** cases,
and ETM− signs in **{new_final['by_direction']['ETM_minus']['sign_correct']}/{new_final['by_direction']['ETM_minus']['sign_count']}**.
Neither ITM direction has significant true changes in this feedback cohort.
Finesse decreases in both ETM directions in **{shape['ETM']['true_both_decrease']}/40** designs;
the final model predicts **{shape['ETM']['predicted_both_decrease']}/40** such pairs.
[Final replay response shape](outputs/run5_comparison/final_response_shape.json).

At round 40, final-checkpoint replay gives:

| Direction | Finesse power (W) | Final MLP power (W) | Finesse ΔPower (W) | Final MLP ΔPower (W) |
| --- | ---: | ---: | ---: | ---: |
{example}

The true perturbation cost is **{number(r40_cost['true_perturbation_cost'])} W/m**;
final replay predicts **{number(r40_cost['predicted_perturbation_cost'])} W/m**.
Original round-40 online predictions used checkpoint 39 and remain separate
from final-checkpoint replay through checkpoint 40.

Across matching before/after feedback updates, nominal-power MAE changes
**{number(pre_nominal)} → {number(post_nominal)} W**, and difference MAE changes
**{number(pre_delta)} → {number(post_delta)} W**. Original online inputs and reconstructed
float32 saved features can give slightly different tiny differences and signs.
[Per-update feedback records](outputs/run5_training_audit/feedback_updates.csv),
[full checkpoint comparison](outputs/run5_comparison/comparison.json).

## Same local fitting and transfer diagnostics as run 4

The controlled fits use rounds 1, 10, 20, 30, and 40: 25 samples, seed 9302,
and up to 2,000 epochs. Within each initialization, variants share starting
weights, scaling, and optimizer settings. Fresh fits use local normalization;
warm fits start from the final production checkpoint and retain its normalization.
The diagnostic `paired` loss is **row log-power plus signed-difference loss**,
which differs from production `nominal_delta`. Its checkpoint selection uses
training power MAE / power RMS plus difference MAE / floored difference RMS.
The local difference scale is 1 W, compared with production's 8.9252 W.
These experiments measure local fitting, not a replacement for the global surrogate.

| Initialization / scaling | Diagnostic loss | Selected epoch | Power MAE (W) | ΔPower MAE (W) |
| --- | --- | ---: | ---: | ---: |
{chr(10).join(fit_rows)}

**{len(retained)} of these six diagnostic variants select epoch 0.** Those entries
retain their initial model and do not show successful row-power training. A nearly
flat, low-power model can score well on differences despite poor absolute power.
Both metrics and the selected epoch must be considered together.

The two fresh checkpoints are evaluated without retraining on the remaining
35 saved feedback groups (175 samples):

| Fresh diagnostic checkpoint | Power MAE (W) | Max power error (W) | ΔPower MAE (W) | Max ΔPower error (W) |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(transfers)}

The zero-response difference MAE on these same transfer groups is
**{number(transfer_zero_mae)} W**. The paired checkpoint's
**{number(paired_transfer['delta_mae'])} W** is only
**{change(paired_transfer['delta_mae'], transfer_zero_mae)}**.
[Local transfer baseline](outputs/run5_comparison/local_transfer_baseline.csv).

These groups were excluded from the fresh tiny-fit stage but remain correlated
with the saved PSO collection policy. Warm models already saw feedback during
production training. Neither local fitting nor nearby transfer establishes
independent coverage of the full search domain.
Run 4 and run 5 local fits use different saved designs, so comparing their local
fit averages directly would also mix loss behavior with changes in geometries.

Evidence: [fresh fits](outputs/run5_five_groups_fresh/summary.csv),
[warm fits](outputs/run5_five_groups_warm/summary.csv),
[row-power transfer](outputs/run5_transfer_center_focused/metrics.json),
[paired transfer](outputs/run5_transfer_paired/metrics.json).

## Interpretation and next experiment

The new rule was applied and audited, but the base model is unchanged and the
saved full run does not demonstrate an optimization benefit. The small difference
contribution to the selected base score and persistent response errors make
**difference scaling or weighting** a reasonable next variable to test separately.
Keep the checkpoint rule, initial data/split, normalization, and budgets fixed;
compare a small set of prespecified fixed scales or weights, and retain both
nominal-power and signed-response criteria. Changing the scale and weight together
would make their effects harder to distinguish.

Use common saved geometries and an untouched set of whole designs for model
evaluation, with zero-response baselines and significant-sign counts. For another
full PSO comparison, record and match the search random seeds or initial swarms
across policies and repeat enough trajectories to separate search variation from
the policy change. These controls were not present in this single run pair.
Continue tracking the best Finesse-verified design alongside the latest round.
"""
    destination = ROOT / 'RUN5_FINDINGS.md'
    destination.write_text(report)
    render(destination, ROOT / 'RUN5_FINDINGS.html')


if __name__ == '__main__':
    main()
