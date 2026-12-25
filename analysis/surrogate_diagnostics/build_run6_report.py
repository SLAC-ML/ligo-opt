"""Build run6 findings from saved diagnostics, without training or optical solves."""

import csv
import json
from collections import defaultdict
from pathlib import Path

from .build_run4_report import metric_row, read_csv, read_json
from .build_run5_report import change, number
from .render_findings import render


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    comparison_dir = OUTPUTS / "run6_comparison"
    comparison = read_json(comparison_dir / "comparison.json")
    audit = read_json(OUTPUTS / "run6_audit/audit.json")
    feature = read_json(OUTPUTS / "run6_selected_feature_audit/audit.json")
    training = read_json(OUTPUTS / "run6_training_audit/training_audit.json")
    selection = read_json(OUTPUTS / "run6_selection_audit/selection_audit.json")
    base = training["base_training"]
    old = comparison["own_initial"]["run5_base_on_initial"]["validation_valid_fixed_q"]
    new = comparison["own_initial"]["run6_base_on_initial"]["validation_valid_fixed_q"]
    online_old, online_new = comparison["online"]["run5"], comparison["online"]["run6"]
    same = comparison["same_geometry"]
    old_final = same["run5_round40_on_run6_feedback"]["feedback"]
    new_base = same["run6_base_on_run6_feedback"]["feedback"]
    new_final = same["run6_round40_on_run6_feedback"]["feedback"]
    checkpoints = [row for row in selection["checkpoints"] if int(row["run"]) == 6]
    changed = [row for row in checkpoints if int(row["round"]) > 0 and row["different_rule_winner"]]
    weighting = selection["weighting_selection_summary"]
    shared = read_csv(comparison_dir / "shared_feedback_cohorts/shared_feedback_cohorts.csv")
    shared_table = "\n".join(
        f"| Run {row['feedback_cohort_run']} | Run {row['run']} {row['checkpoint']} | "
        f"{number(row['power_mae'])} | {number(row['delta_mae'])} | "
        f"{'Yes' if row['own_feedback_replay'] == 'True' else 'No'} |" for row in shared)
    initial_table = "\n".join(metric_row(label, stats) for label, stats in (
        ("Run 5 base, λ = 1", old), ("Run 6 base, λ = 10", new)))
    full_validation_table = "\n".join(
        metric_row(f"Run {run} base / all 20 validation designs",
                   comparison["own_initial"][f"run{run}_base_on_initial"]["validation"])
        for run in (5, 6))
    initial_nominal = {}
    for run in (5, 6):
        initial_nominal[run] = {
            row["group_id"]: row for row in read_csv(
                comparison_dir / f"run{run}_base_on_initial/predictions.csv")
            if row["split"] == "validation_valid_fixed_q" and row["direction"] == "nominal"
        }
    worst_initial = sorted(initial_nominal[6].values(),
                           key=lambda row: abs(float(row["power_error"])), reverse=True)[:2]
    worst_table = "\n".join(
        f"| {row['group_id']} | {number(row['power'])} | "
        f"{number(initial_nominal[5][row['group_id']]['predicted_power'])} | "
        f"{number(row['predicted_power'])} |" for row in worst_initial)
    feedback_table = "\n".join(metric_row(label, same[key]["feedback"]) for label, key in (
        ("Run 5 base", "run5_base_on_run6_feedback"),
        ("Run 6 base", "run6_base_on_run6_feedback"),
        ("Run 5 round 40", "run5_round40_on_run6_feedback"),
        ("Run 6 round 40 (replay)", "run6_round40_on_run6_feedback")))
    base_rows = []
    for run in (5, 6):
        record = base[f"run{run}"]
        scores = record["best_validation_scores"]
        weight = record["loss_config"]["delta_weight"]
        weighted = weight * scores["validation_delta_loss"]
        base_rows.append(
            f"| Run {run} | {weight:g} | {record['best_epoch']} | "
            f"{number(scores['validation_nominal_loss'])} | "
            f"{number(scores['validation_delta_loss'])} | {number(weighted)} | "
            f"{number(record['best_selection_score'])} | "
            f"{100 * weighted / record['best_selection_score']:.2f}% |")
    online_table = "\n".join(
        f"| Run {run} | {number(stats['best_true_full_cost'])} (round {stats['best_true_full_cost_round']}) | "
        f"{number(stats['true_full_cost_mean'])} | {number(stats['last_true_full_cost'])} | "
        f"{number(stats['nominal_power_mae'])} | {number(stats['delta_mae'])} | "
        f"{stats['sign_correct']}/{stats['sign_count']} |"
        for run, stats in ((5, online_old), (6, online_new)))
    baseline_rows = []
    for label, stats in (
        ("Run 5 base / matched valid initial validation", old),
        ("Run 6 base / matched valid initial validation", new),
        ("Run 6 base / run6 feedback", new_base),
        ("Run 5 final / run6 feedback", old_final),
        ("Run 6 final / run6 feedback replay", new_final),
        ("Run 5 original online / own feedback", online_old),
        ("Run 6 original online / own feedback", online_new),
    ):
        baseline_rows.append({
            "evaluation": label, "response_count": stats["count"],
            "model_delta_mae_w": stats["delta_mae"],
            "zero_response_delta_mae_w": stats["true_mean_abs_delta"],
            "predicted_mean_abs_delta_w": stats["predicted_mean_abs_delta"],
            "model_to_zero_response_mae_ratio": stats["delta_mae"] / stats["true_mean_abs_delta"],
            "note": "The zero-response baseline predicts delta=0, without predicting nominal power.",
        })
    write_csv(comparison_dir / "response_baselines.csv", baseline_rows)
    baseline_table = "\n".join(
        f"| {row['evaluation']} | {number(row['model_delta_mae_w'])} | "
        f"{number(row['zero_response_delta_mae_w'])} | "
        f"{number(row['model_to_zero_response_mae_ratio'])} |" for row in baseline_rows)

    replay_rows = read_csv(comparison_dir / "run6_round40_on_run6_feedback/predictions.csv")
    shape = {}
    for mirror in ("ITM", "ETM"):
        pairs = defaultdict(list)
        for row in replay_rows:
            if row["direction"].startswith(mirror):
                pairs[row["group_id"]].append(row)
        shape[mirror] = {
            "groups": len(pairs),
            "true_both_decrease": sum(all(float(r["delta_power"]) < 0 for r in pair) for pair in pairs.values()),
            "predicted_both_decrease": sum(all(float(r["predicted_delta_power"]) < 0 for r in pair) for pair in pairs.values()),
        }
    (comparison_dir / "final_response_shape.json").write_text(json.dumps({
        "checkpoint": "run6_round40", "split": "feedback_replay", "mirrors": shape,
        "note": "Strict signs include changes smaller than the 0.1 W significance threshold.",
    }, indent=2) + "\n")
    example = "\n".join(
        f"| {row['direction']} | {number(row['power'])} | {number(row['predicted_power'])} | "
        f"{number(row['delta_power'])} | {number(row['predicted_delta_power'])} |"
        for row in replay_rows if row["group_id"] == "round:40:0")
    costs = read_json(comparison_dir / "run6_round40_on_run6_feedback/costs.json")["feedback"]
    r40_cost = next(row for row in costs if row["group_id"] == "round:40:0")
    original_rows = read_csv(comparison_dir / "online_rounds.csv")
    run6_rows = [row for row in original_rows if int(row["run"]) == 6]
    best = min(run6_rows, key=lambda row: float(row["true_total_cost"]))
    last = next(row for row in run6_rows if int(row["round"]) == 40)
    outlier = max(run6_rows, key=lambda row: abs(float(row["nominal_power_error"])))
    remaining_nominal_mae = sum(abs(float(row["nominal_power_error"])) for row in run6_rows
                                if row is not outlier) / (len(run6_rows) - 1)
    details = training["feedback_updates"]["details"]
    before_nominal = sum(abs(row["pre"]["predicted_powers"][0] - row["true_powers"][0])
                         for row in details) / len(details)
    after_nominal = sum(abs(row["post"]["predicted_powers"][0] - row["true_powers"][0])
                        for row in details) / len(details)
    before_delta = sum(row["pre"]["metrics"]["delta_mae"] for row in details) / len(details)
    after_delta = sum(row["post"]["metrics"]["delta_mae"] for row in details) / len(details)

    fits, retained = [], []
    for folder, label in (("run6_five_groups_fresh", "Fresh / local normalization"),
                          ("run6_five_groups_warm", "Round 40 / production normalization")):
        for row in read_csv(OUTPUTS / folder / "summary.csv"):
            fits.append(f"| {label} | {row['variant']} | {row['best_epoch']} | "
                        f"{number(row['power_mae'])} | {number(row['delta_mae'])} |")
            if int(row["best_epoch"]) == 0:
                retained.append(row)
    fit_scale = read_json(OUTPUTS / "run6_five_groups_fresh/provenance.json")["delta_scale_w"]
    support = read_json(OUTPUTS / "run6_five_groups_fresh/normalization_support.json")
    transfers, transfer_baselines = [], []
    for folder, label in (("run6_transfer_center_focused", "Fresh center-focused row power"),
                          ("run6_transfer_paired", "Fresh paired (diagnostic λ = 1)")):
        stats = read_json(OUTPUTS / folder / "metrics.json")["splits"]["transfer"]
        transfers.append(f"| {label} | {number(stats['power_mae'])} | {number(stats['power_max_abs_error'])} | "
                         f"{number(stats['delta_mae'])} | {number(stats['delta_max_abs_error'])} |")
        predictions = read_csv(OUTPUTS / folder / "predictions.csv")
        responses = [abs(float(row["delta_power"])) for row in predictions if row["direction"] != "nominal"]
        transfer_baselines.append({
            "prediction_source": f"outputs/{folder}/predictions.csv",
            "response_count": len(responses), "model_delta_mae_w": stats["delta_mae"],
            "zero_response_delta_mae_w": sum(responses) / len(responses),
        })
    write_csv(comparison_dir / "local_transfer_baseline.csv", transfer_baselines)

    report = f"""# Run 6 surrogate diagnostics

Increasing the signed-difference weight from **λ = 1 to λ = 10** coincides with
a much better saved optimization result: best Finesse-verified full cost is
**{number(online_new['best_true_full_cost'])}**, {change(online_new['best_true_full_cost'], online_old['best_true_full_cost'])}
than run 5, and mean verified cost is **{number(online_new['true_full_cost_mean'])}**,
{change(online_new['true_full_cost_mean'], online_old['true_full_cost_mean'])}.
The best design is round **{online_new['best_true_full_cost_round']}**, with
**{number(best['nominal_power'])} W** nominal power.

**This is an optimization success for this trajectory, with mixed surrogate accuracy.**
On the identical valid initial-validation designs, power MAE worsens
**{number(old['power_mae'])} → {number(new['power_mae'])} W**, and signed-difference MAE worsens
**{number(old['delta_mae'])} → {number(new['delta_mae'])} W**.
Run 6's much lower online difference MAE also accompanies much smaller true
responses. A predictor of zero response still beats its online and final-replay
difference MAE. One stochastic run per setting does not establish a repeatable
causal benefit from λ = 10.

This overview reads saved Finesse labels, production checkpoints, original online
evaluations, and separately saved local fitting diagnostics. The notebook and
report refresh perform no training, PSO, or optical power solves.

## The implemented experiment

Both runs use the same power-predicting NN: inputs are ITM ROC, ETM ROC,
Re(q), and Im(q); the output represents log(1 + power). Each complete design
contains nominal, ITM+, ITM−, ETM+, and ETM− samples with q held fixed.
For a complete design, the production objective combines the nominal-power
criterion with λ times the mean of four scaled signed-difference losses:

`L = L_nominal + λ * mean(SmoothL1((ΔP_NN − ΔP_Finesse) / s))`.

Both differences are computed from perturbed power minus the corresponding
nominal power. The direct power criterion is applied to the nominal sample;
partner labels supervise the differences. Run 6 changes **λ from 1 to 10** in
base training, fine-tuning, and joint validation checkpoint selection.
The fixed initial-training scale stays **s = {base['run6']['delta_scale_w']:.12g} W**.
For identical predictions, this multiplies the difference-loss contribution and
its gradient by ten. Optimization changes the predictions too, so the resulting
error is not expected to improve by a fixed factor.

The copied initial data and sample hashes, all parsed input/label tensors,
80/20 design split, seed 9302, normalization, architecture, optimizer budgets,
automatic newest-feedback weight 100, and 40-round PSO settings are checked in
the [checkpoint audit](outputs/run6_selection_audit/selection_audit.json).
The feedback sample weight and the PSO objective weights are separate from λ.
No stable-region training filter or g-factor objective change was introduced.
The metadata records dirty source trees, and there is no matched PSO random
seed/state. Adaptive feedback designs differ between runs.

There are **{audit['groups']} groups / {audit['rows']} samples**: 500 initial and
200 feedback samples, **{audit['valid_fixed_q_groups']} valid fixed-q groups**,
**{audit['zero_output_rows']} zero-power labels**, and {audit['center_rows']} samples in the
282.09 ± 0.01 W center band. The initial data retain 78 valid and 22 invalid-q
groups; all 40 feedback groups have valid fixed q.
All **{feature['inference_check']['rows']} selected feature reconstructions** pass the
saved `rtol=2e-4, atol=0.05` tolerances. These use beam tracing without power solves.
Zero labels alone do not identify a lock/solver failure versus instability.

Evidence: [data audit](outputs/run6_audit/audit.json),
[feature reconstruction](outputs/run6_selected_feature_audit/audit.json),
[normalization controls](outputs/run6_selection_audit/normalization_controls.json),
[training audit](outputs/run6_training_audit/training_audit.json).

## Training and checkpoint selection

Both base runs select epoch **{base['run6']['best_epoch']}**, but the trained model
tensors differ. Equal epoch numbers do not imply equal weights after changing
the objective. All 41 run 6 checkpoints are checked against their saved
selection rule, score, and recorded minima.

| Base checkpoint | λ | Saved epoch | Nominal loss | Raw difference loss | Weighted difference loss | Joint selection score | Difference share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(base_rows)}

The difference share uses **λ × raw difference loss / joint score**.
The raw combined scores above have different definitions at different λ and
should not be used as a common cross-run accuracy metric.
`validation_loss` and `best_validation_loss` still mean all-row power loss.
Actual selection uses `selection_score`, `best_selection_score`, and `best_epoch`.
The notebook plots both the historical power loss and the weighted joint objective.

Within run 6's realized fine-tuning histories, joint selection and all-row power
selection prefer different epochs in **{len(changed)}/40** updates.
[Every saved checkpoint and component](outputs/run6_selection_audit/checkpoints.csv),
[power-rule versus joint-rule choices](outputs/run6_selection_audit/changed_winners.csv).
These local alternative rankings do not recreate an entire run under another
training loss; unchosen weights and their later adaptive searches are unavailable.

More directly, re-ranking run 6's recorded history rows with `nominal + 1 × delta`
or `nominal + 10 × delta` gives **the same winning epoch in all
{weighting['checkpoint_count']} stages**, including base training. Thus the new
λ does not change the winning epoch among these recorded candidates; it changes
the training trajectory that generated the candidates. This does not reconstruct
training with λ = 1, and it cannot inspect unrecorded epoch scores.
[Within-history weight comparison](outputs/run6_selection_audit/weight_rule_minima.csv).

## Matched initial validation worsens

Both base models are evaluated on the same **15 valid fixed-q validation designs**,
75 power samples and 60 signed responses. These whole designs were excluded
from weight updates, but validation was used for checkpoint selection, so this
is not an independent test. Only {new['sign_count']} true responses exceed the 0.1 W sign threshold.

| Base checkpoint | Power MAE (W) | ΔPower MAE (W) | Perturbation-cost MAE (W/m) | Significant signs correct |
| --- | ---: | ---: | ---: | ---: |
{initial_table}

Run 6's valid-design power MAE is **{change(new['power_mae'], old['power_mae'])}**,
and difference MAE is **{change(new['delta_mae'], old['delta_mae'])}**.
The zero-response baseline is **{number(new['true_mean_abs_delta'])} W**,
well below either base model's difference MAE. The {new['sign_correct']}/{new['sign_count']}
sign count is based on a small subset and does not offset the magnitude errors.

The large power MAE includes severe held-out overshoots:

| Valid initial design | Finesse nominal power (W) | Run 5 base prediction (W) | Run 6 base prediction (W) |
| --- | ---: | ---: | ---: |
{worst_table}

The NN has no output cap at the observed power plateau. These predictions
illustrate why a good search outcome does not establish broad absolute-power
calibration. [Initial validation predictions](outputs/run6_comparison/run6_base_on_initial/predictions.csv).

Production selection includes all 20 validation designs, including five invalid-q
groups. Keeping them in the evaluation also gives worse power and difference MAE:

| Full original validation | Power MAE (W) | ΔPower MAE (W) | Perturbation-cost MAE (W/m) | Significant signs correct |
| --- | ---: | ---: | ---: | ---: |
{full_validation_table}

The valid-design subset is reported separately to make its fixed-q responses
physically interpretable; invalid groups were retained in production training and
selection. [Matched metrics](outputs/run6_comparison/comparison.json).

## The saved PSO trajectory finds much better designs

The full saved cost is `0.5 / nominal_power + 0.5 * sum(abs(ΔPower) / ROC_step)`.
Lower is better. Every online cost is reconstructed from the original powers,
exact ROC steps, and objective weights, and checked against the saved value.

| Run | Best verified cost | Mean verified cost | Last verified cost | Online nominal MAE (W) | Online ΔPower MAE (W) | Significant signs correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{online_table}

Run 6's best saved design is **round {best['round']}**, at ITM ROC
**{number(best['itm_roc'])} m** and ETM ROC **{number(best['etm_roc'])} m**.
Its nominal power is **{number(best['nominal_power'])} W**, and verified cost is
**{number(best['true_total_cost'])}**, compared with original predicted cost
{number(best['predicted_total_cost'])}. Keep this Finesse-verified best design
alongside the last-round design; round 40 is not the minimum.

The median true/predicted cost ratio changes from
**{number(online_old['median_true_to_predicted_cost_ratio'])}** in run 5 to
**{number(online_new['median_true_to_predicted_cost_ratio'])}** in run 6.
Run 5 was strongly optimistic on its chosen designs. Run 6's round-40 original
prediction is **{number(last['predicted_total_cost'])}**, versus true
**{number(last['true_total_cost'])}**. A median near one does not imply small errors
at every point or accurate response signs.

Run 6 nominal-power MAE is affected by a large error at round **{outlier['round']}**:
the NN predicts **{number(outlier['predicted_nominal_power'])} W** versus
**{number(outlier['nominal_power'])} W** true power. Excluding that single round gives
nominal MAE **{number(remaining_nominal_mae)} W** across the other 39 rounds;
the headline table retains all rounds. This outlier confirms a remaining
absolute-power failure despite the improved verified designs.

![Original online costs and nominal powers](outputs/run6_comparison/online_cost_and_power.png)

Each plot column has its own y-axis range.
Run 6 explores ETM ROCs {number(online_new['etm_range_m'][0])}–{number(online_new['etm_range_m'][1])} m,
versus {number(online_old['etm_range_m'][0])}–{number(online_old['etm_range_m'][1])} m in run 5.
These trajectory averages compare different selected geometries, not model
errors on a controlled common cohort. [Original online records](outputs/run6_comparison/online_rounds.csv).

## Response errors improve locally, but remain worse than zero response

Online difference MAE changes **{number(online_old['delta_mae'])} → {number(online_new['delta_mae'])} W**,
while the cohort's mean true absolute response changes
**{number(online_old['true_mean_abs_delta'])} → {number(online_new['true_mean_abs_delta'])} W**.
Run 6 visits much flatter true responses, which itself lowers the error of
a near-flat predictor. **None of its 160 true feedback responses exceeds 0.1 W**;
sign accuracy at that threshold is undefined, rather than 0% or 100%.

All four checkpoints below are evaluated on the identical 40 run 6 feedback
designs. Run 6's final checkpoint has trained on them; its score is replay fit.
Run 5's checkpoints did not train on these feedback labels, although the
geometries were adaptively selected by run 6.

| Checkpoint on run 6 feedback | Power MAE (W) | ΔPower MAE (W) | Perturbation-cost MAE (W/m) | Significant signs correct |
| --- | ---: | ---: | ---: | ---: |
{feedback_table}

On identical run 6 geometries, final run 6 difference MAE is
**{change(new_final['delta_mae'], old_final['delta_mae'])}** than final run 5, while its
power MAE is **{change(new_final['power_mae'], old_final['power_mae'])}**.
The different adaptive training histories prevent assigning all final-checkpoint
differences solely to λ. The base-checkpoint comparison removes feedback exposure
as a difference, but still reflects training with different λ.

To check whether that improvement extends beyond run 6's flat-response region,
both runs' base and final checkpoints are also evaluated on **both** saved
feedback cohorts:

| Saved feedback cohort | Checkpoint | Power MAE (W) | ΔPower MAE (W) | Trained on this feedback cohort? |
| --- | --- | ---: | ---: | --- |
{shared_table}

**The accuracy advantage reverses on run 5's designs.** The run 6 base model's
difference MAE there is 0.438636 W versus 0.192803 W for run 5 base, and the
run 6 final model is also worse on that cohort. Comparing base models avoids
the extra advantage that final checkpoints get from seeing their own feedback
labels. These results support a regional tradeoff rather than uniformly better
power or response prediction. Both cohorts remain adaptively selected, so they
do not replace an untouched test set.
[Shared-cohort metrics and provenance](outputs/run6_comparison/shared_feedback_cohorts/shared_feedback_cohorts.json),
[shared-cohort table](outputs/run6_comparison/shared_feedback_cohorts/shared_feedback_cohorts.csv).

| Evaluation | Model ΔPower MAE (W) | Zero-response ΔPower MAE (W) | Model / zero MAE |
| --- | ---: | ---: | ---: |
{baseline_table}

The zero-response baseline predicts `ΔP = 0`; it makes no nominal-power prediction.
On run 6 feedback, it beats both original online predictions and final replay.
The ratio therefore prevents a small error in watts from being mistaken for
learned response accuracy. [Baseline evidence](outputs/run6_comparison/response_baselines.csv).

Strictly negative Finesse responses occur on both ETM sides for
**{shape['ETM']['true_both_decrease']}/40** designs; the final model predicts
**{shape['ETM']['predicted_both_decrease']}/40** such pairs. These counts include tiny
responses below the sign threshold and should not be read as significant-sign
accuracy. [Replay response shape](outputs/run6_comparison/final_response_shape.json).

For round 40, final-checkpoint replay gives:

| Direction | Finesse power (W) | Final NN power (W) | Finesse ΔPower (W) | Final NN ΔPower (W) |
| --- | ---: | ---: | ---: | ---: |
{example}

The true perturbation cost is **{number(r40_cost['true_perturbation_cost'])} W/m**,
versus final replay prediction **{number(r40_cost['predicted_perturbation_cost'])} W/m**.
This replay uses checkpoint 40; the original round-40 online evaluation used
checkpoint 39. Across matching before/after feedback updates, nominal MAE changes
**{number(before_nominal)} → {number(after_nominal)} W**, and difference MAE changes
**{number(before_delta)} → {number(after_delta)} W**. These are fits to each newly
received group, not independent validation. Beam-traced online inputs and saved
float32 features can produce slightly different tiny differences.
[Per-update evidence](outputs/run6_training_audit/feedback_updates.csv).

## Local fitting and remaining-group transfer

As in run 5, the separate local fits use rounds 1, 10, 20, 30, and 40: 25 samples,
seed 9302, and up to 2,000 epochs. All variants share starting weights, scaling,
and optimizer settings within each initialization. Fresh fits use normalization
learned only from the five selected designs. Warm fits start from run 6's final
production checkpoint and retain production normalization.

These are the same diagnostic loss ablations as before: `center_focused`,
`log_smooth_l1`, and `paired`. **Diagnostic paired uses λ = 1 and row log-power
plus signed-difference supervision**, rather than production's nominal-only power
term and λ = 10. Its training-only difference scale is **{number(fit_scale)} W**.
Diagnostic selection uses training power MAE / power RMS plus difference MAE /
floored difference RMS. It is a local reconstruction diagnostic, not an isolated
λ = 1 versus λ = 10 test and not a validation-selected production replacement.

| Initialization / normalization | Diagnostic loss | Selected epoch | Power MAE (W) | ΔPower MAE (W) |
| --- | --- | ---: | ---: | ---: |
{chr(10).join(fits)}

**{len(retained)}/6 variants retain epoch 0.** Those rows retain their initial
model. A nearly flat low-power NN can have a small response error while its
absolute power is wrong. The warm paired fit demonstrates local reconstruction
of these five known groups, with prior production exposure to their labels.

The two fresh checkpoints are evaluated without further training on the other
35 saved feedback groups, 175 samples:

| Fresh diagnostic checkpoint | Power MAE (W) | Max power error (W) | ΔPower MAE (W) | Max ΔPower error (W) |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(transfers)}

**Both fresh local-normalization models fail catastrophically on transfer.**
The very large numbers are finite saved predictions after transforming log-power
back to watts; they are not missing values or plotting placeholders. Fitting
five designs and their narrow feature scales does not constrain the rest of the
saved cohort. The zero-response transfer MAE is only
**{number(transfer_baselines[0]['zero_response_delta_mae_w'])} W**.
The selected training groups occupy a narrow cluster: their largest absolute
normalized feature is {max(support['train_max_abs_normalized']):.3g}, while transfer
reaches **{max(support['transfer_max_abs_normalized']):.3g} local standard deviations**.
This transfer includes substantial spatial extrapolation relative to the tiny
training set. [Normalization and support evidence](outputs/run6_five_groups_fresh/normalization_support.json).
These exploding diagnostic predictions are separate from the production NN's
online and replay results above. They argue against using the locally fitted
model as a global replacement.

Evidence: [fresh local fit](outputs/run6_five_groups_fresh/summary.csv),
[warm local fit](outputs/run6_five_groups_warm/summary.csv),
[fresh row-power transfer](outputs/run6_transfer_center_focused/metrics.json),
[fresh paired transfer](outputs/run6_transfer_paired/metrics.json),
[transfer baseline](outputs/run6_comparison/local_transfer_baseline.csv).
Transfer designs were excluded from diagnostic fitting but remain correlated
with PSO's collection policy. Run 5 and run 6 local fits use different geometries.

## Interpretation and next step

**Keep λ = 10 as a promising optimization setting for confirmation.** Run 6
finds high-power, less perturbation-sensitive designs, including a substantially
better verified best design. It has not established a globally better surrogate:
matched initial-validation magnitude errors worsen, local feedback responses
are still less accurate than a zero-response baseline, and one online prediction
substantially overestimates absolute power.

The most informative next comparison is to repeat λ = 1 and λ = 10 with recorded,
matched PSO seeds or initial swarms, keeping the current scale, data/split,
budgets, and objective fixed. Evaluate both models on shared whole-design
cohorts, including a separate untouched cohort with measurable responses.
Track nominal power, difference magnitude, zero-response baselines, and best
Finesse-verified cost. Repeat search seeds before calling this benefit robust.

For a subsequent loss change, test a smaller prespecified difference scale
separately from λ. The current results do not justify assuming that increasing
weight further must help. Treat removing invalid training groups or adding a
geometric feasibility criterion as its own experiment; combining it immediately
with another weight/scale change would obscure what produced the outcome.
"""
    destination = ROOT / "RUN6_FINDINGS.md"
    destination.write_text(report)
    render(destination, ROOT / "RUN6_FINDINGS.html")


if __name__ == "__main__":
    main()
