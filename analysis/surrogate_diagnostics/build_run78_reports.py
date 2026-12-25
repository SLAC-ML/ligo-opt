"""Build run7/run8 findings from saved audits, without training or optical solves."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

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


def build_report(run, reference):
    folder = OUTPUTS / f"run{run}_comparison"
    comparison = read_json(folder / "comparison.json")
    audit = read_json(OUTPUTS / f"run{run}_audit/audit.json")
    feature = read_json(OUTPUTS / f"run{run}_selected_feature_audit/audit.json")
    training = read_json(OUTPUTS / f"run{run}_training_audit/training_audit.json")
    selection = read_json(OUTPUTS / f"run{run}_selection_audit/selection_audit.json")
    seed_controls = read_json(OUTPUTS / f"run{run}_selection_audit/matched_seed_controls.json")
    manifests = {n: read_json(ROOT.parents[1] / f"MLP/data/run{n}/metadata.json")
                 for n in (reference, run)}
    base = training["base_training"]
    old = comparison["own_initial"][f"run{reference}_base_on_initial"]["validation_valid_fixed_q"]
    new = comparison["own_initial"][f"run{run}_base_on_initial"]["validation_valid_fixed_q"]
    old_online, new_online = (comparison["online"][f"run{n}"] for n in (reference, run))
    old_final = comparison["same_geometry"][f"run{reference}_round40_on_run{run}_feedback"]["feedback"]
    new_base = comparison["same_geometry"][f"run{run}_base_on_run{run}_feedback"]["feedback"]
    new_final = comparison["same_geometry"][f"run{run}_round40_on_run{run}_feedback"]["feedback"]
    shared = read_csv(folder / "shared_feedback_cohorts/shared_feedback_cohorts.csv")
    target_checkpoints = [row for row in selection["checkpoints"] if row["run"] == run]
    changed = [row for row in target_checkpoints if row["round"] > 0 and row["different_rule_winner"]]
    weighting = selection["weighting_selection_summary"]
    target_weight = base[f"run{run}"]["loss_config"]["delta_weight"]
    reference_weight = base[f"run{reference}"]["loss_config"]["delta_weight"]
    initial_table = "\n".join(metric_row(f"Run {n} base, λ = {weight:g}", stats)
                              for n, weight, stats in ((reference, reference_weight, old),
                                                       (run, target_weight, new)))
    full_table = "\n".join(metric_row(f"Run {n} / all validation designs",
                           comparison["own_initial"][f"run{n}_base_on_initial"]["validation"])
                           for n in (reference, run))
    base_table = []
    settings_table = []
    for n in (reference, run):
        record = base[f"run{n}"]
        scores = record["best_validation_scores"]
        weight = record["loss_config"]["delta_weight"]
        weighted = weight * scores["validation_delta_loss"]
        base_table.append(
            f"| Run {n} | {weight:g} | {record['best_epoch']} | "
            f"{number(scores['validation_nominal_loss'])} | {number(scores['validation_delta_loss'])} | "
            f"{number(weighted)} | {number(record['best_selection_score'])} | "
            f"{100 * weighted / record['best_selection_score']:.2f}% |")
        pso = manifests[n]["settings"]["pso"]
        seeds = pso.get("round_seeds")
        settings_table.append(
            f"| Run {n} | {weight:g} | {number(record['delta_scale_w'])} | "
            f"{pso.get('seed', 'Not recorded')} | "
            f"{f'{seeds[0]}–{seeds[-1]}' if seeds else 'Not recorded'} | "
            f"{record['best_epoch']} |")
    shared_table = "\n".join(
        f"| Run {row['feedback_cohort_run']} | Run {row['run']} {row['checkpoint']} | "
        f"{number(row['power_mae'])} | {number(row['delta_mae'])} | "
        f"{row['sign_correct']}/{row['sign_count']} | "
        f"{'Yes' if row['own_feedback_replay'] == 'True' else 'No'} |" for row in shared)
    online_table = "\n".join(
        f"| Run {n} | {number(s['best_true_full_cost'])} (round {s['best_true_full_cost_round']}) | "
        f"{number(s['true_full_cost_mean'])} | {number(s['last_true_full_cost'])} | "
        f"{number(s['nominal_power_mae'])} | {number(s['delta_mae'])} | "
        f"{s['sign_correct']}/{s['sign_count']} |" for n, s in ((reference, old_online), (run, new_online)))
    original = read_csv(folder / "online_rounds.csv")
    target_rounds = [row for row in original if int(row["run"]) == run]
    best = min(target_rounds, key=lambda row: float(row["true_total_cost"]))
    last = next(row for row in target_rounds if int(row["round"]) == 40)
    outliers = sorted(target_rounds, key=lambda row: abs(float(row["nominal_power_error"])), reverse=True)[:3]
    outlier_table = "\n".join(
        f"| {row['round']} | {number(row['nominal_power'])} | {number(row['predicted_nominal_power'])} | "
        f"{number(row['nominal_power_error'])} | {number(row['true_total_cost'])} |" for row in outliers)
    median_nominal_error = median(abs(float(row["nominal_power_error"])) for row in target_rounds)
    baseline_rows = []
    for label, stats in (
        (f"Run {reference} base / matched valid initial validation", old),
        (f"Run {run} base / matched valid initial validation", new),
        (f"Run {run} base / own feedback", new_base),
        (f"Run {reference} final / run{run} feedback", old_final),
        (f"Run {run} final / own feedback replay", new_final),
        (f"Run {reference} original online / own designs", old_online),
        (f"Run {run} original online / own designs", new_online),
    ):
        baseline_rows.append({
            "evaluation": label, "response_count": stats["count"],
            "model_delta_mae_w": stats["delta_mae"],
            "zero_response_delta_mae_w": stats["true_mean_abs_delta"],
            "predicted_mean_abs_delta_w": stats["predicted_mean_abs_delta"],
            "model_to_zero_mae_ratio": stats["delta_mae"] / stats["true_mean_abs_delta"],
            "note": "Zero-response baseline predicts delta=0, without predicting nominal power.",
        })
    write_csv(folder / "response_baselines.csv", baseline_rows)
    baseline_table = "\n".join(
        f"| {row['evaluation']} | {number(row['model_delta_mae_w'])} | "
        f"{number(row['zero_response_delta_mae_w'])} | {number(row['model_to_zero_mae_ratio'])} |"
        for row in baseline_rows)
    replay = read_csv(folder / f"run{run}_round40_on_run{run}_feedback/predictions.csv")
    shape = {}
    for mirror in ("ITM", "ETM"):
        pairs = defaultdict(list)
        for row in replay:
            if row["direction"].startswith(mirror):
                pairs[row["group_id"]].append(row)
        shape[mirror] = {
            "groups": len(pairs),
            "true_both_decrease": sum(all(float(r["delta_power"]) < 0 for r in pair) for pair in pairs.values()),
            "predicted_both_decrease": sum(all(float(r["predicted_delta_power"]) < 0 for r in pair) for pair in pairs.values()),
        }
    (folder / "final_response_shape.json").write_text(json.dumps({
        "checkpoint": f"run{run}_round40", "split": "feedback_replay", "mirrors": shape,
        "note": "Strict signs include tiny responses below the 0.1 W significance threshold.",
    }, indent=2) + "\n")
    example = "\n".join(
        f"| {row['direction']} | {number(row['power'])} | {number(row['predicted_power'])} | "
        f"{number(row['delta_power'])} | {number(row['predicted_delta_power'])} |"
        for row in replay if row["group_id"] == "round:40:0")
    replay_costs = read_json(folder / f"run{run}_round40_on_run{run}_feedback/costs.json")["feedback"]
    r40_cost = next(row for row in replay_costs if row["group_id"] == "round:40:0")
    details = training["feedback_updates"]["details"]
    pre_nominal = sum(abs(row["pre"]["predicted_powers"][0] - row["true_powers"][0])
                      for row in details) / len(details)
    post_nominal = sum(abs(row["post"]["predicted_powers"][0] - row["true_powers"][0])
                       for row in details) / len(details)
    pre_delta = sum(row["pre"]["metrics"]["delta_mae"] for row in details) / len(details)
    post_delta = sum(row["post"]["metrics"]["delta_mae"] for row in details) / len(details)
    fits, retained = [], []
    for suffix, label in (("fresh", "Fresh / local normalization"),
                          ("warm", "Round 40 / production normalization")):
        for row in read_csv(OUTPUTS / f"run{run}_five_groups_{suffix}/summary.csv"):
            fits.append(f"| {label} | {row['variant']} | {row['best_epoch']} | "
                        f"{number(row['power_mae'])} | {number(row['delta_mae'])} |")
            if int(row["best_epoch"]) == 0:
                retained.append(row)
    provenance = read_json(OUTPUTS / f"run{run}_five_groups_fresh/provenance.json")
    support = read_json(OUTPUTS / f"run{run}_five_groups_fresh/normalization_support.json")
    transfer_table, transfer_baselines = [], []
    for suffix, label in (("center_focused", "Fresh center-focused row power"),
                          ("paired", "Fresh paired (diagnostic λ = 1)")):
        transfer_folder = OUTPUTS / f"run{run}_transfer_{suffix}"
        stats = read_json(transfer_folder / "metrics.json")["splits"]["transfer"]
        transfer_table.append(f"| {label} | {number(stats['power_mae'])} | {number(stats['power_max_abs_error'])} | "
                              f"{number(stats['delta_mae'])} | {number(stats['delta_max_abs_error'])} |")
        responses = [abs(float(row["delta_power"])) for row in read_csv(transfer_folder / "predictions.csv")
                     if row["direction"] != "nominal"]
        transfer_baselines.append({
            "checkpoint": label, "response_count": len(responses),
            "model_delta_mae_w": stats["delta_mae"],
            "model_power_mae_w": stats["power_mae"],
            "zero_response_delta_mae_w": sum(responses) / len(responses),
        })
    write_csv(folder / "local_transfer_baseline.csv", transfer_baselines)
    all_run_rows = []
    for n, comparison_run in ((5, 6), (6, 6), (7, 7), (8, 8)):
        stats = read_json(OUTPUTS / f"run{comparison_run}_comparison/comparison.json")["online"][f"run{n}"]
        manifest = read_json(ROOT.parents[1] / f"MLP/data/run{n}/metadata.json")
        all_run_rows.append({
            "run": n, "lambda": manifest["settings"]["training"]["base"]["loss"]["delta_weight"],
            "pso_seed": manifest["settings"]["pso"].get("seed"),
            "best_true_full_cost": stats["best_true_full_cost"],
            "mean_true_full_cost": stats["true_full_cost_mean"],
            "online_nominal_power_mae_w": stats["nominal_power_mae"],
            "online_delta_mae_w": stats["delta_mae"],
        })
    write_csv(folder / "runs5_to8_online_summary.csv", all_run_rows)
    context_table = "\n".join(
        f"| Run {row['run']} | {row['lambda']:g} | {row['pso_seed'] if row['pso_seed'] is not None else 'Not recorded'} | "
        f"{number(row['best_true_full_cost'])} | {number(row['mean_true_full_cost'])} |"
        for row in all_run_rows)
    controls = selection["controls"]
    control_rows = "\n".join(f"| {label} | {controls[key]} |" for label, key in (
        ("Initial HDF5 hash", "same_initial_data_sha256"),
        ("Initial sample-index hash", "same_initial_samples_sha256"),
        ("Parsed features", "same_initial_features"), ("Parsed labels", "same_initial_labels"),
        ("Training indices", "same_train_indices"), ("Validation indices", "same_validation_indices"),
        ("Fixed difference scale", "same_delta_scale_w"),
        ("Base settings except difference weight", "same_base_settings_except_delta_weight"),
        ("Fine-tuning settings except difference weight", "same_finetune_settings_except_delta_weight"),
        ("Checkpoint-selection rule", "same_checkpoint_selection"),
        ("Model architecture", "same_model_architecture"), ("PSO objective", "same_objective_settings")))

    if run == 8:
        if manifests[7]["settings"]["pso"] != manifests[8]["settings"]["pso"]:
            raise ValueError("The run7/run8 PSO settings and recorded seed schedules must match.")
        purpose = "Run 8 is the λ = 10 partner of run 7's λ = 1 baseline, using the same recorded PSO seed schedule."
        def shared_base(cohort, checkpoint_run):
            return next(row for row in shared if int(row["feedback_cohort_run"]) == cohort
                        and int(row["run"]) == checkpoint_run and row["checkpoint"] == "base")
        shared_interpretation = (
            "The response-accuracy advantage is regional even before feedback training. "
            f"On run 7's cohort, base ΔPower MAE is {number(shared_base(7, 7)['delta_mae'])} W "
            f"for run 7 versus {number(shared_base(7, 8)['delta_mae'])} W for run 8. "
            f"On run 8's cohort, it is {number(shared_base(8, 7)['delta_mae'])} versus "
            f"{number(shared_base(8, 8)['delta_mae'])} W. "
            "Run 8's base power MAE is higher on both cohorts. The lower true costs "
            "therefore coexist with a substantial loss of broad power calibration."
        )
        seed_text = """Both runs record **PSO base seed 1729** and **round seeds 1730–1769**,
using NumPy MT19937. The driver resets the random state immediately before each
round's PSO constructor and restores it after the search. These controls match
initial swarms and update-coefficient draws under the recorded implementation;
the resulting paths can differ because the surrogate costs differ. Initial
swarm arrays and per-step random draws were not archived, so this audit verifies
the saved seed controls and source behavior rather than an independent replay
of those historical draws. This is one matched seed pair, not multiple repeats."""
        selection_text = (
            f"Re-ranking run 8's recorded epoch candidates with the reference λ = 1 and target λ = 10 "
            f"changes the winner in **{len(weighting['different_weight_winner_rounds'])}/"
            f"{weighting['checkpoint_count']} stages**; the changed stage numbers are "
            f"**{weighting['different_weight_winner_rounds']}** (0 denotes base training). "
            "This ranks candidates along the λ = 10 training trajectory. It does not reconstruct "
            "weight updates or later feedback under λ = 1, and cannot inspect unrecorded epoch scores.")
        interpretation = """**The matched recorded-seed comparison supports λ = 10 as a better search
setting for this seed schedule.** Best and mean Finesse-verified costs are both
substantially lower than run 7. The direction agrees with the earlier run5/run6
comparison, which did not control PSO randomness. These are not two matched
replicates; only run7/run8 form a matched seed pair.

The shared initial-validation errors, cohort-dependent response accuracy,
zero-response baselines, and large online power outliers prevent calling the
λ = 10 surrogate uniformly more accurate. Preserve the best Finesse-verified
design, and confirm λ = 1 versus λ = 10 with additional prespecified shared
PSO seed schedules. Keep the scale, data, split, budgets, and objective fixed.
Use an untouched whole-design cohort with measurable responses for final model
evaluation. A different fixed scale, removal of invalid training groups, or a
g-factor feasibility criterion should be a separate experiment."""
    else:
        purpose = "Run 7 repeats the λ = 1 production objective with an explicitly recorded PSO seed schedule; run 5 is its earlier unseeded reference."
        shared_interpretation = (
            "The run 5 and run 7 base models give the same metrics on both cohorts, "
            "consistent with their exact saved base-state equality. Final-model differences "
            "reflect their different feedback histories."
        )
        seed_text = """Run 7 records **PSO base seed 1729** and **round seeds 1730–1769**,
using NumPy MT19937. Run 5 did not record or explicitly set a PSO seed. Their
online trajectories therefore do not form a matched-seed policy comparison.
Run 7 is the seeded baseline for run 8; the run8 overview reports that primary
λ = 1 versus λ = 10 comparison. Initial swarm arrays and per-step random draws
were not archived, so the audit checks saved controls rather than replaying
historical swarms."""
        selection_text = (
            "Run 7 and run 5 both use λ = 1. The within-history weight audit therefore compares "
            "identical weights and is a consistency check, not a weight ablation. "
            "The base-state equality audit determines whether the starting surrogates actually match; "
            "fine-tuned models can diverge after receiving different PSO-selected feedback.")
        interpretation = """**Run 7 provides the λ = 1 baseline for the matched run7/run8 experiment.**
Its comparison with run 5 mainly demonstrates trajectory variation under the
same nominal/difference training configuration; run 5's PSO randomness was not
controlled. The persistent gap between predicted and verified costs and nearly
flat online response predictions remain the main λ = 1 limitations.

Use the run8 overview for the weight comparison with the same recorded seed
schedule. Additional matched seed pairs are still needed to estimate repeatable
benefit. Keep shared whole-design validation and zero-response baselines in
the evaluation, and preserve the best Finesse-verified design across rounds.
Training-data filtering, a new difference scale, or g-factor feasibility
screening would introduce separate experimental changes."""
    if new_online["sign_count"]:
        sign_text = (f"Only **{new_online['sign_count']}** of its 160 true responses exceed the 0.1 W "
                     f"sign threshold; **{new_online['sign_correct']}** are predicted with the correct sign. "
                     "Small denominators should not be read as broad directional accuracy.")
    else:
        sign_text = "None of its 160 true responses exceeds 0.1 W, so significant-sign accuracy is undefined."
    if max(row["model_power_mae_w"] for row in transfer_baselines) > 1e6:
        transfer_text = """**The fresh diagnostic checkpoints fail catastrophically on transfer.**
The very large numbers are finite saved physical-power predictions, amplified
by exponentiating unconstrained log-power predictions outside the local training
support. These failures belong to the small diagnostic models, separately from
the production online and replay results above."""
    else:
        transfer_text = """The transfer numbers show why both absolute power and response error must
be inspected. An epoch-0 nearly flat, low-power model can have a modest
difference error while missing nominal power by hundreds of watts. A successful
fit to five groups would still not establish broad generalization."""

    report = f"""# Run {run} surrogate diagnostics

{purpose}

Best Finesse-verified full cost is **{number(new_online['best_true_full_cost'])}**,
**{change(new_online['best_true_full_cost'], old_online['best_true_full_cost'])}** than run {reference};
mean verified cost is **{number(new_online['true_full_cost_mean'])}**,
**{change(new_online['true_full_cost_mean'], old_online['true_full_cost_mean'])}**.
The best saved design is **round {best['round']}**, with nominal power
**{number(best['nominal_power'])} W**. Model accuracy is assessed separately using
matched initial validation, both saved feedback cohorts, original online records,
and zero-response baselines.

This report and the executed notebook read saved Finesse labels, production
checkpoints, original online predictions, and separately saved local fitting
diagnostics. Refreshing the overviews performs no training, PSO, or optical
power simulations.

## Experiment controls and seed interpretation

| Run | Difference weight λ | Fixed scale (W) | PSO base seed | Round seeds | Selected base epoch |
| --- | ---: | ---: | --- | --- | ---: |
{chr(10).join(settings_table)}

{seed_text}

Both runs use the same copied initial Finesse data, 80/20 whole-design split,
sampling/training seed 9302, input normalization, 4→64→64→1 architecture,
1,000 base epochs, 20 fine-tuning epochs, and 40 PSO rounds with 20 particles
and 100 iterations per search. Automatic newest-feedback sample weight is 100;
it is separate from λ and from the objective's 0.5/0.5 weights. The fixed
initial-training difference scale is **{base[f'run{run}']['delta_scale_w']:.12g} W**.
No g-factor filtering or objective change is part of these saved experiments.

| Checked control against run {reference} | Equal? |
| --- | --- |
{control_rows}

Base checkpoint tensors equal the reference: **{selection['base_equivalence']['state_dict_exact_match']}**.
All recorded run {run} checkpoint choices agree with their saved score/rule:
**{selection['target_selection']['metadata_consistent']}**.
Source manifests record dirty working trees; the Git commit alone is not a
complete snapshot of those edits.

Evidence: [seed and historical-base controls](outputs/run{run}_selection_audit/matched_seed_controls.json),
[selection controls](outputs/run{run}_selection_audit/selection_audit.json),
[normalization controls](outputs/run{run}_selection_audit/normalization_controls.json).

## Data coverage and reconstructed features

The audit contains **{audit['groups']} groups / {audit['rows']} samples**: 500
initial and 200 feedback samples, **{audit['valid_fixed_q_groups']} valid fixed-q groups**,
**{audit['zero_output_rows']} zero-power labels**, and {audit['center_rows']} samples in the
282.09 ± 0.01 W center band. Initial data retain 78 valid and 22 invalid-q groups;
all 40 feedback groups are valid. Zero labels alone do not distinguish a lock
or solver failure from instability.
All **{feature['inference_check']['rows']}** selected feature reconstructions pass
the saved `rtol=2e-4, atol=0.05` criteria. These checks use beam tracing without
optical power solves.
[Full data audit](outputs/run{run}_audit/audit.json),
[feature reconstruction](outputs/run{run}_selected_feature_audit/audit.json).

## Nominal/difference training and actual checkpoint choices

The NN predicts log(1 + power) from ITM ROC, ETM ROC, Re(q), and Im(q).
Each design has one nominal and four fixed-q perturbed power labels.
The complete-design objective is
`L_nominal + λ × mean(SmoothL1((ΔP_NN − ΔP_Finesse) / s))`.
Both signed differences are perturbed power minus nominal power in watts.
The direct power criterion supervises nominal power; perturbed labels supervise
the differences, with gradients through both NN predictions.

Both runs select with `nominal_delta_loss`. `validation_loss` and
`best_validation_loss` retain their all-row power-loss meaning; actual selection
uses `selection_score`, `best_selection_score`, and the saved `best_epoch`.

| Base checkpoint | λ | Saved epoch | Nominal loss | Raw difference loss | λ × difference loss | Joint score | Difference share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(base_table)}

The share is **λ × raw difference loss / joint score**. Joint scores from different
λ objectives do not provide a common cross-run accuracy scale. Equal selected
epoch numbers also do not imply equal NN weights.

Joint and all-row-power selectors prefer different recorded epochs in
**{len(changed)}/40** run {run} fine-tuning updates: **{[row['round'] for row in changed]}**.
{selection_text}
These comparisons are local alternative rankings, not complete alternative
training or feedback trajectories.
[All 41 saved checkpoint records](outputs/run{run}_selection_audit/checkpoints.csv),
[selector tradeoffs](outputs/run{run}_selection_audit/changed_winners.csv),
[within-history weight rankings](outputs/run{run}_selection_audit/weight_rule_minima.csv).

## Matched initial validation

The valid fixed-q subset contains the same **15 held-out designs**, 75 power
samples and 60 signed responses. These designs were excluded from weight
updates but used for checkpoint selection; they are validation, not an untouched
test set. Only {new['sign_count']} true responses exceed the 0.1 W sign threshold.

| Base checkpoint | Power MAE (W) | ΔPower MAE (W) | Perturbation-cost MAE (W/m) | Significant signs correct |
| --- | ---: | ---: | ---: | ---: |
{initial_table}

Relative to run {reference}, run {run} valid-subset power MAE is
**{change(new['power_mae'], old['power_mae'])}**, and difference MAE is
**{change(new['delta_mae'], old['delta_mae'])}**.

Production checkpoint selection includes all 20 validation designs, including
five invalid-q groups. The complete original validation results are:

| Full original validation | Power MAE (W) | ΔPower MAE (W) | Perturbation-cost MAE (W/m) | Significant signs correct |
| --- | ---: | ---: | ---: | ---: |
{full_table}

The zero-response baseline on the valid subset is
**{number(new['true_mean_abs_delta'])} W**, versus run {run} base difference MAE
**{number(new['delta_mae'])} W**. The sample count and magnitude errors matter
alongside significant-sign counts. [Matched metrics](outputs/run{run}_comparison/comparison.json).

## Original online PSO and Finesse-verified designs

The full objective is `0.5 / nominal_power + 0.5 × sum(abs(ΔPower) / ROC_step)`.
Every saved online cost is reconstructed from its original powers, exact ROC
steps, and weights and checked against the recorded value.

| Run | Best verified cost | Mean verified cost | Last verified cost | Online nominal MAE (W) | Online ΔPower MAE (W) | Significant signs correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{online_table}

Run {run}'s best design is **round {best['round']}**, at ITM ROC
**{number(best['itm_roc'])} m** / ETM ROC **{number(best['etm_roc'])} m**, with nominal power
**{number(best['nominal_power'])} W**. Original predicted cost was
**{number(best['predicted_total_cost'])}**, versus verified cost
**{number(best['true_total_cost'])}**. Keep the best verified design alongside the
last round; the last model or last design need not be the best optimization result.

The median true/predicted cost ratio is
**{number(new_online['median_true_to_predicted_cost_ratio'])}**, versus
**{number(old_online['median_true_to_predicted_cost_ratio'])}** in run {reference}.
Predicted cost is optimistic at **{new_online['optimistic_cost_groups']}/40** run {run} designs.
At round 40, original online predicted cost is
**{number(last['predicted_total_cost'])}**, versus verified
**{number(last['true_total_cost'])}**.

![Original online costs and nominal powers](outputs/run{run}_comparison/online_cost_and_power.png)

Each plot column has its own y-axis range. Online averages compare each run's
selected geometries; shared geometry comparisons are provided below.
[Original online selections](outputs/run{run}_comparison/online_rounds.csv).

### Absolute-power outliers

Run {run} online nominal-power MAE is **{number(new_online['nominal_power_mae'])} W**;
its median absolute nominal error is **{number(median_nominal_error)} W**.
The three largest absolute nominal errors are retained in all headline averages:

| Round | Finesse nominal power (W) | Original NN nominal power (W) | Signed error (W) | Verified full cost |
| --- | ---: | ---: | ---: | ---: |
{outlier_table}

The NN has no output cap at the observed power plateau. A good verified design
or median cost ratio does not establish calibrated power everywhere.

## Shared feedback geometries and response baselines

Online mean true absolute response changes
**{number(old_online['true_mean_abs_delta'])} → {number(new_online['true_mean_abs_delta'])} W**,
while model difference MAE changes
**{number(old_online['delta_mae'])} → {number(new_online['delta_mae'])} W**.
{sign_text}
Changes in the selected true-response distribution can lower errors even when
the model has not learned an accurate response; compare with predicting zero.

Both base and final checkpoints are evaluated on both saved feedback cohorts:

| Saved cohort | Checkpoint | Power MAE (W) | ΔPower MAE (W) | Significant signs correct | Trained on this feedback cohort? |
| --- | --- | ---: | ---: | ---: | --- |
{shared_table}

{shared_interpretation}

Base-checkpoint comparisons remove prior feedback exposure as a difference.
Own-final replay measures fit to labels already used for training. Cross-run
feedback evaluations have not trained on those exact labels, but both cohorts
were adaptively collected and are not independent random tests. Final models
also reflect different feedback histories.
[Both-cohort metrics and source hashes](outputs/run{run}_comparison/shared_feedback_cohorts/shared_feedback_cohorts.json),
[both-cohort table](outputs/run{run}_comparison/shared_feedback_cohorts/shared_feedback_cohorts.csv).

| Evaluation | Model ΔPower MAE (W) | Zero-response ΔPower MAE (W) | Model / zero MAE |
| --- | ---: | ---: | ---: |
{baseline_table}

The zero-response predictor says `ΔP = 0` and makes no nominal-power prediction.
A model/zero ratio above one means a flat response is more accurate on that
cohort. [Response baseline records](outputs/run{run}_comparison/response_baselines.csv).

## Final response shape and immediate feedback fitting

For final run {run} replay, Finesse gives strictly negative responses on both ETM
sides in **{shape['ETM']['true_both_decrease']}/40** designs; the model predicts
**{shape['ETM']['predicted_both_decrease']}/40** such pairs. These counts include
tiny responses below 0.1 W and are separate from significant-sign accuracy.
[Final response shape](outputs/run{run}_comparison/final_response_shape.json).

Round 40 evaluated through the final checkpoint gives:

| Direction | Finesse power (W) | Final NN power (W) | Finesse ΔPower (W) | Final NN ΔPower (W) |
| --- | ---: | ---: | ---: | ---: |
{example}

True perturbation cost is **{number(r40_cost['true_perturbation_cost'])} W/m**;
final replay predicts **{number(r40_cost['predicted_perturbation_cost'])} W/m**.
The original round-40 online record uses checkpoint 39; this replay uses 40.

Across the matching before/after feedback updates, nominal MAE changes
**{number(pre_nominal)} → {number(post_nominal)} W**, and difference MAE changes
**{number(pre_delta)} → {number(post_delta)} W**. These evaluate the newly received
groups and measure immediate fit, not held-out generalization. Original online
beam-traced inputs and saved float32 features can give slightly different tiny
responses. [Per-update records](outputs/run{run}_training_audit/feedback_updates.csv),
[full training audit](outputs/run{run}_training_audit/training_audit.json).

## Five-group reconstruction and transfer

The separate local experiments fit rounds **1, 10, 20, 30, 40**, 25 samples,
seed 9302 and 2,000 epochs. Variants share starting weights, normalization,
and optimizer settings within an initialization. Fresh fits use local input
normalization. Warm fits start from the final production checkpoint and retain
production normalization, with prior exposure to their feedback labels.

Diagnostic `paired` uses **λ = 1 with per-row log-power plus signed-difference
loss**. Production uses nominal-only direct power supervision and λ = {target_weight:g}.
Even when λ agrees, these are different training objectives. Diagnostic selection
uses training power MAE / power RMS plus difference MAE / floored difference RMS;
its local difference scale is **{number(provenance['delta_scale_w'])} W**.

| Initialization / normalization | Diagnostic loss | Selected epoch | Power MAE (W) | ΔPower MAE (W) |
| --- | --- | ---: | ---: | ---: |
{chr(10).join(fits)}

**{len(retained)}/6 variants select epoch 0**, retaining their initial model.
Inspect absolute and difference errors together; a flat initial NN is not
evidence of successful power fitting.

Only the two fresh diagnostic checkpoints are evaluated without retraining on
the remaining 35 saved feedback groups, 175 power samples:

| Fresh checkpoint | Power MAE (W) | Max power error (W) | ΔPower MAE (W) | Max ΔPower error (W) |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(transfer_table)}

{transfer_text}

The largest absolute normalized feature is
**{max(support['train_max_abs_normalized']):.6g}** within the five training groups,
versus **{max(support['transfer_max_abs_normalized']):.6g}** on transfer.
These figures quantify extrapolation relative to the diagnostic normalization.
The zero-response transfer MAE is
**{number(transfer_baselines[0]['zero_response_delta_mae_w'])} W**.
Transfer labels are excluded from the fresh tiny-fit stage, but remain correlated
with the production PSO collection policy. Local fits from different runs use
different geometries and do not isolate a single global model change.

Evidence: [fresh fits](outputs/run{run}_five_groups_fresh/summary.csv),
[warm fits](outputs/run{run}_five_groups_warm/summary.csv),
[normalization support](outputs/run{run}_five_groups_fresh/normalization_support.json),
[fresh row-power transfer](outputs/run{run}_transfer_center_focused/metrics.json),
[fresh paired transfer](outputs/run{run}_transfer_paired/metrics.json),
[transfer baselines](outputs/run{run}_comparison/local_transfer_baseline.csv).

## Historical context and next step

| Run | λ | Recorded PSO base seed | Best verified cost | Mean verified cost |
| --- | ---: | --- | ---: | ---: |
{context_table}

Only runs 7 and 8 share a recorded PSO schedule. The older rows are context,
not extra controlled replicates. [Historical outcome table](outputs/run{run}_comparison/runs5_to8_online_summary.csv).

{interpretation}
"""
    path = ROOT / f"RUN{run}_FINDINGS.md"
    path.write_text(report)
    render(path, ROOT / f"RUN{run}_FINDINGS.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=int, choices=(7, 8))
    args = parser.parse_args()
    for run, reference in ((7, 5), (8, 7)):
        if args.run is None or args.run == run:
            build_report(run, reference)


if __name__ == "__main__":
    main()
