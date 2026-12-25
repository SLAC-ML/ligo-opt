# Run 7 surrogate diagnostics

Run 7 repeats the λ = 1 production objective with an explicitly recorded PSO seed schedule; run 5 is its earlier unseeded reference.

Best Finesse-verified full cost is **0.015299**,
**10.4% higher** than run 5;
mean verified cost is **0.0244581**,
**3.6% lower**.
The best saved design is **round 1**, with nominal power
**282.093 W**. Model accuracy is assessed separately using
matched initial validation, both saved feedback cohorts, original online records,
and zero-response baselines.

This report and the executed notebook read saved Finesse labels, production
checkpoints, original online predictions, and separately saved local fitting
diagnostics. Refreshing the overviews performs no training, PSO, or optical
power simulations.

## Experiment controls and seed interpretation

| Run | Difference weight λ | Fixed scale (W) | PSO base seed | Round seeds | Selected base epoch |
| --- | ---: | ---: | --- | --- | ---: |
| Run 5 | 1 | 8.9252 | Not recorded | Not recorded | 780 |
| Run 7 | 1 | 8.9252 | 1729 | 1730–1769 | 780 |

Run 7 records **PSO base seed 1729** and **round seeds 1730–1769**,
using NumPy MT19937. Run 5 did not record or explicitly set a PSO seed. Their
online trajectories therefore do not form a matched-seed policy comparison.
Run 7 is the seeded baseline for run 8; the run8 overview reports that primary
λ = 1 versus λ = 10 comparison. Initial swarm arrays and per-step random draws
were not archived, so the audit checks saved controls rather than replaying
historical swarms.

Both runs use the same copied initial Finesse data, 80/20 whole-design split,
sampling/training seed 9302, input normalization, 4→64→64→1 architecture,
1,000 base epochs, 20 fine-tuning epochs, and 40 PSO rounds with 20 particles
and 100 iterations per search. Automatic newest-feedback sample weight is 100;
it is separate from λ and from the objective's 0.5/0.5 weights. The fixed
initial-training difference scale is **8.92519708813 W**.
No g-factor filtering or objective change is part of these saved experiments.

| Checked control against run 5 | Equal? |
| --- | --- |
| Initial HDF5 hash | True |
| Initial sample-index hash | True |
| Parsed features | True |
| Parsed labels | True |
| Training indices | True |
| Validation indices | True |
| Fixed difference scale | True |
| Base settings except difference weight | True |
| Fine-tuning settings except difference weight | True |
| Checkpoint-selection rule | True |
| Model architecture | True |
| PSO objective | True |

Base checkpoint tensors equal the reference: **True**.
All recorded run 7 checkpoint choices agree with their saved score/rule:
**True**.
Source manifests record dirty working trees; the Git commit alone is not a
complete snapshot of those edits.

Evidence: [seed and historical-base controls](outputs/run7_selection_audit/matched_seed_controls.json),
[selection controls](outputs/run7_selection_audit/selection_audit.json),
[normalization controls](outputs/run7_selection_audit/normalization_controls.json).

## Data coverage and reconstructed features

The audit contains **140 groups / 700 samples**: 500
initial and 200 feedback samples, **118 valid fixed-q groups**,
**104 zero-power labels**, and 248 samples in the
282.09 ± 0.01 W center band. Initial data retain 78 valid and 22 invalid-q groups;
all 40 feedback groups are valid. Zero labels alone do not distinguish a lock
or solver failure from instability.
All **25** selected feature reconstructions pass
the saved `rtol=2e-4, atol=0.05` criteria. These checks use beam tracing without
optical power solves.
[Full data audit](outputs/run7_audit/audit.json),
[feature reconstruction](outputs/run7_selected_feature_audit/audit.json).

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
| Run 5 | 1 | 780 | 0.0221898 | 0.000584829 | 0.000584829 | 0.0227746 | 2.57% |
| Run 7 | 1 | 780 | 0.0221898 | 0.000584829 | 0.000584829 | 0.0227746 | 2.57% |

The share is **λ × raw difference loss / joint score**. Joint scores from different
λ objectives do not provide a common cross-run accuracy scale. Equal selected
epoch numbers also do not imply equal NN weights.

Joint and all-row-power selectors prefer different recorded epochs in
**3/40** run 7 fine-tuning updates: **[28, 32, 40]**.
Run 7 and run 5 both use λ = 1. The within-history weight audit therefore compares identical weights and is a consistency check, not a weight ablation. The base-state equality audit determines whether the starting surrogates actually match; fine-tuned models can diverge after receiving different PSO-selected feedback.
These comparisons are local alternative rankings, not complete alternative
training or feedback trajectories.
[All 41 saved checkpoint records](outputs/run7_selection_audit/checkpoints.csv),
[selector tradeoffs](outputs/run7_selection_audit/changed_winners.csv),
[within-history weight rankings](outputs/run7_selection_audit/weight_rule_minima.csv).

## Matched initial validation

The valid fixed-q subset contains the same **15 held-out designs**, 75 power
samples and 60 signed responses. These designs were excluded from weight
updates but used for checkpoint selection; they are validation, not an untouched
test set. Only 10 true responses exceed the 0.1 W sign threshold.

| Base checkpoint | Power MAE (W) | ΔPower MAE (W) | Perturbation-cost MAE (W/m) | Significant signs correct |
| --- | ---: | ---: | ---: | ---: |
| Run 5 base, λ = 1 | 6.25405 | 0.30074 | 0.110748 | 6/10 |
| Run 7 base, λ = 1 | 6.25405 | 0.30074 | 0.110748 | 6/10 |

Relative to run 5, run 7 valid-subset power MAE is
**0.0% unchanged**, and difference MAE is
**0.0% unchanged**.

Production checkpoint selection includes all 20 validation designs, including
five invalid-q groups. The complete original validation results are:

| Full original validation | Power MAE (W) | ΔPower MAE (W) | Perturbation-cost MAE (W/m) | Significant signs correct |
| --- | ---: | ---: | ---: | ---: |
| Run 5 / all validation designs | 4.74141 | 0.225904 | 0.110748 | 6/10 |
| Run 7 / all validation designs | 4.74141 | 0.225904 | 0.110748 | 6/10 |

The zero-response baseline on the valid subset is
**0.039697 W**, versus run 7 base difference MAE
**0.30074 W**. The sample count and magnitude errors matter
alongside significant-sign counts. [Matched metrics](outputs/run7_comparison/comparison.json).

## Original online PSO and Finesse-verified designs

The full objective is `0.5 / nominal_power + 0.5 × sum(abs(ΔPower) / ROC_step)`.
Every saved online cost is reconstructed from its original powers, exact ROC
steps, and weights and checked against the recorded value.

| Run | Best verified cost | Mean verified cost | Last verified cost | Online nominal MAE (W) | Online ΔPower MAE (W) | Significant signs correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Run 5 | 0.0138547 (round 1) | 0.0253693 | 0.022841 | 2.06423 | 0.144006 | 31/58 |
| Run 7 | 0.015299 (round 1) | 0.0244581 | 0.0227673 | 1.54917 | 0.138626 | 29/56 |

Run 7's best design is **round 1**, at ITM ROC
**-3312.44 m** / ETM ROC **3856.2 m**, with nominal power
**282.093 W**. Original predicted cost was
**0.00217643**, versus verified cost
**0.015299**. Keep the best verified design alongside the
last round; the last model or last design need not be the best optimization result.

The median true/predicted cost ratio is
**11.4649**, versus
**10.8367** in run 5.
Predicted cost is optimistic at **40/40** run 7 designs.
At round 40, original online predicted cost is
**0.00202779**, versus verified
**0.0227673**.

![Original online costs and nominal powers](outputs/run7_comparison/online_cost_and_power.png)

Each plot column has its own y-axis range. Online averages compare each run's
selected geometries; shared geometry comparisons are provided below.
[Original online selections](outputs/run7_comparison/online_rounds.csv).

### Absolute-power outliers

Run 7 online nominal-power MAE is **1.54917 W**;
its median absolute nominal error is **1.47066 W**.
The three largest absolute nominal errors are retained in all headline averages:

| Round | Finesse nominal power (W) | Original NN nominal power (W) | Signed error (W) | Verified full cost |
| --- | ---: | ---: | ---: | ---: |
| 2 | 281.651 | 285.12 | 3.46946 | 0.0188248 |
| 1 | 282.093 | 285.477 | 3.38454 | 0.015299 |
| 15 | 282.09 | 284.315 | 2.22532 | 0.0217364 |

The NN has no output cap at the observed power plateau. A good verified design
or median cost ratio does not establish calibrated power everywhere.

## Shared feedback geometries and response baselines

Online mean true absolute response changes
**0.143711 → 0.138004 W**,
while model difference MAE changes
**0.144006 → 0.138626 W**.
Only **56** of its 160 true responses exceed the 0.1 W sign threshold; **29** are predicted with the correct sign. Small denominators should not be read as broad directional accuracy.
Changes in the selected true-response distribution can lower errors even when
the model has not learned an accurate response; compare with predicting zero.

Both base and final checkpoints are evaluated on both saved feedback cohorts:

| Saved cohort | Checkpoint | Power MAE (W) | ΔPower MAE (W) | Significant signs correct | Trained on this feedback cohort? |
| --- | --- | ---: | ---: | ---: | --- |
| Run 5 | Run 5 base | 6.14491 | 0.192803 | 9/58 | No |
| Run 5 | Run 5 round40 | 1.07593 | 0.127542 | 50/58 | Yes |
| Run 5 | Run 7 base | 6.14491 | 0.192803 | 9/58 | No |
| Run 5 | Run 7 round40 | 1.22019 | 0.127651 | 50/58 | No |
| Run 7 | Run 5 base | 6.33537 | 0.188781 | 8/56 | No |
| Run 7 | Run 5 round40 | 1.07494 | 0.122352 | 48/56 | No |
| Run 7 | Run 7 base | 6.33537 | 0.188781 | 8/56 | No |
| Run 7 | Run 7 round40 | 1.10461 | 0.12233 | 48/56 | Yes |

The run 5 and run 7 base models give the same metrics on both cohorts, consistent with their exact saved base-state equality. Final-model differences reflect their different feedback histories.

Base-checkpoint comparisons remove prior feedback exposure as a difference.
Own-final replay measures fit to labels already used for training. Cross-run
feedback evaluations have not trained on those exact labels, but both cohorts
were adaptively collected and are not independent random tests. Final models
also reflect different feedback histories.
[Both-cohort metrics and source hashes](outputs/run7_comparison/shared_feedback_cohorts/shared_feedback_cohorts.json),
[both-cohort table](outputs/run7_comparison/shared_feedback_cohorts/shared_feedback_cohorts.csv).

| Evaluation | Model ΔPower MAE (W) | Zero-response ΔPower MAE (W) | Model / zero MAE |
| --- | ---: | ---: | ---: |
| Run 5 base / matched valid initial validation | 0.30074 | 0.039697 | 7.57589 |
| Run 7 base / matched valid initial validation | 0.30074 | 0.039697 | 7.57589 |
| Run 7 base / own feedback | 0.188781 | 0.138004 | 1.36794 |
| Run 5 final / run7 feedback | 0.122352 | 0.138004 | 0.886584 |
| Run 7 final / own feedback replay | 0.12233 | 0.138004 | 0.886424 |
| Run 5 original online / own designs | 0.144006 | 0.143711 | 1.00205 |
| Run 7 original online / own designs | 0.138626 | 0.138004 | 1.00451 |

The zero-response predictor says `ΔP = 0` and makes no nominal-power prediction.
A model/zero ratio above one means a flat response is more accurate on that
cohort. [Response baseline records](outputs/run7_comparison/response_baselines.csv).

## Final response shape and immediate feedback fitting

For final run 7 replay, Finesse gives strictly negative responses on both ETM
sides in **14/40** designs; the model predicts
**0/40** such pairs. These counts include
tiny responses below 0.1 W and are separate from significant-sign accuracy.
[Final response shape](outputs/run7_comparison/final_response_shape.json).

Round 40 evaluated through the final checkpoint gives:

| Direction | Finesse power (W) | Final NN power (W) | Finesse ΔPower (W) | Final NN ΔPower (W) |
| --- | ---: | ---: | ---: | ---: |
| nominal | 281.79 | 282.586 | 0 | 0 |
| ITM_plus | 281.764 | 282.579 | -0.0259384 | -0.00716679 |
| ITM_minus | 281.81 | 282.596 | 0.0196546 | 0.00987154 |
| ETM_plus | 281.337 | 282.581 | -0.452919 | -0.00473281 |
| ETM_minus | 281.77 | 282.586 | -0.0200169 | 0.000676122 |

True perturbation cost is **0.0419858 W/m**;
final replay predicts **0.00223638 W/m**.
The original round-40 online record uses checkpoint 39; this replay uses 40.

Across the matching before/after feedback updates, nominal MAE changes
**1.54921 → 1.41743 W**, and difference MAE changes
**0.138632 → 0.137502 W**. These evaluate the newly received
groups and measure immediate fit, not held-out generalization. Original online
beam-traced inputs and saved float32 features can give slightly different tiny
responses. [Per-update records](outputs/run7_training_audit/feedback_updates.csv),
[full training audit](outputs/run7_training_audit/training_audit.json).

## Five-group reconstruction and transfer

The separate local experiments fit rounds **1, 10, 20, 30, 40**, 25 samples,
seed 9302 and 2,000 epochs. Variants share starting weights, normalization,
and optimizer settings within an initialization. Fresh fits use local input
normalization. Warm fits start from the final production checkpoint and retain
production normalization, with prior exposure to their feedback labels.

Diagnostic `paired` uses **λ = 1 with per-row log-power plus signed-difference
loss**. Production uses nominal-only direct power supervision and λ = 1.
Even when λ agrees, these are different training objectives. Diagnostic selection
uses training power MAE / power RMS plus difference MAE / floored difference RMS;
its local difference scale is **1 W**.

| Initialization / normalization | Diagnostic loss | Selected epoch | Power MAE (W) | ΔPower MAE (W) |
| --- | --- | ---: | ---: | ---: |
| Fresh / local normalization | center_focused | 0 | 280.694 | 0.122847 |
| Fresh / local normalization | log_smooth_l1 | 0 | 280.694 | 0.122847 |
| Fresh / local normalization | paired | 1200 | 11.2184 | 0.0162708 |
| Round 40 / production normalization | center_focused | 0 | 1.10702 | 0.123253 |
| Round 40 / production normalization | log_smooth_l1 | 0 | 1.10702 | 0.123253 |
| Round 40 / production normalization | paired | 1750 | 0.392201 | 0.0158646 |

**4/6 variants select epoch 0**, retaining their initial model.
Inspect absolute and difference errors together; a flat initial NN is not
evidence of successful power fitting.

Only the two fresh diagnostic checkpoints are evaluated without retraining on
the remaining 35 saved feedback groups, 175 power samples:

| Fresh checkpoint | Power MAE (W) | Max power error (W) | ΔPower MAE (W) | Max ΔPower error (W) |
| --- | ---: | ---: | ---: | ---: |
| Fresh center-focused row power | 280.667 | 281.282 | 0.127655 | 0.484121 |
| Fresh paired (diagnostic λ = 1) | 31.8193 | 102.538 | 0.479568 | 5.47342 |

The transfer numbers show why both absolute power and response error must
be inspected. An epoch-0 nearly flat, low-power model can have a modest
difference error while missing nominal power by hundreds of watts. A successful
fit to five groups would still not establish broad generalization.

The largest absolute normalized feature is
**2.18725** within the five training groups,
versus **3.4705** on transfer.
These figures quantify extrapolation relative to the diagnostic normalization.
The zero-response transfer MAE is
**0.138859 W**.
Transfer labels are excluded from the fresh tiny-fit stage, but remain correlated
with the production PSO collection policy. Local fits from different runs use
different geometries and do not isolate a single global model change.

Evidence: [fresh fits](outputs/run7_five_groups_fresh/summary.csv),
[warm fits](outputs/run7_five_groups_warm/summary.csv),
[normalization support](outputs/run7_five_groups_fresh/normalization_support.json),
[fresh row-power transfer](outputs/run7_transfer_center_focused/metrics.json),
[fresh paired transfer](outputs/run7_transfer_paired/metrics.json),
[transfer baselines](outputs/run7_comparison/local_transfer_baseline.csv).

## Historical context and next step

| Run | λ | Recorded PSO base seed | Best verified cost | Mean verified cost |
| --- | ---: | --- | ---: | ---: |
| Run 5 | 1 | Not recorded | 0.0138547 | 0.0253693 |
| Run 6 | 10 | Not recorded | 0.002754 | 0.00331981 |
| Run 7 | 1 | 1729 | 0.015299 | 0.0244581 |
| Run 8 | 10 | 1729 | 0.00281072 | 0.00471427 |

Only runs 7 and 8 share a recorded PSO schedule. The older rows are context,
not extra controlled replicates. [Historical outcome table](outputs/run7_comparison/runs5_to8_online_summary.csv).

**Run 7 provides the λ = 1 baseline for the matched run7/run8 experiment.**
Its comparison with run 5 mainly demonstrates trajectory variation under the
same nominal/difference training configuration; run 5's PSO randomness was not
controlled. The persistent gap between predicted and verified costs and nearly
flat online response predictions remain the main λ = 1 limitations.

Use the run8 overview for the weight comparison with the same recorded seed
schedule. Additional matched seed pairs are still needed to estimate repeatable
benefit. Keep shared whole-design validation and zero-response baselines in
the evaluation, and preserve the best Finesse-verified design across rounds.
Training-data filtering, a new difference scale, or g-factor feasibility
screening would introduce separate experimental changes.
