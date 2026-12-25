# Run 8 surrogate diagnostics

Run 8 is the λ = 10 partner of run 7's λ = 1 baseline, using the same recorded PSO seed schedule.

Best Finesse-verified full cost is **0.00281072**,
**81.6% lower** than run 7;
mean verified cost is **0.00471427**,
**80.7% lower**.
The best saved design is **round 30**, with nominal power
**282.094 W**. Model accuracy is assessed separately using
matched initial validation, both saved feedback cohorts, original online records,
and zero-response baselines.

This report and the executed notebook read saved Finesse labels, production
checkpoints, original online predictions, and separately saved local fitting
diagnostics. Refreshing the overviews performs no training, PSO, or optical
power simulations.

## Experiment controls and seed interpretation

| Run | Difference weight λ | Fixed scale (W) | PSO base seed | Round seeds | Selected base epoch |
| --- | ---: | ---: | --- | --- | ---: |
| Run 7 | 1 | 8.9252 | 1729 | 1730–1769 | 780 |
| Run 8 | 10 | 8.9252 | 1729 | 1730–1769 | 780 |

Both runs record **PSO base seed 1729** and **round seeds 1730–1769**,
using NumPy MT19937. The driver resets the random state immediately before each
round's PSO constructor and restores it after the search. These controls match
initial swarms and update-coefficient draws under the recorded implementation;
the resulting paths can differ because the surrogate costs differ. Initial
swarm arrays and per-step random draws were not archived, so this audit verifies
the saved seed controls and source behavior rather than an independent replay
of those historical draws. This is one matched seed pair, not multiple repeats.

Both runs use the same copied initial Finesse data, 80/20 whole-design split,
sampling/training seed 9302, input normalization, 4→64→64→1 architecture,
1,000 base epochs, 20 fine-tuning epochs, and 40 PSO rounds with 20 particles
and 100 iterations per search. Automatic newest-feedback sample weight is 100;
it is separate from λ and from the objective's 0.5/0.5 weights. The fixed
initial-training difference scale is **8.92519708813 W**.
No g-factor filtering or objective change is part of these saved experiments.

| Checked control against run 7 | Equal? |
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

Base checkpoint tensors equal the reference: **False**.
All recorded run 8 checkpoint choices agree with their saved score/rule:
**True**.
Source manifests record dirty working trees; the Git commit alone is not a
complete snapshot of those edits.

Evidence: [seed and historical-base controls](outputs/run8_selection_audit/matched_seed_controls.json),
[selection controls](outputs/run8_selection_audit/selection_audit.json),
[normalization controls](outputs/run8_selection_audit/normalization_controls.json).

## Data coverage and reconstructed features

The audit contains **140 groups / 700 samples**: 500
initial and 200 feedback samples, **118 valid fixed-q groups**,
**104 zero-power labels**, and 411 samples in the
282.09 ± 0.01 W center band. Initial data retain 78 valid and 22 invalid-q groups;
all 40 feedback groups are valid. Zero labels alone do not distinguish a lock
or solver failure from instability.
All **25** selected feature reconstructions pass
the saved `rtol=2e-4, atol=0.05` criteria. These checks use beam tracing without
optical power solves.
[Full data audit](outputs/run8_audit/audit.json),
[feature reconstruction](outputs/run8_selected_feature_audit/audit.json).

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
| Run 7 | 1 | 780 | 0.0221898 | 0.000584829 | 0.000584829 | 0.0227746 | 2.57% |
| Run 8 | 10 | 780 | 0.0445577 | 0.00155581 | 0.0155581 | 0.0601158 | 25.88% |

The share is **λ × raw difference loss / joint score**. Joint scores from different
λ objectives do not provide a common cross-run accuracy scale. Equal selected
epoch numbers also do not imply equal NN weights.

Joint and all-row-power selectors prefer different recorded epochs in
**8/40** run 8 fine-tuning updates: **[4, 5, 18, 19, 29, 30, 36, 37]**.
Re-ranking run 8's recorded epoch candidates with the reference λ = 1 and target λ = 10 changes the winner in **2/41 stages**; the changed stage numbers are **[4, 19]** (0 denotes base training). This ranks candidates along the λ = 10 training trajectory. It does not reconstruct weight updates or later feedback under λ = 1, and cannot inspect unrecorded epoch scores.
These comparisons are local alternative rankings, not complete alternative
training or feedback trajectories.
[All 41 saved checkpoint records](outputs/run8_selection_audit/checkpoints.csv),
[selector tradeoffs](outputs/run8_selection_audit/changed_winners.csv),
[within-history weight rankings](outputs/run8_selection_audit/weight_rule_minima.csv).

## Matched initial validation

The valid fixed-q subset contains the same **15 held-out designs**, 75 power
samples and 60 signed responses. These designs were excluded from weight
updates but used for checkpoint selection; they are validation, not an untouched
test set. Only 10 true responses exceed the 0.1 W sign threshold.

| Base checkpoint | Power MAE (W) | ΔPower MAE (W) | Perturbation-cost MAE (W/m) | Significant signs correct |
| --- | ---: | ---: | ---: | ---: |
| Run 7 base, λ = 1 | 6.25405 | 0.30074 | 0.110748 | 6/10 |
| Run 8 base, λ = 10 | 35.9216 | 0.483794 | 0.208587 | 8/10 |

Relative to run 7, run 8 valid-subset power MAE is
**474.4% higher**, and difference MAE is
**60.9% higher**.

Production checkpoint selection includes all 20 validation designs, including
five invalid-q groups. The complete original validation results are:

| Full original validation | Power MAE (W) | ΔPower MAE (W) | Perturbation-cost MAE (W/m) | Significant signs correct |
| --- | ---: | ---: | ---: | ---: |
| Run 7 / all validation designs | 4.74141 | 0.225904 | 0.110748 | 6/10 |
| Run 8 / all validation designs | 26.9427 | 0.362939 | 0.208587 | 8/10 |

The zero-response baseline on the valid subset is
**0.039697 W**, versus run 8 base difference MAE
**0.483794 W**. The sample count and magnitude errors matter
alongside significant-sign counts. [Matched metrics](outputs/run8_comparison/comparison.json).

## Original online PSO and Finesse-verified designs

The full objective is `0.5 / nominal_power + 0.5 × sum(abs(ΔPower) / ROC_step)`.
Every saved online cost is reconstructed from its original powers, exact ROC
steps, and weights and checked against the recorded value.

| Run | Best verified cost | Mean verified cost | Last verified cost | Online nominal MAE (W) | Online ΔPower MAE (W) | Significant signs correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Run 7 | 0.015299 (round 1) | 0.0244581 | 0.0227673 | 1.54917 | 0.138626 | 29/56 |
| Run 8 | 0.00281072 (round 30) | 0.00471427 | 0.00282362 | 13.4513 | 0.0217892 | 2/2 |

Run 8's best design is **round 30**, at ITM ROC
**-2192.38 m** / ETM ROC **2571.85 m**, with nominal power
**282.094 W**. Original predicted cost was
**0.00620888**, versus verified cost
**0.00281072**. Keep the best verified design alongside the
last round; the last model or last design need not be the best optimization result.

The median true/predicted cost ratio is
**0.662872**, versus
**11.4649** in run 7.
Predicted cost is optimistic at **9/40** run 8 designs.
At round 40, original online predicted cost is
**0.00283841**, versus verified
**0.00282362**.

![Original online costs and nominal powers](outputs/run8_comparison/online_cost_and_power.png)

Each plot column has its own y-axis range. Online averages compare each run's
selected geometries; shared geometry comparisons are provided below.
[Original online selections](outputs/run8_comparison/online_rounds.csv).

### Absolute-power outliers

Run 8 online nominal-power MAE is **13.4513 W**;
its median absolute nominal error is **1.1947 W**.
The three largest absolute nominal errors are retained in all headline averages:

| Round | Finesse nominal power (W) | Original NN nominal power (W) | Signed error (W) | Verified full cost |
| --- | ---: | ---: | ---: | ---: |
| 4 | 281.16 | 465.488 | 184.327 | 0.0223409 |
| 39 | 280.772 | 448.516 | 167.744 | 0.0312713 |
| 29 | 281.474 | 422.796 | 141.321 | 0.0182883 |

The NN has no output cap at the observed power plateau. A good verified design
or median cost ratio does not establish calibrated power everywhere.

## Shared feedback geometries and response baselines

Online mean true absolute response changes
**0.138004 → 0.0108124 W**,
while model difference MAE changes
**0.138626 → 0.0217892 W**.
Only **2** of its 160 true responses exceed the 0.1 W sign threshold; **2** are predicted with the correct sign. Small denominators should not be read as broad directional accuracy.
Changes in the selected true-response distribution can lower errors even when
the model has not learned an accurate response; compare with predicting zero.

Both base and final checkpoints are evaluated on both saved feedback cohorts:

| Saved cohort | Checkpoint | Power MAE (W) | ΔPower MAE (W) | Significant signs correct | Trained on this feedback cohort? |
| --- | --- | ---: | ---: | ---: | --- |
| Run 7 | Run 7 base | 6.33537 | 0.188781 | 8/56 | No |
| Run 7 | Run 7 round40 | 1.10461 | 0.12233 | 48/56 | Yes |
| Run 7 | Run 8 base | 55.5525 | 0.443072 | 31/56 | No |
| Run 7 | Run 8 round40 | 51.7067 | 0.416416 | 40/56 | No |
| Run 8 | Run 7 base | 4.97209 | 0.297859 | 2/2 | No |
| Run 8 | Run 7 round40 | 3.64828 | 0.351793 | 2/2 | No |
| Run 8 | Run 8 base | 14.1092 | 0.038741 | 2/2 | No |
| Run 8 | Run 8 round40 | 11.1693 | 0.0331849 | 2/2 | Yes |

The response-accuracy advantage is regional even before feedback training. On run 7's cohort, base ΔPower MAE is 0.188781 W for run 7 versus 0.443072 W for run 8. On run 8's cohort, it is 0.297859 versus 0.038741 W. Run 8's base power MAE is higher on both cohorts. The lower true costs therefore coexist with a substantial loss of broad power calibration.

Base-checkpoint comparisons remove prior feedback exposure as a difference.
Own-final replay measures fit to labels already used for training. Cross-run
feedback evaluations have not trained on those exact labels, but both cohorts
were adaptively collected and are not independent random tests. Final models
also reflect different feedback histories.
[Both-cohort metrics and source hashes](outputs/run8_comparison/shared_feedback_cohorts/shared_feedback_cohorts.json),
[both-cohort table](outputs/run8_comparison/shared_feedback_cohorts/shared_feedback_cohorts.csv).

| Evaluation | Model ΔPower MAE (W) | Zero-response ΔPower MAE (W) | Model / zero MAE |
| --- | ---: | ---: | ---: |
| Run 7 base / matched valid initial validation | 0.30074 | 0.039697 | 7.57589 |
| Run 8 base / matched valid initial validation | 0.483794 | 0.039697 | 12.1872 |
| Run 8 base / own feedback | 0.038741 | 0.0108124 | 3.58302 |
| Run 7 final / run8 feedback | 0.351793 | 0.0108124 | 32.5361 |
| Run 8 final / own feedback replay | 0.0331849 | 0.0108124 | 3.06916 |
| Run 7 original online / own designs | 0.138626 | 0.138004 | 1.00451 |
| Run 8 original online / own designs | 0.0217892 | 0.0108124 | 2.01521 |

The zero-response predictor says `ΔP = 0` and makes no nominal-power prediction.
A model/zero ratio above one means a flat response is more accurate on that
cohort. [Response baseline records](outputs/run8_comparison/response_baselines.csv).

## Final response shape and immediate feedback fitting

For final run 8 replay, Finesse gives strictly negative responses on both ETM
sides in **37/40** designs; the model predicts
**21/40** such pairs. These counts include
tiny responses below 0.1 W and are separate from significant-sign accuracy.
[Final response shape](outputs/run8_comparison/final_response_shape.json).

Round 40 evaluated through the final checkpoint gives:

| Direction | Finesse power (W) | Final NN power (W) | Finesse ΔPower (W) | Final NN ΔPower (W) |
| --- | ---: | ---: | ---: | ---: |
| nominal | 282.094 | 284.172 | 0 | 0 |
| ITM_plus | 282.091 | 284.18 | -0.00311195 | 0.00788699 |
| ITM_minus | 282.091 | 284.161 | -0.00307793 | -0.0110142 |
| ETM_plus | 282.089 | 284.146 | -0.00526232 | -0.0259711 |
| ETM_minus | 282.089 | 284.182 | -0.00531614 | 0.0103347 |

True perturbation cost is **0.00210232 W/m**;
final replay predicts **0.00688721 W/m**.
The original round-40 online record uses checkpoint 39; this replay uses 40.

Across the matching before/after feedback updates, nominal MAE changes
**13.4513 → 11.351 W**, and difference MAE changes
**0.0217482 → 0.023838 W**. These evaluate the newly received
groups and measure immediate fit, not held-out generalization. Original online
beam-traced inputs and saved float32 features can give slightly different tiny
responses. [Per-update records](outputs/run8_training_audit/feedback_updates.csv),
[full training audit](outputs/run8_training_audit/training_audit.json).

## Five-group reconstruction and transfer

The separate local experiments fit rounds **1, 10, 20, 30, 40**, 25 samples,
seed 9302 and 2,000 epochs. Variants share starting weights, normalization,
and optimizer settings within an initialization. Fresh fits use local input
normalization. Warm fits start from the final production checkpoint and retain
production normalization, with prior exposure to their feedback labels.

Diagnostic `paired` uses **λ = 1 with per-row log-power plus signed-difference
loss**. Production uses nominal-only direct power supervision and λ = 10.
Even when λ agrees, these are different training objectives. Diagnostic selection
uses training power MAE / power RMS plus difference MAE / floored difference RMS;
its local difference scale is **1 W**.

| Initialization / normalization | Diagnostic loss | Selected epoch | Power MAE (W) | ΔPower MAE (W) |
| --- | --- | ---: | ---: | ---: |
| Fresh / local normalization | center_focused | 1850 | 5.6312 | 0.552625 |
| Fresh / local normalization | log_smooth_l1 | 0 | 281.148 | 0.0174106 |
| Fresh / local normalization | paired | 1650 | 11.8484 | 0.0171391 |
| Round 40 / production normalization | center_focused | 50 | 0.591357 | 0.0228883 |
| Round 40 / production normalization | log_smooth_l1 | 1850 | 0.0167927 | 0.0179583 |
| Round 40 / production normalization | paired | 1800 | 0.140655 | 0.0035658 |

**1/6 variants select epoch 0**, retaining their initial model.
Inspect absolute and difference errors together; a flat initial NN is not
evidence of successful power fitting.

Only the two fresh diagnostic checkpoints are evaluated without retraining on
the remaining 35 saved feedback groups, 175 power samples:

| Fresh checkpoint | Power MAE (W) | Max power error (W) | ΔPower MAE (W) | Max ΔPower error (W) |
| --- | ---: | ---: | ---: | ---: |
| Fresh center-focused row power | 2.1846e+24 | 9.06983e+25 | 3.33628e+23 | 1.50828e+25 |
| Fresh paired (diagnostic λ = 1) | 6.14957e+26 | 2.52653e+28 | 7.29152e+25 | 3.94543e+27 |

**The fresh diagnostic checkpoints fail catastrophically on transfer.**
The very large numbers are finite saved physical-power predictions, amplified
by exponentiating unconstrained log-power predictions outside the local training
support. These failures belong to the small diagnostic models, separately from
the production online and replay results above.

The largest absolute normalized feature is
**2.3022** within the five training groups,
versus **91.9887** on transfer.
These figures quantify extrapolation relative to the diagnostic normalization.
The zero-response transfer MAE is
**0.0117472 W**.
Transfer labels are excluded from the fresh tiny-fit stage, but remain correlated
with the production PSO collection policy. Local fits from different runs use
different geometries and do not isolate a single global model change.

Evidence: [fresh fits](outputs/run8_five_groups_fresh/summary.csv),
[warm fits](outputs/run8_five_groups_warm/summary.csv),
[normalization support](outputs/run8_five_groups_fresh/normalization_support.json),
[fresh row-power transfer](outputs/run8_transfer_center_focused/metrics.json),
[fresh paired transfer](outputs/run8_transfer_paired/metrics.json),
[transfer baselines](outputs/run8_comparison/local_transfer_baseline.csv).

## Historical context and next step

| Run | λ | Recorded PSO base seed | Best verified cost | Mean verified cost |
| --- | ---: | --- | ---: | ---: |
| Run 5 | 1 | Not recorded | 0.0138547 | 0.0253693 |
| Run 6 | 10 | Not recorded | 0.002754 | 0.00331981 |
| Run 7 | 1 | 1729 | 0.015299 | 0.0244581 |
| Run 8 | 10 | 1729 | 0.00281072 | 0.00471427 |

Only runs 7 and 8 share a recorded PSO schedule. The older rows are context,
not extra controlled replicates. [Historical outcome table](outputs/run8_comparison/runs5_to8_online_summary.csv).

**The matched recorded-seed comparison supports λ = 10 as a better search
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
g-factor feasibility criterion should be a separate experiment.
