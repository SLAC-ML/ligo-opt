# Run 5 surrogate diagnostics

Run 5 tests checkpoint selection while keeping run 4's training objective and
initial data fixed. **It does not improve the saved PSO outcome:** best verified
full cost is **0.0138547**, 34.7% higher
than run 4, and mean verified cost is **0.0253693**,
85.8% higher.
Both rules select the same base epoch, **780**. The rules choose
different epochs in **8/40** run 5 fine-tuning updates.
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
scale remains **8.9252 W**, with delta weight 1.
The data hash, parsed tensors, split, scale, and recorded settings are checked
in the [selection audit](outputs/run5_selection_audit/selection_audit.json).
Source manifests record dirty working trees. No matched PSO random seed/state
is recorded, so identical initial data does not imply identical searches.

The full data audit has **140 groups / 700 samples**:
500 initial and 200 feedback samples, 118 valid fixed-q groups,
and 104 zero-power samples. Initial data retains the same
78 valid and 22 invalid groups; all 40 feedback groups are valid. There are
244 samples in the saved 282.09 ± 0.01 W center band. Zero labels alone
do not identify instability versus a solver failure.
All 25 selected feature checks pass the saved
`rtol=2e-4, atol=0.05` tolerances; these checks use beam tracing, not optical power solves.

Evidence: [full data audit](outputs/run5_audit/audit.json),
[feature reconstruction](outputs/run5_selected_feature_audit/audit.json),
[training audit](outputs/run5_training_audit/training_audit.json).

## Did checkpoint selection actually change the saved models?

The base checkpoints select the same epoch and produce identical predictions.
The independent checkpoint audit records exact state-dictionary equality as
**True**. Changing the selection formula did not
produce a different starting surrogate for PSO.

| Base checkpoint | Selection rule | Saved epoch | All-row power loss at saved epoch | Selection score |
| --- | --- | ---: | ---: | ---: |
| Run 4 | all_row_power_loss | 780 | 0.0214662 | 0.0214662 |
| Run 5 | nominal_delta_loss | 780 | 0.0214662 | 0.0227746 |

For run 5 at epoch 780, the joint score is
**0.0221898 nominal loss +
0.000584829 difference loss =
0.0227746**. The difference term contributes
about 2.57% of that score. The two rules have different formulas;
their raw score sizes should not be used to rank the rules.

All **41** run 5 saved checkpoints are checked against the recorded selection
score and rule-specific minima. The fine-tuning updates where the two rules
would choose different epochs along run 5's realized training trajectory are:

| Round | Power-rule best epoch | Joint-rule best epoch | Actually saved epoch | Power loss at saved epoch | Joint score at saved epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 5 | 5 | 0.0184625 | 0.0208015 |
| 5 | 5 | 1 | 1 | 0.0194846 | 0.0212677 |
| 7 | 5 | 1 | 1 | 0.0186342 | 0.0213073 |
| 14 | 10 | 15 | 15 | 0.0173743 | 0.0192609 |
| 21 | 20 | 15 | 15 | 0.0164314 | 0.0170392 |
| 26 | 10 | 20 | 20 | 0.0158908 | 0.0166161 |
| 28 | 15 | 5 | 5 | 0.0156395 | 0.0165108 |
| 29 | 15 | 10 | 10 | 0.0179725 | 0.0195434 |

These are counterfactual choices among the monitored epochs of the same update,
not a second complete run of the old policy. If a different checkpoint had been
used, later training and PSO geometries could also differ.
[All checkpoint-selection records](outputs/run5_selection_audit/checkpoints.csv).

Among the 8 updates with different winners, the new choice reduces nominal-power
loss in **8/8**, difference loss in **5/8**,
and difference MAE in only **4/8**. The combined score therefore often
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
| Run 4 base | 6.25405 | 0.30074 | 0.110748 | 6/10 |
| Run 5 base | 6.25405 | 0.30074 | 0.110748 | 6/10 |

Only 10 responses in this subset exceed the 0.1 W sign threshold. Its
zero-response baseline has difference MAE **0.039697 W**, while
the saved base model has **0.30074 W**. Selecting by the combined
loss at the original scale has not fixed this initial response problem.

## The actual PSO trajectory performs worse than run 4

The saved full objective is:

`0.5 / nominal_power + 0.5 * sum(abs(ΔPower) / ROC_step)`.

| Run | Best verified cost | Mean verified cost | Last verified cost | Online nominal MAE (W) | Online ΔPower MAE (W) | Significant signs correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Run 4 | 0.0102834 (round 10) | 0.0136565 | 0.0173719 | 2.35021 | 0.0723349 | 32/47 |
| Run 5 | 0.0138547 (round 1) | 0.0253693 | 0.022841 | 2.06423 | 0.144006 | 31/58 |

Run 5's best saved design occurs at round **1**,
with nominal power **281.78 W** at ITM ROC
**-2413.31 m** / ETM ROC **3773.65 m**.
Its original predicted cost is 0.00207634, compared
with verified cost 0.0138547.
At round 40, original online prediction is **0.00210298**
versus true **0.022841**, a ratio of
**10.8613**. Median true/predicted cost ratio
is **10.8367**, versus
6.07976 in run 4.

The selected ITM range is -3562.14 to
-2349.57 m and ETM range is
3773.65 to 3914.77 m.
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
| Run 4 base | 6.14491 | 0.192803 | 0.0221644 | 9/58 |
| Run 5 base | 6.14491 | 0.192803 | 0.0221644 | 9/58 |
| Run 4 round 40 | 1.37203 | 0.126649 | 0.0288662 | 49/58 |
| Run 5 round 40 (replay) | 1.07593 | 0.127542 | 0.0273813 | 50/58 |

On these identical geometries, final run 5 power MAE is 21.6% lower
than final run 4, while difference MAE is 0.7% higher.
Thus nominal/absolute-power improvements do not translate into a clear signed-response
advantage. The models also trained on different feedback histories, so this table
does not isolate checkpoint selection as the cause of their differences.

| Evaluation | Model ΔPower MAE (W) | Zero-response ΔPower MAE (W) |
| --- | ---: | ---: |
| Run 4 base / valid initial validation | 0.30074 | 0.039697 |
| Run 5 base / valid initial validation | 0.30074 | 0.039697 |
| Run 5 base / run5 feedback | 0.192803 | 0.143711 |
| Run 4 final / run5 feedback | 0.126649 | 0.143711 |
| Run 5 final / run5 feedback replay | 0.127542 | 0.143711 |
| Run 5 original online | 0.144006 | 0.143711 |

The baseline predicts zero change; it does not predict nominal power. Run 5's
online difference MAE is close to this baseline. The final replay does better
than the zero-response baseline on its feedback cohort, but substantial response
and cost errors remain. [Response baseline records](outputs/run5_comparison/response_baselines.csv).

For final run 5 replay, significant ETM+ signs are correct in
**40/40** cases,
and ETM− signs in **10/18**.
Neither ITM direction has significant true changes in this feedback cohort.
Finesse decreases in both ETM directions in **14/40** designs;
the final model predicts **0/40** such pairs.
[Final replay response shape](outputs/run5_comparison/final_response_shape.json).

At round 40, final-checkpoint replay gives:

| Direction | Finesse power (W) | Final MLP power (W) | Finesse ΔPower (W) | Final MLP ΔPower (W) |
| --- | ---: | ---: | ---: | ---: |
| nominal | 281.79 | 284.113 | 0 | 0 |
| ITM_plus | 281.764 | 284.108 | -0.0259933 | -0.00543805 |
| ITM_minus | 281.809 | 284.12 | 0.0196944 | 0.00720558 |
| ETM_plus | 281.335 | 284.105 | -0.454517 | -0.00870083 |
| ETM_minus | 281.769 | 284.117 | -0.0202259 | 0.00421456 |

The true perturbation cost is **0.0421332 W/m**;
final replay predicts **0.00235787 W/m**.
Original round-40 online predictions used checkpoint 39 and remain separate
from final-checkpoint replay through checkpoint 40.

Across matching before/after feedback updates, nominal-power MAE changes
**2.06423 → 1.92116 W**, and difference MAE changes
**0.144021 → 0.142239 W**. Original online inputs and reconstructed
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
| Fresh / local scaling | center_focused | 0 | 280.657 | 0.145965 |
| Fresh / local scaling | log_smooth_l1 | 0 | 280.657 | 0.145965 |
| Fresh / local scaling | paired | 1850 | 2.09697 | 0.0132394 |
| Round 40 / original scaling | center_focused | 0 | 1.28564 | 0.129852 |
| Round 40 / original scaling | log_smooth_l1 | 0 | 1.28564 | 0.129852 |
| Round 40 / original scaling | paired | 1900 | 1.23964 | 0.0216887 |

**4 of these six diagnostic variants select epoch 0.** Those entries
retain their initial model and do not show successful row-power training. A nearly
flat, low-power model can score well on differences despite poor absolute power.
Both metrics and the selected epoch must be considered together.

The two fresh checkpoints are evaluated without retraining on the remaining
35 saved feedback groups (175 samples):

| Fresh diagnostic checkpoint | Power MAE (W) | Max power error (W) | ΔPower MAE (W) | Max ΔPower error (W) |
| --- | ---: | ---: | ---: | ---: |
| Fresh row-power | 280.69 | 281.329 | 0.138685 | 0.577242 |
| Fresh paired | 11.0373 | 81.0459 | 0.130458 | 2.83488 |

The zero-response difference MAE on these same transfer groups is
**0.142766 W**. The paired checkpoint's
**0.130458 W** is only
**8.6% lower**.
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
