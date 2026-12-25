# Run 6 surrogate diagnostics

Increasing the signed-difference weight from **λ = 1 to λ = 10** coincides with
a much better saved optimization result: best Finesse-verified full cost is
**0.002754**, 80.1% lower
than run 5, and mean verified cost is **0.00331981**,
86.9% lower.
The best design is round **5**, with
**282.094 W** nominal power.

**This is an optimization success for this trajectory, with mixed surrogate accuracy.**
On the identical valid initial-validation designs, power MAE worsens
**6.25405 → 35.9216 W**, and signed-difference MAE worsens
**0.30074 → 0.483794 W**.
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
The fixed initial-training scale stays **s = 8.92519708813 W**.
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

There are **140 groups / 700 samples**: 500 initial and
200 feedback samples, **118 valid fixed-q groups**,
**104 zero-power labels**, and 423 samples in the
282.09 ± 0.01 W center band. The initial data retain 78 valid and 22 invalid-q
groups; all 40 feedback groups have valid fixed q.
All **25 selected feature reconstructions** pass the
saved `rtol=2e-4, atol=0.05` tolerances. These use beam tracing without power solves.
Zero labels alone do not identify a lock/solver failure versus instability.

Evidence: [data audit](outputs/run6_audit/audit.json),
[feature reconstruction](outputs/run6_selected_feature_audit/audit.json),
[normalization controls](outputs/run6_selection_audit/normalization_controls.json),
[training audit](outputs/run6_training_audit/training_audit.json).

## Training and checkpoint selection

Both base runs select epoch **780**, but the trained model
tensors differ. Equal epoch numbers do not imply equal weights after changing
the objective. All 41 run 6 checkpoints are checked against their saved
selection rule, score, and recorded minima.

| Base checkpoint | λ | Saved epoch | Nominal loss | Raw difference loss | Weighted difference loss | Joint selection score | Difference share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Run 5 | 1 | 780 | 0.0221898 | 0.000584829 | 0.000584829 | 0.0227746 | 2.57% |
| Run 6 | 10 | 780 | 0.0445577 | 0.00155581 | 0.0155581 | 0.0601158 | 25.88% |

The difference share uses **λ × raw difference loss / joint score**.
The raw combined scores above have different definitions at different λ and
should not be used as a common cross-run accuracy metric.
`validation_loss` and `best_validation_loss` still mean all-row power loss.
Actual selection uses `selection_score`, `best_selection_score`, and `best_epoch`.
The notebook plots both the historical power loss and the weighted joint objective.

Within run 6's realized fine-tuning histories, joint selection and all-row power
selection prefer different epochs in **3/40** updates.
[Every saved checkpoint and component](outputs/run6_selection_audit/checkpoints.csv),
[power-rule versus joint-rule choices](outputs/run6_selection_audit/changed_winners.csv).
These local alternative rankings do not recreate an entire run under another
training loss; unchosen weights and their later adaptive searches are unavailable.

More directly, re-ranking run 6's recorded history rows with `nominal + 1 × delta`
or `nominal + 10 × delta` gives **the same winning epoch in all
41 stages**, including base training. Thus the new
λ does not change the winning epoch among these recorded candidates; it changes
the training trajectory that generated the candidates. This does not reconstruct
training with λ = 1, and it cannot inspect unrecorded epoch scores.
[Within-history weight comparison](outputs/run6_selection_audit/weight_rule_minima.csv).

## Matched initial validation worsens

Both base models are evaluated on the same **15 valid fixed-q validation designs**,
75 power samples and 60 signed responses. These whole designs were excluded
from weight updates, but validation was used for checkpoint selection, so this
is not an independent test. Only 10 true responses exceed the 0.1 W sign threshold.

| Base checkpoint | Power MAE (W) | ΔPower MAE (W) | Perturbation-cost MAE (W/m) | Significant signs correct |
| --- | ---: | ---: | ---: | ---: |
| Run 5 base, λ = 1 | 6.25405 | 0.30074 | 0.110748 | 6/10 |
| Run 6 base, λ = 10 | 35.9216 | 0.483794 | 0.208587 | 8/10 |

Run 6's valid-design power MAE is **474.4% higher**,
and difference MAE is **60.9% higher**.
The zero-response baseline is **0.039697 W**,
well below either base model's difference MAE. The 8/10
sign count is based on a small subset and does not offset the magnitude errors.

The large power MAE includes severe held-out overshoots:

| Valid initial design | Finesse nominal power (W) | Run 5 base prediction (W) | Run 6 base prediction (W) |
| --- | ---: | ---: | ---: |
| base:18 | 281.418 | 242.498 | 532.602 |
| base:27 | 282.002 | 262.993 | 501.75 |

The NN has no output cap at the observed power plateau. These predictions
illustrate why a good search outcome does not establish broad absolute-power
calibration. [Initial validation predictions](outputs/run6_comparison/run6_base_on_initial/predictions.csv).

Production selection includes all 20 validation designs, including five invalid-q
groups. Keeping them in the evaluation also gives worse power and difference MAE:

| Full original validation | Power MAE (W) | ΔPower MAE (W) | Perturbation-cost MAE (W/m) | Significant signs correct |
| --- | ---: | ---: | ---: | ---: |
| Run 5 base / all 20 validation designs | 4.74141 | 0.225904 | 0.110748 | 6/10 |
| Run 6 base / all 20 validation designs | 26.9427 | 0.362939 | 0.208587 | 8/10 |

The valid-design subset is reported separately to make its fixed-q responses
physically interpretable; invalid groups were retained in production training and
selection. [Matched metrics](outputs/run6_comparison/comparison.json).

## The saved PSO trajectory finds much better designs

The full saved cost is `0.5 / nominal_power + 0.5 * sum(abs(ΔPower) / ROC_step)`.
Lower is better. Every online cost is reconstructed from the original powers,
exact ROC steps, and objective weights, and checked against the saved value.

| Run | Best verified cost | Mean verified cost | Last verified cost | Online nominal MAE (W) | Online ΔPower MAE (W) | Significant signs correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Run 5 | 0.0138547 (round 1) | 0.0253693 | 0.022841 | 2.06423 | 0.144006 | 31/58 |
| Run 6 | 0.002754 (round 5) | 0.00331981 | 0.00284367 | 5.32392 | 0.0138553 | 0/0 |

Run 6's best saved design is **round 5**, at ITM ROC
**-2221.37 m** and ETM ROC **2586.82 m**.
Its nominal power is **282.094 W**, and verified cost is
**0.002754**, compared with original predicted cost
0.0141191. Keep this Finesse-verified best design
alongside the last-round design; round 40 is not the minimum.

The median true/predicted cost ratio changes from
**10.8367** in run 5 to
**0.883051** in run 6.
Run 5 was strongly optimistic on its chosen designs. Run 6's round-40 original
prediction is **0.00581202**, versus true
**0.00284367**. A median near one does not imply small errors
at every point or accurate response signs.

Run 6 nominal-power MAE is affected by a large error at round **2**:
the NN predicts **453.081 W** versus
**281.415 W** true power. Excluding that single round gives
nominal MAE **1.05875 W** across the other 39 rounds;
the headline table retains all rounds. This outlier confirms a remaining
absolute-power failure despite the improved verified designs.

![Original online costs and nominal powers](outputs/run6_comparison/online_cost_and_power.png)

Each plot column has its own y-axis range.
Run 6 explores ETM ROCs 2571.4–3749.92 m,
versus 3773.65–3914.77 m in run 5.
These trajectory averages compare different selected geometries, not model
errors on a controlled common cohort. [Original online records](outputs/run6_comparison/online_rounds.csv).

## Response errors improve locally, but remain worse than zero response

Online difference MAE changes **0.144006 → 0.0138553 W**,
while the cohort's mean true absolute response changes
**0.143711 → 0.00601422 W**.
Run 6 visits much flatter true responses, which itself lowers the error of
a near-flat predictor. **None of its 160 true feedback responses exceeds 0.1 W**;
sign accuracy at that threshold is undefined, rather than 0% or 100%.

All four checkpoints below are evaluated on the identical 40 run 6 feedback
designs. Run 6's final checkpoint has trained on them; its score is replay fit.
Run 5's checkpoints did not train on these feedback labels, although the
geometries were adaptively selected by run 6.

| Checkpoint on run 6 feedback | Power MAE (W) | ΔPower MAE (W) | Perturbation-cost MAE (W/m) | Significant signs correct |
| --- | ---: | ---: | ---: | ---: |
| Run 5 base | 2.93018 | 0.300127 | 0.156119 | 0/0 |
| Run 6 base | 4.83126 | 0.0326776 | 0.0138081 | 0/0 |
| Run 5 round 40 | 1.19188 | 0.359816 | 0.184544 | 0/0 |
| Run 6 round 40 (replay) | 3.8216 | 0.0290201 | 0.0123074 | 0/0 |

On identical run 6 geometries, final run 6 difference MAE is
**91.9% lower** than final run 5, while its
power MAE is **220.6% higher**.
The different adaptive training histories prevent assigning all final-checkpoint
differences solely to λ. The base-checkpoint comparison removes feedback exposure
as a difference, but still reflects training with different λ.

To check whether that improvement extends beyond run 6's flat-response region,
both runs' base and final checkpoints are also evaluated on **both** saved
feedback cohorts:

| Saved feedback cohort | Checkpoint | Power MAE (W) | ΔPower MAE (W) | Trained on this feedback cohort? |
| --- | --- | ---: | ---: | --- |
| Run 5 | Run 5 base | 6.14491 | 0.192803 | No |
| Run 5 | Run 5 round40 | 1.07593 | 0.127542 | Yes |
| Run 5 | Run 6 base | 54.3164 | 0.438636 | No |
| Run 5 | Run 6 round40 | 54.7306 | 0.414619 | No |
| Run 6 | Run 5 base | 2.93018 | 0.300127 | No |
| Run 6 | Run 5 round40 | 1.19188 | 0.359816 | No |
| Run 6 | Run 6 base | 4.83126 | 0.0326776 | No |
| Run 6 | Run 6 round40 | 3.8216 | 0.0290201 | Yes |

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
| Run 5 base / matched valid initial validation | 0.30074 | 0.039697 | 7.57589 |
| Run 6 base / matched valid initial validation | 0.483794 | 0.039697 | 12.1872 |
| Run 6 base / run6 feedback | 0.0326776 | 0.00601422 | 5.43339 |
| Run 5 final / run6 feedback | 0.359816 | 0.00601422 | 59.8276 |
| Run 6 final / run6 feedback replay | 0.0290201 | 0.00601422 | 4.82525 |
| Run 5 original online / own feedback | 0.144006 | 0.143711 | 1.00205 |
| Run 6 original online / own feedback | 0.0138553 | 0.00601422 | 2.30376 |

The zero-response baseline predicts `ΔP = 0`; it makes no nominal-power prediction.
On run 6 feedback, it beats both original online predictions and final replay.
The ratio therefore prevents a small error in watts from being mistaken for
learned response accuracy. [Baseline evidence](outputs/run6_comparison/response_baselines.csv).

Strictly negative Finesse responses occur on both ETM sides for
**39/40** designs; the final model predicts
**8/40** such pairs. These counts include tiny
responses below the sign threshold and should not be read as significant-sign
accuracy. [Replay response shape](outputs/run6_comparison/final_response_shape.json).

For round 40, final-checkpoint replay gives:

| Direction | Finesse power (W) | Final NN power (W) | Finesse ΔPower (W) | Final NN ΔPower (W) |
| --- | ---: | ---: | ---: | ---: |
| nominal | 282.094 | 281.902 | 0 | 0 |
| ITM_plus | 282.091 | 281.916 | -0.00311608 | 0.0140298 |
| ITM_minus | 282.091 | 281.886 | -0.00308097 | -0.0157826 |
| ETM_plus | 282.089 | 281.871 | -0.00540871 | -0.0306202 |
| ETM_minus | 282.089 | 281.919 | -0.00546588 | 0.0169977 |

The true perturbation cost is **0.00214242 W/m**,
versus final replay prediction **0.00975913 W/m**.
This replay uses checkpoint 40; the original round-40 online evaluation used
checkpoint 39. Across matching before/after feedback updates, nominal MAE changes
**5.32393 → 3.86333 W**, and difference MAE changes
**0.0138375 → 0.0175057 W**. These are fits to each newly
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
term and λ = 10. Its training-only difference scale is **1 W**.
Diagnostic selection uses training power MAE / power RMS plus difference MAE /
floored difference RMS. It is a local reconstruction diagnostic, not an isolated
λ = 1 versus λ = 10 test and not a validation-selected production replacement.

| Initialization / normalization | Diagnostic loss | Selected epoch | Power MAE (W) | ΔPower MAE (W) |
| --- | --- | ---: | ---: | ---: |
| Fresh / local normalization | center_focused | 1450 | 1.30058 | 0.447253 |
| Fresh / local normalization | log_smooth_l1 | 0 | 281.142 | 0.0366017 |
| Fresh / local normalization | paired | 2000 | 33.5932 | 0.0398187 |
| Round 40 / production normalization | center_focused | 0 | 0.163093 | 0.016732 |
| Round 40 / production normalization | log_smooth_l1 | 2000 | 0.0096199 | 0.0105001 |
| Round 40 / production normalization | paired | 1450 | 0.131888 | 0.00310165 |

**2/6 variants retain epoch 0.** Those rows retain their initial
model. A nearly flat low-power NN can have a small response error while its
absolute power is wrong. The warm paired fit demonstrates local reconstruction
of these five known groups, with prior production exposure to their labels.

The two fresh checkpoints are evaluated without further training on the other
35 saved feedback groups, 175 samples:

| Fresh diagnostic checkpoint | Power MAE (W) | Max power error (W) | ΔPower MAE (W) | Max ΔPower error (W) |
| --- | ---: | ---: | ---: | ---: |
| Fresh center-focused row power | 7.64485e+123 | 4.09091e+125 | 3.57119e+123 | 1.66202e+125 |
| Fresh paired (diagnostic λ = 1) | 4.33637e+86 | 2.56139e+88 | 1.38673e+86 | 1.14789e+88 |

**Both fresh local-normalization models fail catastrophically on transfer.**
The very large numbers are finite saved predictions after transforming log-power
back to watts; they are not missing values or plotting placeholders. Fitting
five designs and their narrow feature scales does not constrain the rest of the
saved cohort. The zero-response transfer MAE is only
**0.00626482 W**.
The selected training groups occupy a narrow cluster: their largest absolute
normalized feature is 2.35, while transfer
reaches **191 local standard deviations**.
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
