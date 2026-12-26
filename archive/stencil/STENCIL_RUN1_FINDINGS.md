# Stencil run1: better verified search, unresolved response accuracy

## Main result

**Stencil run1 finds better Finesse-verified designs than pointwise run8 for this recorded PSO seed schedule.**
Best verified cost improves **11.35%**,
and mean verified cost improves **46.90%**.
All 40 rounds finished and every stencil feedback group is a valid five-point fixed-q neighborhood.

The strongest qualification is that **better optimization does not mean accurate signed responses**.
The original online response MAE is **0.005518675 W**, exceeding the **0.003120487 W**
zero-change baseline. The final checkpoint remains worse than that baseline even on its own replayed feedback,
and shared-cohort/grid checks show substantial regional errors. No new training, PSO search, or optical power
simulations were performed for this analysis; beam traces were used to reconstruct production validity.

Open [the executed overview notebook](../../analysis/surrogate_diagnostics/results_overview_stencil_run1.ipynb) for plots, editable round selection,
and complete metric tables. Original trajectory evidence is in [the trajectory summary](../../analysis/surrogate_diagnostics/outputs/stencil_run1_trajectory/summary.json)
and [the round table](../../analysis/surrogate_diagnostics/outputs/stencil_run1_trajectory/online_rounds.csv).

| Metric | Pointwise run8 | Stencil run1 |
| --- | --- | --- |
| Best verified full cost | 0.002810723 | 0.002491834 |
| Round of best verified design | 30 | 1 |
| Mean verified full cost | 0.004714269 | 0.002503181 |
| Median verified full cost | 0.002850441 | 0.002503153 |
| Final verified full cost | 0.002823616 | 0.002501828 |
| Original online power MAE [W] | 13.45324 | 1.460726 |
| Original online nominal-power MAE [W] | 13.45134 | 1.460864 |
| Original online ΔP MAE [W] | 0.02178921 | 0.005518675 |
| Zero-response ΔP MAE on own designs [W] | 0.0108124 | 0.003120487 |
| ΔP MAE / zero-response baseline | 2.015207 | 1.76853 |
| Original online full-cost MAE | 0.003832699 | 0.0004851242 |
| Optimistic predicted costs / 40 | 9 | 11 |

These online accuracy columns use each run's own adaptive designs. They do not isolate architecture accuracy;
the same-cohort comparisons below address that distinction. Zero-response baselines predict ΔP = 0 only,
and do not supply nominal power or a useful optimization policy by themselves.

![Original online costs and powers](../../analysis/surrogate_diagnostics/outputs/stencil_run1_trajectory/online_cost_power.png)

## What was held fixed, and what changed

This is **stencil run1 under `MLP/stencil/`**, independent of the historical pointwise MLP run1.
Pointwise run8 is the λ = 10 reference. Both use the same actual initial HDF5 and manifest hashes,
split seed 9302, 80/20 whole-design split, difference scale **8.925197088131 W**, nominal criterion,
λ = 10, joint checkpoint selection, replay weights, and objective. Both record PSO seed **1729** and
round seeds **1730–1769**, with 20 particles, 100 iterations, and 40 feedback rounds.

| Control compared with pointwise run8 | Matches |
| --- | --- |
| base data sha256 | True |
| initial samples sha256 | True |
| initial graph count | True |
| split seed | True |
| train indices | True |
| validation indices | True |
| delta scale w | True |
| loss config | True |
| checkpoint selection | True |
| base hyperparams | True |
| training settings | True |
| pso settings | True |
| objective settings | True |
| base optimizer updates per epoch | True |

The stencil changes several things together: **two nominal ROC inputs**, **five nominal/odd/even outputs**,
**float64 arithmetic**, input normalization fitted to nominal designs, and whole-group minibatches.
Pointwise run8 has four ROC/q inputs and a float32 scalar network evaluated on each geometry.
Both use a 64×64 SiLU backbone. Row-equivalent grouping preserves 13 base updates per epoch;
each variant executes 13,000 base updates and 25,940 updates across the complete run, including fine-tuning.
Grouping changes minibatch composition and therefore gradients even when the update count matches.

There is no saved float64 pointwise control, and no repeated seed pair here. Attribute the observed difference
to the complete stencil variant for this seed schedule, rather than to output count alone.

| Cohort | Designs | Rows | Complete valid fixed-q designs | Zero-power rows |
| --- | --- | --- | --- | --- |
| All initial data | 100 | 500 | 78 | 104 |
| Initial training | 80 | 400 | 63 | 79 |
| Initial selection holdout | 20 | 100 | 15 | 25 |
| Stencil feedback | 40 | 200 | 40 | 0 |

The initial data include 78 complete valid fixed-q designs and 22 other design groups, including invalid
nominal or partner cases. Complete groups retain their original labels during training. Production validity
is traced independently; saved zero labels are not used as an oracle for inference feasibility.

![Initial design and feedback coverage](../../analysis/surrogate_diagnostics/outputs/stencil_run1_notebook/initial_design_coverage.png)

## Best design and the search trajectory

The best verified design was found in **round 1 using the base model**, before any feedback fine-tuning:

| Quantity | Value |
| --- | --- |
| ITM ROC | -2572.854884122 m |
| ETM ROC | 2647.875023767 m |
| Finesse nominal power | 282.094110942712 W |
| Finesse full cost | 0.002491833946 |
| Original NN full cost | 0.003692136947 |
| Nominal G | 0.280999953 |

No later round improves the best verified cost. All 40 designs stay within ITM
**-2626.377 to -2565.962 m**, ETM
**2563.398 to 2647.875 m**, and nominal
**G = 0.281000–0.305563**.
All five geometries are stable in every feedback group. This is a consistently good, narrow search basin;
the saved rounds do not demonstrate exploration or a continuous global optimum.

![Selected ROC trajectories](../../analysis/surrogate_diagnostics/outputs/stencil_run1_trajectory/online_geometry.png)

## Signed response accuracy and the odd/even heads

For each mirror, the stencil decodes **ΔP+ = b + a** and **ΔP− = b − a**, where a is odd and b is even.
The true responses in this visited region are almost symmetric: odd components are only a few µW,
whereas each power drop is about 3 mW. The NN adds much larger spurious odd responses.

| Mirror | True both-sided decreases | Online NN both-sided decreases | True mean abs(odd) [µW] | NN mean abs(odd) [µW] |
| --- | --- | --- | --- | --- |
| ITM | 40/40 | 21/40 | 3.586042 | 4172.528 |
| ETM | 40/40 | 13/40 | 3.625478 | 2856.411 |

All 160 true online differences are negative and exceed 0.001 W in magnitude. NN signs are correct for
**93/160 = 58.125%**. The older 0.1 W significance threshold has **zero qualifying responses** here,
so its sign accuracy is unavailable, not evidence of success. The report also records the 0.0001 W threshold.

The cost uses absolute response magnitudes. For a mirror,
`|b+a| + |b−a| = 2 max(|a|, |b|)`. A model can find a low-cost basin while predicting the wrong signs
or asymmetry. Explicit response outputs remove the need to subtract separately learned absolute powers,
but do not guarantee that the small response function is fitted accurately.

![Original online signed responses](../../analysis/surrogate_diagnostics/outputs/stencil_run1_trajectory/online_responses.png)

## Same-design comparisons

### The same 15 valid fixed-q initial validation designs

These 75 rows and 60 responses are identical for every checkpoint below. They were excluded from
weight updates but repeatedly used for checkpoint selection, so they are a selection holdout rather than
an untouched final test set. All rows have independent successful production beam traces.

| Checkpoint | Power MAE [W] | ΔP MAE [W] | Zero ΔP MAE [W] | ΔP / zero | Full-cost MAE |
| --- | --- | --- | --- | --- | --- |
| Stencil base | 21.43597 | 0.4455989 | 0.03969696 | 11.22501 | 0.09608821 |
| Stencil final | 18.2995 | 0.501447 | 0.03969696 | 12.63187 | 0.1049223 |
| Pointwise run8 base | 35.92164 | 0.4837941 | 0.03969696 | 12.18718 | 0.1041654 |
| Pointwise run8 final | 28.09062 | 0.4842806 | 0.03969696 | 12.19944 | 0.1063042 |

The stencil has better power calibration on these designs than pointwise run8, but response errors remain
about 11–13 times the zero-response baseline. Stencil response MAE worsens from base to final while power MAE improves.
This separates nominal-power fitting from the response accuracy that the sensitivity objective requires.

### Both saved feedback cohorts, evaluated separately

| Shared feedback cohort | Checkpoint | Power MAE [W] | ΔP MAE [W] | ΔP / zero | Seen by this checkpoint? |
| --- | --- | --- | --- | --- | --- |
| Stencil run1: 40 designs | Stencil base | 2.176861 | 0.04503281 | 14.43134 | No feedback-label fitting |
| Stencil run1: 40 designs | Stencil final | 1.762524 | 0.01247322 | 3.997202 | Yes, own feedback replay |
| Stencil run1: 40 designs | Pointwise run8 base | 1.415522 | 0.4131274 | 132.392 | No feedback-label fitting |
| Stencil run1: 40 designs | Pointwise run8 final | 4.704436 | 0.4127294 | 132.2644 | No feedback-label fitting |
| Pointwise run8: 40 designs | Stencil base | 10.89407 | 0.257235 | 23.79075 | No feedback-label fitting |
| Pointwise run8: 40 designs | Stencil final | 6.099236 | 0.293859 | 27.17797 | No feedback-label fitting |
| Pointwise run8: 40 designs | Pointwise run8 base | 14.10917 | 0.03875152 | 3.58399 | No feedback-label fitting |
| Pointwise run8: 40 designs | Pointwise run8 final | 11.16934 | 0.03317295 | 3.068048 | Yes, own feedback replay |

On stencil run1's neighborhood, the stencil is much more accurate than the pointwise model in ΔP, even
before its own feedback updates. On run8's neighborhood, the pointwise model has much smaller ΔP errors.
This is a **regional advantage**, not a uniform improvement. Adaptive cohorts are correlated and occupy
different parts of the ROC space. Own final-feedback results include all those labels in replay.

![Shared-cohort model comparisons](../../analysis/surrogate_diagnostics/outputs/stencil_run1_notebook/shared_cohort_metrics.png)

## What fine-tuning actually accomplished

Each row below evaluates the same newly chosen design before its update, after that update, and finally
with round40. The pre/post aggregate averages one design per round. Stencil float64 inference reproduces
the original online response errors; pointwise replay has small CPU/batch numerical differences.

| Stencil evaluation on each chosen feedback design | Nominal MAE [W] | ΔP MAE [W] | Full-cost MAE |
| --- | --- | --- | --- |
| Before its own update | 1.460864 | 0.005518675 | 0.0004851242 |
| Immediately after its own update | 1.447175 | 0.007193112 | 0.0009389071 |
| Final model revisits all 40 designs (exposed replay) | 1.75984 | 0.01247322 | 0.002353292 |

Immediate fine-tuning improves nominal error on **18/40**
designs, response error on **17/40**, and full-cost error on
**14/40**. The average response and cost errors get worse
after the corresponding update. The final model's own-feedback ΔP MAE is
**0.01247322 W**, or **3.997202×** the zero baseline.
It predicts both-sided ETM decreases for **0/40** designs, compared
with **40/40** in Finesse. These are final-checkpoint replay counts;
the original online ETM count is 13/40 and should not be confused with them.

At the original best design, the final model predicts cost
**0.01297658**, while its verified cost remains
**0.002491834**. Final-checkpoint re-ranking therefore does not replace the archived
Finesse ranking or prove that training retained the best design's correct response.

![Round1 original predictions](../../analysis/surrogate_diagnostics/outputs/stencil_run1_notebook/selected_round_1_online_response.png)

![Final model revisits round1](../../analysis/surrogate_diagnostics/outputs/stencil_run1_notebook/selected_round_1_final_response_replay.png)

Full per-update evidence is in [the pre/post table](../../analysis/surrogate_diagnostics/outputs/stencil_run1_checkpoints/feedback_pre_post.csv).
[Later-feedback transfer](../../analysis/surrogate_diagnostics/outputs/stencil_run1_checkpoints/feedback_transfer.csv) evaluates each stage on
later adaptive designs whose labels it had not yet seen; these remain spatially correlated adaptive data,
not independent random test designs.

## Training, checkpoint selection, and scale

All 41 stencil checkpoints preserve the original split, training-only normalization, λ, scale,
replay chronology, row-equivalent update budget, and newest-group weight 100. Their selected epochs
match the saved joint-score minima. Selection differs from the all-row power-loss minimum at stages
**[0, 3, 4, 6, 21, 22, 29, 30, 31, 32, 36]**, where 0 denotes base training. This compares recorded selection-rule minima;
alternative-epoch weights and a counterfactual full run are not available.

| Run | Selected base epoch | All-row power minimum epoch | Nominal validation loss | 10 × Δ validation loss | Joint selection score | Δ fraction |
| --- | --- | --- | --- | --- | --- | --- |
| Stencil run1 | 260 | 975 | 1.22575 | 0.04962679 | 1.275376 | 3.89% |
| Pointwise run8 | 780 | 780 | 0.04455767 | 0.0155581 | 0.06011577 | 25.88% |

The base stencil selects epoch 260. Its full 20-design raw validation power MAE is
**55.02223 W**; applying production feasibility reduces this to
**16.07697 W**. Raw training/checkpoint scores include invalid-design labels,
whereas production rejects invalid geometries. Neither figure should be silently substituted for the other.

The selected stencil base score is dominated by nominal loss: the weighted response term supplies only
**3.89%** of the joint score. Applying the same criterion
to its original online predictions gives mean nominal loss **0.04733338** versus weighted response
loss **4.172427e-06**, or **0.0088%**
of their mean joint loss. This is a diagnostic on the online predictions, not a new selection rule.
A 3.12 mW response divided by 8.925 W is about 0.00035, and Smooth-L1 is quadratic at that scale.
This provides a concrete reason to test response scaling rather than assuming λ = 10 makes plateau
responses sufficiently important.

The reference model uses float32. Its original CUDA device and 32-row validation batches reproduce
all 41 saved selection scores exactly. Matching those batches on CPU gives absolute score drift up to
6.25e-6. The smallest recorded runner-up score gap is 9.32e-5; unsaved epoch weights are unavailable
for additional comparisons.
See [the checkpoint audit](../../analysis/surrogate_diagnostics/outputs/stencil_run1_checkpoints/checkpoint_audit.csv) and
[its summary](../../analysis/surrogate_diagnostics/outputs/stencil_run1_checkpoints/summary.json) for exact residuals and device/batching policy.

![Base training histories and chosen epochs](../../analysis/surrogate_diagnostics/outputs/stencil_run1_notebook/base_training_histories.png)

## Cached 50×50 grid: good basin, poor broad cost calibration

The existing complete Finesse grid has **1997 finite costs** and **503 infinite costs**, with the same
detector, full-cost weights, and 0.0033 perturbation fraction. Its best sampled cost is
**0.002462142438**, at ITM **-2756.448980 m**, ETM **2714.387755 m**.
Stencil run1's best verified cost is **1.206% higher**.
The discrete grid minimum is not a continuous global optimum.

| Selection | ITM ROC [m] | ETM ROC [m] | NN full cost | Cached Finesse full cost |
| --- | --- | --- | --- | --- |
| Cached grid minimum | -2756.449 | 2714.388 | — | 0.002462142 |
| Base NN grid minimum | -2591.143 | 2663.367 | 0.004652082 | 0.002484331 |
| Final NN grid minimum | -2591.143 | 2561.327 | 0.004831657 | 0.002510271 |

Both stencil models place their coarse-grid predicted minimum in a genuinely good region. That does
not imply that their cost surfaces are calibrated away from that small basin:

| Stencil checkpoint | Finite-cost comparisons | Invalid predictions on 1997 true-finite points | Full-grid cost MAE | Core cost MAE (true C < 0.003) | Median abs(predicted−true) / true |
| --- | --- | --- | --- | --- | --- |
| Base | 1997 | 0 | 0.4083015 | 0.07835098 | 17.28196 |
| Final | 1991 | 6 | 0.4270313 | 0.08111466 | 19.88115 |

The last column is **absolute cost error divided by true cost**, not a predicted/true cost ratio.
There are 697 sampled points with true cost below 0.003; broad response errors remain large even there.
At the cached grid optimum, the base predicts **0.0197218**
and the final model **0.02591267**,
both substantially above the cached **0.002462142**.

The 2500-point inference uses an **analytic G validity guard** for the nominal and four partner geometries.
All **12 selected native beam-trace/cost-adapter spot checks agree**, but those
spot checks are not a full native trace audit of all grid points. The cache lacks a complete optical-model/source
hash, so this comparison has less complete provenance than the saved run artifacts. It is a retrospective
calibration diagnostic, with no asserted spatial independence from training locations.

![Cached true cost versus stencil predictions](../../analysis/surrogate_diagnostics/outputs/stencil_run1_grid/overview.png)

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

- [Experiment controls](../../analysis/surrogate_diagnostics/outputs/stencil_run1_trajectory/controls.json)
- [Trajectory summary](../../analysis/surrogate_diagnostics/outputs/stencil_run1_trajectory/summary.json)
- [Compact run comparison](../../analysis/surrogate_diagnostics/outputs/stencil_run1_trajectory/comparison_metrics.csv)
- [Original online rounds](../../analysis/surrogate_diagnostics/outputs/stencil_run1_trajectory/online_rounds.csv)
- [Checkpoint audit summary](../../analysis/surrogate_diagnostics/outputs/stencil_run1_checkpoints/summary.json)
- [Checkpoint checks](../../analysis/surrogate_diagnostics/outputs/stencil_run1_checkpoints/checkpoint_audit.csv)
- [All same-cohort accuracy summaries](../../analysis/surrogate_diagnostics/outputs/stencil_run1_checkpoints/cohort_metrics.csv)
- [Per-update response comparisons](../../analysis/surrogate_diagnostics/outputs/stencil_run1_checkpoints/feedback_pre_post.csv)
- [Later adaptive-feedback comparisons](../../analysis/surrogate_diagnostics/outputs/stencil_run1_checkpoints/feedback_transfer.csv)
- [Feature support](../../analysis/surrogate_diagnostics/outputs/stencil_run1_checkpoints/support.csv)
- [Cached-grid summary and limitations](../../analysis/surrogate_diagnostics/outputs/stencil_run1_grid/summary.json)
- [Native grid spot checks](../../analysis/surrogate_diagnostics/outputs/stencil_run1_grid/native_guard_spotchecks.csv)
- [Derived interpretation metrics](../../analysis/surrogate_diagnostics/outputs/stencil_run1_report/interpretation_metrics.json)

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
