# Stencil run3: stability enforced, no verified search improvement

## Main result

**The all-five g-factor policy worked as a geometric constraint, but filtering training and search did not improve the best Finesse-verified design on this seed schedule.**
Run3's best full cost is **0.002573588077**, in **round 14**:
**3.031% higher than run2** and **3.281% higher than run1**.
Mean verified cost is **5.885% higher than run2**.
Run1's round1 design remains the best verified online candidate and already satisfies the new all-five rule.

The surrogate results are mixed. Original online signed-response MAE drops to
**4.146 mW**, but the same designs' zero-response baseline is
**4.176 mW**: only
**0.73% better than predicting no change**.
On the same fifteen stable validation designs, the final model's response MAE is
**51.96% worse than run2**, and nominal-power MAE is **72.03% worse**.
Stable-grid mean cost error improves, while the final model's median relative error and preferred grid minimum worsen.
This supports keeping the hard stability constraint when required, without treating stable-only training as an established accuracy improvement.

All forty feedback rounds finished. This analysis reads saved labels and checkpoints, runs NN inference and
beam traces, and reuses the existing cached Finesse grid. It launches no training, PSO, or new power solves.
Open [the executed overview notebook](../../analysis/surrogate_diagnostics/results_overview_stencil_run3.ipynb) for editable round inspection and complete evidence.

| Metric | Stencil run1 | Stencil run2 | Stencil run3 |
| --- | --- | --- | --- |
| Best Finesse-verified full cost | 0.002491834 | 0.002497888 | 0.002573588 |
| Round of best verified design | 1 | 27 | 14 |
| Mean verified full cost | 0.002503181 | 0.002520762 | 0.002669101 |
| Median verified full cost | 0.002503153 | 0.002517719 | 0.002611543 |
| Final verified full cost | 0.002501828 | 0.002522863 | 0.002575969 |
| Original online nominal-power MAE [W] | 1.460864 | 1.536195 | 2.255487 |
| Original online all-row power MAE [W] | 1.460726 | 1.536027 | 2.255194 |
| Original online signed ΔP MAE [W] | 0.005518675 | 0.006748827 | 0.004145759 |
| Zero-response ΔP MAE on own designs [W] | 0.003120487 | 0.003188502 | 0.004176239 |
| ΔP MAE / zero-response MAE | 1.76853 | 2.116614 | 0.9927015 |
| Original online full-cost MAE | 0.0004851242 | 0.001010133 | 0.0003627413 |
| Optimistic original cost predictions / 40 | 11 | 0 | 31 |

Online metrics use each run's own adaptively selected geometries; they are not paired accuracy comparisons.
The same-label validation and feedback comparisons below address that distinction.

![Original online costs and errors](../../analysis/surrogate_diagnostics/outputs/stencil_run3_trajectory/online_cost_power.png)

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

| Initial cohort | Designs | Rows | Zero-power rows |
| --- | --- | --- | --- |
| initial all | 100 | 500 | 104 |
| initial train stable | 63 | 315 | 0 |
| initial validation stable | 15 | 75 | 0 |
| initial train excluded | 17 | 85 | 79 |
| initial validation excluded | 5 | 25 | 25 |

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
| Round / producing checkpoint stage | 14 / 13 |
| ITM ROC | -2651.595379128 m |
| ETM ROC | 2374.358885816 m |
| Nominal Finesse power | 282.094110933331 W |
| Nominal predicted power | 279.255863950859 W |
| Verified full cost | 0.002573588077 |
| Original predicted full cost | 0.002229934707 |
| All-five G range | 0.342181625–0.348965831 |

All **200 run3 feedback geometries** pass the strict rule, and their saved powers, exact ROC steps, and
fixed q match the original records. No post-hoc zero-power oracle is used to establish that agreement.
Run1 and run2 also happened to choose all-five-stable geometries in all forty saved rounds.
Thus this comparison does not demonstrate an observed reduction in unstable selected candidates.

Retain **run1, round1**, ITM **−2572.854884122 m**, ETM **2647.875023767 m**,
with verified full cost **0.002491833946**. Its all-five G range is approximately
**0.278258–0.283760**; the new gate does not rule it out.

Run3's final checkpoint replays that run1 best with predicted cost
**0.01038006**, and its own round14 best with predicted cost
**0.003109195**. Neither changes the verified ranking.
The own-best replay includes fitting exposure; the cross-run design is label-unseen but adaptively chosen.

![Chosen geometry trajectories](../../analysis/surrogate_diagnostics/outputs/stencil_run3_trajectory/online_geometry.png)

## Response direction, magnitude, and nominal power

| Metric | Run1 | Run2 | Run3 |
| --- | --- | --- | --- |
| Correct signs at \|true ΔP\| > 0.0001 W | 93/160 | 155/160 | 107/160 |
| NN predicts both ITM perturbations lower power / 40 | 21 | 39 | 15 |
| NN predicts both ETM perturbations lower power / 40 | 13 | 36 | 23 |
| ITM odd-response MAE [mW] | 4.173128 | 5.306837 | 2.926268 |
| ETM odd-response MAE [mW] | 2.85594 | 7.997024 | 2.116505 |
| ITM even-response MAE [mW] | 4.775932 | 3.721541 | 2.616699 |
| ETM even-response MAE [mW] | 4.922877 | 5.115879 | 3.851271 |

All 160 original true responses in each trajectory are negative. A predictor that always chooses a
negative sign would score 100% here, so sign accuracy alone is a weak diagnostic. At the older 0.1 W
significance threshold no online response qualifies. The 0.0001 W threshold resolves all 160 responses.

Run3's lower online response MAE does not establish broadly correct response physics: it is only
**0.9927×** the zero-response baseline, and its signs are
less accurate than run2's. The nominal prediction error rises from run2's
**1.536 W** to **2.255 W**.
Actual nominal powers remain near 282.09411 W across the run3 trajectory.

Run3's first ten versus last ten rounds show response MAE falling from
**5.118 to 3.367 mW**,
while nominal MAE rises from **1.546 to
3.285 W**. The original predicted full cost is optimistic
in **31/40 rounds**; the median true/predicted ratio is **1.0998**.
These trends show a response/nominal tradeoff on changing designs, not an isolated causal measurement.
The objective uses absolute response magnitudes; good magnitude cost can coexist with incorrect signs.

![Original online signed responses](../../analysis/surrogate_diagnostics/outputs/stencil_run3_trajectory/online_responses.png)

## Same fifteen stable validation designs

All six checkpoints below predict the same 75 rows and sixty signed responses. These designs were
excluded from weight fitting, but repeatedly used for checkpoint selection; they are a selection holdout,
not an untouched final test. Run3 excludes five additional original validation groups from selection.
The other models' metrics below use the same fifteen-design stable subset for a fair comparison.

| Checkpoint | Nominal MAE [W] | All-row MAE [W] | ΔP MAE [W] | ΔP / zero baseline | Full-cost MAE |
| --- | --- | --- | --- | --- | --- |
| Run1 base | 21.42456 | 21.43597 | 0.4455989 | 11.22501 | 0.09608821 |
| Run1 final | 18.30404 | 18.2995 | 0.501447 | 12.63187 | 0.1049223 |
| Run2 base | 4.381878 | 4.383682 | 0.1109991 | 2.796162 | 0.02055757 |
| Run2 final | 2.608809 | 2.617174 | 0.1057599 | 2.664182 | 0.02044518 |
| Run3 base | 9.366627 | 9.371191 | 0.1076736 | 2.71239 | 0.02102038 |
| Run3 final | 4.487956 | 4.498393 | 0.1607109 | 4.048443 | 0.02723704 |

The shared zero-response MAE is **0.039696965 W**. Run3 base response MAE is slightly better than run2
base, but nominal-power error is substantially larger. After feedback, run3's response MAE grows to
**0.160710905 W**, versus run2 final's **0.105759940 W**, and is **4.0484×** the flat-response baseline.
Its full-cost MAE also increases. Removing unstable groups has not solved valid-domain response fitting.

The excluded five validation groups are reported separately as out-of-domain extrapolation. Raw NN
outputs can be inspected there, but run3 production rejects the groups and makes no power prediction.
NaN exclusion sentinels and infinite costs are not counted as accurate zero-power predictions.

![Common validation metrics](../../analysis/surrogate_diagnostics/outputs/stencil_run3_checkpoints/shared_validation_metrics.png)

## Same-design feedback comparisons and online updating

| Same labeled feedback cohort | Checkpoint | Nominal MAE [W] | ΔP MAE [mW] | ΔP / zero baseline | Fitting exposure |
| --- | --- | --- | --- | --- | --- |
| Run1: 40 designs | Run1 base | 2.188806 | 45.03281 | 14.43134 | No feedback-label fitting |
| Run1: 40 designs | Run1 final | 1.75984 | 12.47322 | 3.997202 | Own feedback replay |
| Run1: 40 designs | Run2 base | 5.47045 | 27.77147 | 8.899722 | No feedback-label fitting |
| Run1: 40 designs | Run2 final | 0.9037382 | 20.7482 | 6.649026 | No feedback-label fitting |
| Run1: 40 designs | Run3 base | 0.5059683 | 32.38322 | 10.37762 | No feedback-label fitting |
| Run1: 40 designs | Run3 final | 3.200147 | 29.40454 | 9.423061 | No feedback-label fitting |
| Run2: 40 designs | Run1 base | 3.474756 | 76.28085 | 23.92373 | No feedback-label fitting |
| Run2: 40 designs | Run1 final | 1.77212 | 121.2462 | 38.02608 | No feedback-label fitting |
| Run2: 40 designs | Run2 base | 6.323233 | 12.07996 | 3.788599 | No feedback-label fitting |
| Run2: 40 designs | Run2 final | 1.66201 | 5.453013 | 1.710212 | Own feedback replay |
| Run2: 40 designs | Run3 base | 2.298158 | 30.74591 | 9.642745 | No feedback-label fitting |
| Run2: 40 designs | Run3 final | 3.114711 | 33.75054 | 10.58508 | No feedback-label fitting |
| Run3: 40 designs | Run1 base | 1.412543 | 266.6079 | 63.83922 | No feedback-label fitting |
| Run3: 40 designs | Run1 final | 2.990799 | 286.0014 | 68.483 | No feedback-label fitting |
| Run3: 40 designs | Run2 base | 1.183951 | 74.99652 | 17.95791 | No feedback-label fitting |
| Run3: 40 designs | Run2 final | 1.213467 | 58.74008 | 14.06531 | No feedback-label fitting |
| Run3: 40 designs | Run3 base | 1.644918 | 28.15128 | 6.740821 | No feedback-label fitting |
| Run3: 40 designs | Run3 final | 2.65752 | 7.665753 | 1.835564 | Own feedback replay |

Compare models within each labeled cohort. Final own-feedback entries include fitting exposure through
replay. Cross-run feedback labels have not been fitted by that checkpoint, but remain adaptive and spatially
correlated. Run3 fits its own region better than run2 on response error, while shared validation and earlier
feedback regions expose transfer limitations. These are not interchangeable generalization claims.

| Run | Same newest designs evaluated with | Nominal MAE [W] | ΔP MAE [mW] | Full-cost MAE |
| --- | --- | --- | --- | --- |
| Run1 | Original pre-update model | 1.460864 | 5.518675 | 0.0004851242 |
| Run1 | Immediately updated model | 1.447175 | 7.193112 | 0.0009389071 |
| Run1 | Final model: exposed replay | 1.75984 | 12.47322 | 0.002353292 |
| Run2 | Original pre-update model | 1.536195 | 6.748827 | 0.001010133 |
| Run2 | Immediately updated model | 1.44146 | 7.405013 | 0.001313521 |
| Run2 | Final model: exposed replay | 1.66201 | 5.453013 | 0.0009297225 |
| Run3 | Original pre-update model | 2.255487 | 4.145759 | 0.0003627413 |
| Run3 | Immediately updated model | 2.080821 | 3.999755 | 0.000320992 |
| Run3 | Final model: exposed replay | 2.65752 | 7.665753 | 0.0008183476 |

For run3, immediate updates improve nominal error on
**22/40** designs, response error on
**21/40**, and cost error on
**23/40**.
Average response MAE improves slightly immediately after the update, but final exposed replay reaches
**7.666 mW**, worse than the original online average and
**1.836×** its zero-response baseline. Later updates do not consistently
retain earlier local response accuracy.

![Checkpoint and feedback evolution](../../analysis/surrogate_diagnostics/outputs/stencil_run3_checkpoints/checkpoint_and_feedback_evolution.png)

![Run3 best round: original and final signed responses](../../analysis/surrogate_diagnostics/outputs/stencil_run3_notebook/selected_round_14_responses.png)

## Checkpoint selection and loss balance

The loss remains nominal supervision plus ten times scaled signed-response loss. Checkpoint selection
uses that same joint score on the eligible validation groups. The audits independently recompute the
selected weights' nominal and response components; maximum score residual across run3 is
**5.27e-15**.

| Run | Selected base epoch | Power-loss minimum epoch | Nominal loss | Weighted ΔP loss | Joint score | ΔP share |
| --- | --- | --- | --- | --- | --- | --- |
| Run1 | 260 | 975 | 1.22575 | 0.04962679 | 1.275376 | 3.89% |
| Run2 | 25 | 980 | 1.377257 | 0.1911644 | 1.568422 | 12.19% |
| Run3 | 260 | 365 | 0.1374639 | 0.1313705 | 0.2688344 | 48.87% |

Run3's base model selects epoch **260**, rather than the diagnostic all-row power minimum at **365**.
The response term contributes about **48.87%** of that selected score. Run2's selected base epoch is 25.
Run1 has a different effective response scale, and run3 has a different validation population; the raw
joint scores cannot be ranked as if they were the same accuracy metric. These loss-value shares do not
measure gradient shares. Selected checkpoints and recorded histories cannot replay unsaved alternative
epoch weights or establish a counterfactual full PSO trajectory.

![Recorded base histories](../../analysis/surrogate_diagnostics/outputs/stencil_run3_notebook/base_training_histories.png)

## The existing 50×50 Finesse grid

The cached grid has 2,500 completed points, 1,997 finite costs and 503 infinite costs.
The strict all-five mask keeps **1946 points**, all with finite cached cost, and removes
**554**. Of those excluded points, **51 have finite cached costs and a stable
nominal geometry but an unstable partner**. This is an intended consequence of requiring every partner
to be stable; the earlier objective could assign those points a finite cost.
All **697 points with true cost below 0.003** remain eligible.

All six models are evaluated on this same permitted domain, using **full native beam tracing plus NN
inference at every eligible point**, not an analytic-only approximation. There are no native trace rejections
inside that domain. Network-invalid costs are counted separately from geometric exclusions.
All checked adapter costs agree; no new Finesse power solves or production cost-log writes occur.

| Checkpoint | Finite / eligible | Invalid within domain | Cost MAE | Core cost MAE | Median absolute relative error |
| --- | --- | --- | --- | --- | --- |
| Run1 base | 1946/1946 | 0 | 0.2792567 | 0.07835098 | 1754.58% |
| Run1 final | 1940/1946 | 6 | 0.2838136 | 0.08111466 | 2029.52% |
| Run2 base | 1946/1946 | 0 | 0.2327145 | 0.0177892 | 356.83% |
| Run2 final | 1946/1946 | 0 | 0.2303586 | 0.0149404 | 308.01% |
| Run3 base | 1946/1946 | 0 | 0.2035559 | 0.009562995 | 315.76% |
| Run3 final | 1946/1946 | 0 | 0.1997952 | 0.01093407 | 353.48% |

Core means true cost below 0.003. Means include only jointly finite comparisons; the six invalid costs
from run1 final are reported explicitly. Every run2/run3 comparison uses all 1,946 common points.
The grid summary also supplies an exact six-model complete-case denominator of 1,940 points; the
run3-versus-run2 mean-error trend remains the same there.
Run3 improves mean cost error and core mean error versus run2. However, run3 final median absolute
relative error is **353.48%**, versus **308.01%** for run2 final. Mean-error improvements are not evidence
that the most promising designs are ranked correctly; errors are still large relative to useful costs.

![Stable domain and excluded partners](../../analysis/surrogate_diagnostics/outputs/stencil_run3_grid/stability_domain.png)

![Run3 predicted costs and errors against the cache](../../analysis/surrogate_diagnostics/outputs/stencil_run3_grid/overview.png)

| NN grid minimum | ITM ROC [m] | ETM ROC [m] | Predicted cost | Cached Finesse cost | True rank / 1946 | Gap above cached best |
| --- | --- | --- | --- | --- | --- | --- |
| Run1 base | -2591.143 | 2663.367 | 0.004652082 | 0.002484331 | 46 | 0.901% |
| Run1 final | -2591.143 | 2561.327 | 0.004831657 | 0.002510271 | 90 | 1.955% |
| Run2 base | -2425.837 | 2663.367 | 0.005103318 | 0.002541421 | 146 | 3.220% |
| Run2 final | -2536.041 | 2714.388 | 0.00327132 | 0.002489445 | 55 | 1.109% |
| Run3 base | -2811.551 | 3275.612 | 0.00346623 | 0.002724631 | 418 | 10.661% |
| Run3 final | -2756.449 | 2255.204 | 0.002363581 | 0.002605355 | 248 | 5.817% |

**Cached best** means the point with the smallest already-simulated Finesse cost on this discrete grid.
It remains eligible: ITM **-2756.448980 m**, ETM **2714.387755 m**,
cost **0.002462142438**. It is not a continuous global optimum.
Run3's best online verified cost is **4.526% above** this sampled minimum.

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

- [Trajectory and integrity summary](../../analysis/surrogate_diagnostics/outputs/stencil_run3_trajectory/summary.json)
- [Run3 frozen controls](../../analysis/surrogate_diagnostics/outputs/stencil_run3_trajectory/controls.json)
- [Original online rounds](../../analysis/surrogate_diagnostics/outputs/stencil_run3_trajectory/online_rounds.csv)
- [Checkpoint and cohort summary](../../analysis/surrogate_diagnostics/outputs/stencil_run3_checkpoints/summary.json)
- [All 123 checkpoint checks](../../analysis/surrogate_diagnostics/outputs/stencil_run3_checkpoints/checkpoint_audit.csv)
- [Initial whole-group eligibility](../../analysis/surrogate_diagnostics/outputs/stencil_run3_checkpoints/initial_eligibility.csv)
- [Same-cohort metrics](../../analysis/surrogate_diagnostics/outputs/stencil_run3_checkpoints/cohort_metrics.csv)
- [Per-update metrics](../../analysis/surrogate_diagnostics/outputs/stencil_run3_checkpoints/feedback_pre_post.csv)
- [Later-feedback transfer](../../analysis/surrogate_diagnostics/outputs/stencil_run3_checkpoints/feedback_transfer.csv)
- [Grid summary and provenance](../../analysis/surrogate_diagnostics/outputs/stencil_run3_grid/summary.json)
- [Common-domain grid metrics](../../analysis/surrogate_diagnostics/outputs/stencil_run3_grid/metrics.csv)
- [NN grid minima](../../analysis/surrogate_diagnostics/outputs/stencil_run3_grid/minima.csv)
- [Native adapter checks](../../analysis/surrogate_diagnostics/outputs/stencil_run3_grid/native_adapter_spotchecks.csv)
- [Derived interpretation metrics](../../analysis/surrogate_diagnostics/outputs/stencil_run3_report/interpretation_metrics.json)
- [Final validation and preservation checks](../../analysis/surrogate_diagnostics/outputs/stencil_run3_report/validation.json)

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
[stencil run1](../../analysis/surrogate_diagnostics/STENCIL_RUN1_FINDINGS.html), [stencil run2](../../analysis/surrogate_diagnostics/STENCIL_RUN2_FINDINGS.html).
