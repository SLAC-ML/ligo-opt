# Stencil run2: better response signs, no verified cost gain

## Main result

**Reducing the response scale tenfold did not improve Finesse-verified optimization on this saved seed schedule.**
Run2's best verified cost is **0.002497888**, **0.243% higher** than run1.
Mean verified cost is **0.702% higher**. The two searches remain in good, narrow regions.
All forty rounds finished; no additional training, PSO, or optical power simulations were performed for this analysis.

The response change is mixed: **signs improve from 93/160 to 155/160**, but original online signed-response
MAE increases from **5.519 to 6.749 mW**
(**22.29% higher**). Run2 still exceeds its **3.189 mW**
zero-response baseline. Correct direction alone does not imply accurate response magnitude or cost.

There is nevertheless a substantial **same-design validation improvement**: on fifteen valid fixed-q
selection-holdout designs, base ΔP MAE falls **75.1%** and final
ΔP MAE falls **78.9%**. The cached grid also shows better median
cost calibration. The smaller scale is a useful surrogate improvement in these regions; it has not yet
produced a better verified search result.

Open [the executed overview notebook](../../analysis/surrogate_diagnostics/results_overview_stencil_run2.ipynb) for editable round inspection and
complete plots. [The run1 report](../../analysis/surrogate_diagnostics/STENCIL_RUN1_FINDINGS.html) describes the earlier pointwise comparison.

| Metric | Stencil run1 | Stencil run2 |
| --- | --- | --- |
| Best Finesse-verified full cost | 0.002491834 | 0.002497888 |
| Round of best verified design | 1 | 27 |
| Mean verified full cost | 0.002503181 | 0.002520762 |
| Median verified full cost | 0.002503153 | 0.002517719 |
| Final verified full cost | 0.002501828 | 0.002522863 |
| Original online nominal-power MAE [W] | 1.460864 | 1.536195 |
| Original online all-row power MAE [W] | 1.460726 | 1.536027 |
| Original online signed ΔP MAE [W] | 0.005518675 | 0.006748827 |
| Zero-response ΔP MAE on own designs [W] | 0.003120487 | 0.003188502 |
| ΔP MAE / zero-response MAE | 1.76853 | 2.116614 |
| Original online full-cost MAE | 0.0004851242 | 0.001010133 |
| Optimistic predicted costs / 40 | 11 | 0 |

Each online accuracy column uses that run's own adaptively selected designs. Differences in those errors
combine model behavior and location; the same-design comparisons below address that distinction.

![Original online costs and powers](../../analysis/surrogate_diagnostics/outputs/stencil_run2_trajectory/online_cost_power.png)

## What changed, and what was checked

These are **stencil run1 and stencil run2**, under `MLP/stencil/`, rather than historical pointwise MLP runs.
Both use the geometry-only, float64 `2 → 64 → 64 → 5` SiLU model and the same nominal/odd/even heads.
The intended training change is the top-level **`delta_scale_multiplier = 0.1`**:

`reference_scale = max(1 W, RMS of original training ΔP)`

`effective_scale = multiplier × reference_scale`

The shared reference is **8.92519708813148 W**. Effective scales are **8.925197088131 W** in run1
and **0.892519708813 W** in run2. The floor applies before multiplication. Run2 saves reference,
multiplier, and effective scale; fine-tuning restores that effective scale without multiplying it again.
Legacy run1 checkpoints predate the explicit multiplier and correspond to a multiplier of one.

The audits compare actual initial HDF5 and sample-manifest hashes, saved splits, normalization, architecture,
precision, objective, budgets, and recorded settings. λ remains **10**, split seed **9302**,
PSO seed **1729**, and round seeds **1730–1769**. Both use 20 particles × 100 iterations × 40 rounds,
1000 base epochs, 20 fine-tuning epochs, and automatic newest-feedback weight 100.

| Saved control | Matches between runs |
| --- | --- |
| base data sha256 | True |
| initial samples sha256 | True |
| initial graph count | True |
| split seed | True |
| train indices | True |
| validation indices | True |
| delta scale w | False |
| delta scale multiplier | False |
| delta scale reference w | True |
| loss config | True |
| checkpoint selection | True |
| base hyperparams | False |
| training settings | False |
| pso settings | True |
| objective settings | True |
| base optimizer updates per epoch | True |
| base hyperparams without scale multiplier | True |
| training settings without scale multiplier | True |
| sampling settings | True |
| model config | True |
| state floating dtypes | True |
| planned round count | True |
| surrogate variant | True |

Scale and multiplier differences are intentional. Exact equality of their raw configuration dictionaries
is not the criterion for control matching. This is one recorded schedule, with no repeated seed pairs.
Saved metadata and hashes cannot independently reconstruct historical initial swarms, per-step random draws,
or a complete source snapshot; those artifacts were not archived. Matching seeds permits different adaptive paths.

| Cohort | Designs | Rows | Valid fixed-q designs | Zero-power rows |
| --- | --- | --- | --- | --- |
| initial_all | 100 | 500 | 78 | 104 |
| initial_train | 80 | 400 | 63 | 79 |
| initial_validation | 20 | 100 | 15 | 25 |
| stencil1_feedback | 40 | 200 | 40 | 0 |
| stencil2_feedback | 40 | 200 | 40 | 0 |

Invalid/zero-label initial groups remain in training. Production inference validity is independently
reconstructed from beam traces; zero Finesse labels are not used as an oracle to force zero predictions.

![Initial and feedback coverage](../../analysis/surrogate_diagnostics/outputs/stencil_run2_notebook/initial_design_coverage.png)

## Best design and trajectory

Run2 finds its best verified design in **round 27**, using the model from checkpoint stage
**26**. Run1's best remains its round1 design.

| Quantity | Run2 best verified design |
| --- | --- |
| ITM ROC | -2512.086011546 m |
| ETM ROC | 2703.647687714 m |
| Nominal Finesse power | 282.094110942371 W |
| Verified full cost | 0.002497887939 |
| Original predicted full cost | 0.003534941326 |
| Nominal G | 0.281736150 |

Run2's selected designs span ITM **-2512.569 to -2362.017 m**,
ETM **2620.651 to 2716.347 m**,
and nominal **G = 0.281421–0.362308**.
The audit counts **40/40** complete geometrically stable neighborhoods.
Geometric stability alone does not prove lockability or a continuous global optimum.

![Selected ROC trajectories](../../analysis/surrogate_diagnostics/outputs/stencil_run2_trajectory/online_geometry.png)

## Signed responses: direction versus magnitude

The stencil decodes `ΔP+ = b + a` and `ΔP− = b − a`. Here a is the odd response and b is the even response.
Both Finesse perturbations lower power for all forty designs of both mirrors in each run.
Run2 reproduces that qualitative shape much more often:

| Metric | Run1 | Run2 |
| --- | --- | --- |
| Correct response signs at 0.0001 W threshold | 93/160 | 155/160 |
| NN predicts both ITM perturbations decrease power / 40 | 21 | 39 |
| NN predicts both ETM perturbations decrease power / 40 | 13 | 36 |
| ITM odd-response MAE [mW] | 4.173128 | 5.306837 |
| ETM odd-response MAE [mW] | 2.85594 | 7.997024 |
| ITM even-response MAE [mW] | 4.775932 | 3.721541 |
| ETM even-response MAE [mW] | 4.922877 | 5.115879 |

Sign accuracy at the older **0.1 W** threshold is unavailable because no online response qualifies.
The 0.0001 W threshold resolves all 160 responses in each run. Even with improved signs, run2's
signed-response MAE remains **2.117×** its zero baseline.
The separate magnitude-only MAE, `mean(abs(abs(predicted ΔP) − abs(true ΔP)))`, is
**6.745 mW** in run2 versus
**3.725 mW** in run1.
Run2 predicts a mean absolute response of
**7.487 mW**, compared with
the true **3.189 mW** on its designs.
Its mean absolute odd responses are **5.312 mW**
for ITM and **8.001 mW** for ETM, whereas
the true odd components are only **4.791 µW**
and **3.659 µW**. Spurious asymmetry remains large.
The objective uses absolute magnitudes, and `abs(b+a) + abs(b−a) = 2 max(abs(a), abs(b))`.
The sign statistic therefore measures a different aspect of fit from the quantity minimized by PSO.

![Original signed responses](../../analysis/surrogate_diagnostics/outputs/stencil_run2_trajectory/online_responses.png)

## Same-design model comparisons

### Fifteen complete valid fixed-q initial validation designs

All four checkpoints below see the same 75 rows and sixty signed responses. These designs were excluded
from weight updates but repeatedly used for checkpoint selection. They are a selection holdout, not an
untouched final test. The table uses independent production beam-validity checks.

| Checkpoint | Power MAE [W] | ΔP MAE [W] | Zero ΔP MAE [W] | ΔP / zero | Full-cost MAE |
| --- | --- | --- | --- | --- | --- |
| Run1 base | 21.43597 | 0.4455989 | 0.03969696 | 11.22501 | 0.09608821 |
| Run1 final | 18.2995 | 0.501447 | 0.03969696 | 12.63187 | 0.1049223 |
| Run2 base | 4.383682 | 0.1109991 | 0.03969696 | 2.796162 | 0.02055757 |
| Run2 final | 2.617174 | 0.1057599 | 0.03969696 | 2.664182 | 0.02044518 |

On this shared cohort, base ΔP MAE improves from **0.445599 to 0.110999 W** and final ΔP MAE
from **0.501447 to 0.105760 W**. Power and cost accuracy improve as well. The final response MAE
still exceeds the zero-response baseline by **2.664×**, so the improvement does not establish accurate
response fitting on the broader valid domain.

### Raw scores versus guarded production behavior on all twenty validation designs

| Checkpoint | Raw all-20 power MAE [W] | Production all-20 power MAE [W] |
| --- | --- | --- |
| Run1 base | 55.02223 | 16.07697 |
| Run1 final | 52.76045 | 13.72462 |
| Run2 base | 76.13252 | 3.287761 |
| Run2 final | 72.6704 | 1.96288 |

Five validation designs have invalid nominal geometries and zero labels. Run2's unguarded network
predicts large positive powers there, so **raw all-design power accuracy is worse**, even though valid-region
accuracy improves. Production beam-validity checks return zero on those designs, producing the much
smaller guarded errors. Raw checkpoint scores still include their labels. This dependence on the validity
guard is a real limitation, and valid-only or production scores should not be substituted for raw scores.

### Both adaptive feedback cohorts

| Shared feedback cohort | Checkpoint | Nominal MAE [W] | ΔP MAE [W] | ΔP / zero | Exposure |
| --- | --- | --- | --- | --- | --- |
| Run1: 40 designs | Run1 base | 2.188806 | 0.04503281 | 14.43134 | No fitting of these feedback labels |
| Run1: 40 designs | Run1 final | 1.75984 | 0.01247322 | 3.997202 | Own feedback replay |
| Run1: 40 designs | Run2 base | 5.47045 | 0.02777147 | 8.899722 | No fitting of these feedback labels |
| Run1: 40 designs | Run2 final | 0.9037382 | 0.0207482 | 6.649026 | No fitting of these feedback labels |
| Run2: 40 designs | Run1 base | 3.474756 | 0.07628085 | 23.92373 | No fitting of these feedback labels |
| Run2: 40 designs | Run1 final | 1.77212 | 0.1212462 | 38.02608 | No fitting of these feedback labels |
| Run2: 40 designs | Run2 base | 6.323233 | 0.01207996 | 3.788599 | No fitting of these feedback labels |
| Run2: 40 designs | Run2 final | 1.66201 | 0.005453013 | 1.710212 | Own feedback replay |

The base checkpoints have not fitted feedback labels. A final checkpoint has seen its own feedback cohort
through replay; this exposure is marked explicitly. Cross-run feedback is label-unseen but remains adaptive
and spatially correlated. Compare models within each cohort rather than treating different trajectories as
an independent, identically distributed test set.

The regional tradeoff is visible even between these two stencil runs: run2 final achieves ΔP MAE
**5.453 mW** on its own forty designs, versus run1 final's
**121.246 mW** on exactly those designs.
On run1's forty designs, run2 final instead has **20.748 mW**
error versus run1 final's **12.473 mW**.
Each own-final result includes fitting exposure.

![Common-cohort comparisons](../../analysis/surrogate_diagnostics/outputs/stencil_run2_notebook/shared_cohort_metrics.png)

## Fine-tuning: before, immediately after, and final replay

Each pre/post comparison uses the same newly selected design and its matching update. The averages below
give each of the forty designs equal weight. Final replay revisits those designs with round40 and includes exposure.

| Run | Evaluation on its own chosen design | Nominal MAE [W] | ΔP MAE [W] | Full-cost MAE |
| --- | --- | --- | --- | --- |
| Run1 | Before its own update | 1.460864 | 0.005518675 | 0.0004851242 |
| Run1 | Immediately after its own update | 1.447175 | 0.007193112 | 0.0009389071 |
| Run1 | Final model revisits all forty designs | 1.75984 | 0.01247322 | 0.002353292 |
| Run2 | Before its own update | 1.536195 | 0.006748827 | 0.001010133 |
| Run2 | Immediately after its own update | 1.44146 | 0.007405013 | 0.001313521 |
| Run2 | Final model revisits all forty designs | 1.66201 | 0.005453013 | 0.0009297225 |

For run2, immediate updates improve nominal error on
**22/40** designs, ΔP error on
**17/40**, and full-cost error on
**12/40**.
The final model's own-feedback ΔP MAE is **5.453 mW**,
or **1.710×** the zero baseline.
Run2's average immediate ΔP error rises from **6.749**
to **7.405 mW**. Later replay improves that aggregate,
but an individual fine-tuning step does not reliably improve the newest response.
Run2's sign accuracy likewise changes from
**96.875%** before updates to
**79.375%** immediately after them and
**83.750%** in final exposed replay.

At run2's best verified geometry, the final model predicts cost
**0.003245206** versus the true
**0.002497888**. Retention is better calibrated than run1's final-model replay of
its own best, but predicted costs still should not replace the verified ranking.

![Selected-round original response](../../analysis/surrogate_diagnostics/outputs/stencil_run2_notebook/selected_round_27_online_response.png)

![Selected-round final-model replay](../../analysis/surrogate_diagnostics/outputs/stencil_run2_notebook/selected_round_27_final_response_replay.png)

Per-round evidence is in [the pre/post table](../../analysis/surrogate_diagnostics/outputs/stencil_run2_checkpoints/feedback_pre_post.csv).
[Later-feedback transfer](../../analysis/surrogate_diagnostics/outputs/stencil_run2_checkpoints/feedback_transfer.csv) evaluates checkpoint stages
on later adaptive labels they had not yet fitted, without claiming independent spatial generalization.

## Checkpoint selection and loss balance

The checkpoint audit checks all **82 checkpoints**, including the saved scale, reference/multiplier contract,
normalization, split, replay chronology, source hashes, update counts, selected epochs, and reconstructed
selection scores. Raw training scores retain all original initial labels; production inference uses feasibility guards.

| Run | Selected base epoch | All-row power minimum epoch | Nominal loss | Weighted Δ loss | Joint score | Δ fraction |
| --- | --- | --- | --- | --- | --- | --- |
| Run1 | 260 | 975 | 1.22575 | 0.04962679 | 1.275376 | 3.89% |
| Run2 | 25 | 980 | 1.377257 | 0.1911644 | 1.568422 | 12.19% |

The base selected epoch changes from **260 to 25**.
The weighted Δ contribution changes from **3.89%**
to **12.19%** of each run's selected base score.
These joint scores use different scales and should not be ranked against each other as a shared accuracy metric.

For the same error below 0.89252 W, reducing the denominator tenfold increases Smooth-L1's quadratic loss
and response gradient by 100×. Larger errors can enter its linear branch, so this is not a uniform 100×
reweighting of every training example. It changes which errors dominate optimization and selection together.

Applying each run's criterion diagnostically to its original online predictions gives weighted-response
fractions of **0.0088%** for run1 and
**1.0549%** for run2. These are loss-value fractions,
not measured gradient fractions or additional validation scores.

![Base training and selected epochs](../../analysis/surrogate_diagnostics/outputs/stencil_run2_notebook/base_training_histories.png)

Only selected checkpoint weights and recorded history/rule minima are available. Comparing recorded
winning epochs does not replay alternative-epoch weights or a counterfactual full PSO run.

## Existing 50×50 Finesse grid

Both run summaries use the exact same cached grid bytes: **1997 finite costs**, **503 infinite costs**,
and **697 points with true cost below 0.003**. Detector, full-cost weights, and perturbation fraction match.
The best sampled cached cost is **0.002462142438**, at ITM **-2756.448980 m**,
ETM **2714.387755 m**. Run2's best online verified cost is
**1.452% above** this discrete cached minimum.

| Checkpoint | Joint finite comparisons | Invalid on true-finite points | Cost MAE | Core cost MAE (true C < 0.003) | Median abs(predicted−true) / true |
| --- | --- | --- | --- | --- | --- |
| Run1 base | 1997 | 0 | 0.4083015 | 0.07835098 | 17.28196 |
| Run1 final | 1991 | 6 | 0.4270313 | 0.08111466 | 19.88115 |
| Run2 base | 1997 | 0 | 0.4130492 | 0.0177892 | 3.508282 |
| Run2 final | 1997 | 0 | 0.4017563 | 0.0149404 | 3.045727 |

Median relative error means `abs(predicted−true) / true`, not `predicted / true`.
Cost-error averages include only jointly finite comparisons; invalid predictions are counted separately.
Core-region mean errors and full-grid median relative errors improve substantially. Overall mean cost
errors remain strongly affected by large-error edge points, and even run2's final median relative error
of **3.046** is substantial.

| NN grid minimum | ITM ROC [m] | ETM ROC [m] | Predicted cost | Cached Finesse cost | True-cost rank |
| --- | --- | --- | --- | --- | --- |
| Run1 base | -2591.143 | 2663.367 | 0.004652082 | 0.002484331 | 46 |
| Run1 final | -2591.143 | 2561.327 | 0.004831657 | 0.002510271 | 90 |
| Run2 base | -2425.837 | 2663.367 | 0.005103318 | 0.002541421 | 146 |
| Run2 final | -2536.041 | 2714.388 | 0.00327132 | 0.002489445 | 55 |

The full grid uses analytic G guards for all five geometries. Run2's
**12 native beam-trace/cost-adapter spot checks** are reported separately;
all agree with the analytic costs. They do not amount to native beam tracing of every grid point.
No power solves are performed.
The cache lacks a complete optical-model/source hash and has no asserted spatial independence from
training locations. It is a retrospective calibration diagnostic, not proof of a continuous global optimum.

![Cached true costs and run2 predictions](../../analysis/surrogate_diagnostics/outputs/stencil_run2_grid/overview.png)

## Recommendation

1. **Retain run1's best Finesse-verified design as the current incumbent.** The smaller scale has not
   established a search improvement on this schedule, despite much better response signs.
2. **Assess magnitude and nominal-power tradeoffs before reducing the global scale again.** Use the shared
   cohorts, zero-response baseline, odd/even errors, and actual verified costs. Smaller global scale alone
   does not ensure accurate milliwatt responses across a dataset that also contains large responses.
3. **Use prespecified additional shared PSO seeds for a stronger full-run comparison.** A result from one
   paired schedule cannot establish that sub-percent cost differences are systematic. If testing a new loss,
   change one component at a time and retain a genuinely unused evaluation cohort for the final claim.

Relative-response or signed-asinh supervision with a training-derived floor remains a candidate if the aim
is to balance small and large responses. It is a different loss intervention, not the same as this global
multiplier. Changes to G filtering or invalid-group training should be tested separately.

## Reproduce and inspect

All analysis reads use restricted numeric/graph artifact loading and safe torch checkpoint loading.
No production training, optimizer search, power solves, or shared production cost-log writes are performed.
The audits record source hashes and check that their inputs remain unchanged.

- [Controls](../../analysis/surrogate_diagnostics/outputs/stencil_run2_trajectory/controls.json)
- [Trajectory summary](../../analysis/surrogate_diagnostics/outputs/stencil_run2_trajectory/summary.json)
- [Original online rounds](../../analysis/surrogate_diagnostics/outputs/stencil_run2_trajectory/online_rounds.csv)
- [Checkpoint summary](../../analysis/surrogate_diagnostics/outputs/stencil_run2_checkpoints/summary.json)
- [Checkpoint checks](../../analysis/surrogate_diagnostics/outputs/stencil_run2_checkpoints/checkpoint_audit.csv)
- [Common-cohort metrics](../../analysis/surrogate_diagnostics/outputs/stencil_run2_checkpoints/cohort_metrics.csv)
- [Per-update metrics](../../analysis/surrogate_diagnostics/outputs/stencil_run2_checkpoints/feedback_pre_post.csv)
- [Later-feedback metrics](../../analysis/surrogate_diagnostics/outputs/stencil_run2_checkpoints/feedback_transfer.csv)
- [Support](../../analysis/surrogate_diagnostics/outputs/stencil_run2_checkpoints/support.csv)
- [Run2 grid summary](../../analysis/surrogate_diagnostics/outputs/stencil_run2_grid/summary.json)
- [Run1 grid summary](../../analysis/surrogate_diagnostics/outputs/stencil_run1_grid/summary.json)
- [Run2 native spot checks](../../analysis/surrogate_diagnostics/outputs/stencil_run2_grid/native_guard_spotchecks.csv)
- [Derived interpretation metrics](../../analysis/surrogate_diagnostics/outputs/stencil_run2_report/interpretation_metrics.json)

Choose new output directories when repeating audits; original completed outputs remain separate.

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_run_audit --stencil-data MLP/stencil/data/run2 --reference-data MLP/stencil/data/run1 --output analysis/surrogate_diagnostics/outputs/stencil_run2_trajectory_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_scaling_checkpoint_audit --output analysis/surrogate_diagnostics/outputs/stencil_run2_checkpoints_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_grid_audit --stencil-data MLP/stencil/data/run2 --trajectory-summary analysis/surrogate_diagnostics/outputs/stencil_run2_trajectory/summary.json --output analysis/surrogate_diagnostics/outputs/stencil_run2_grid_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_stencil_run2_notebook.py --execute
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_stencil_run2_report
```

The builders read the canonical completed audit folders. A repeated audit in a new folder does not silently
replace the evidence used here. The HTML embeds its figures and linked CSV/JSON evidence for sharing.
