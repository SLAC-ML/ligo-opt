# GP run1: a competitive online minimum, but no improvement over the initial incumbent

## Main result

**All 40 feedback rounds completed, but none improved the best initial-training design.**
The best new Finesse evaluation is **0.002474690869 in round 8**,
at ITM **-2748.446961096 m**, ETM **2588.713167051 m**.
It is **0.688% lower** than the best online result from the earlier MLP stencil runs,
but **0.02944% higher** than GP's already known training incumbent
**0.002473962582**. Keep that initial incumbent at
ITM **-2878.901502898 m**, ETM **2748.471577431 m**.

This is a promising local search result, not evidence of an accurate general surrogate.
Final validation signed-response MAE is **2.2142 W**,
**55.78×** the zero-response baseline.
The acquisition uses its zero-EI fallback in **27/40 rounds**;
the true cost lies below its predicted tenth percentile in **35/40**.
The global model and its uncertainty need attention before treating another full run as a reliable improvement strategy.

This report reads saved labels, predictions, fit logs and earlier audits. It does not retrain, run PSO,
or solve new Finesse powers. See the [executed notebook](results_overview_gp_run1.ipynb).

## Experiment and comparison scope

The run uses five independent float64 Matérn-5/2 ARD GPs for `z0, a_ITM, b_ITM, a_ETM, b_ETM`.
Inputs are the two ROCs. Nominal power is `expm1(z0)`; signed responses are `b ± a`.
The initial 80 training designs (63 original plus 17 supplemental) and 15 validation designs
are the stencil run4 cohort. Forty successful feedback stencils increase conditioning to 120 designs.
Validation never conditions the GP or defines the incumbent. It remains an already examined development
cohort across this project, rather than a fresh final test.

The independent saved-artifact audit verifies all **40** checkpoint/feedback/parent links, exact conditioning populations, frozen normalization and exclusion of validation geometries. Original source hashes match; **265** audited files remain unchanged. Recomputed physical costs agree within **3.47e-18**. This checks saved-artifact consistency, rather than replaying the historical execution.

The saved backend is GPyTorch on CUDA device 3 with float64 arithmetic. Each head fits two length scales
and a variance by marginal likelihood, with three starts per stage. Initial target mean/std stay frozen.
The model uses fixed standardized noise variance `1e-6` and separate jitter `1e-10`.
The all-five stability gate, fixed-nominal-q perturbations of 0.33%, and physical full-cost formula remain.
PSO maximizes sampled expected improvement using 1,024 fixed Sobol-normal samples within each round;
it does not minimize the decoded posterior-mean cost used for the diagnostic maps.

Compared with the MLP experiments, model family, fitting objective, uncertainty and acquisition change together.
There is one adaptive trajectory; this does not isolate a causal benefit of GPs or establish repeatability.

## Original online results

| Run | Best online cost | Best round | Mean online cost | Online response MAE (W) |
| --- | --- | --- | --- | --- |
| MLP stencil run1 | 0.002491834 | 1 | 0.002503181 | 0.005518675 |
| MLP stencil run4 | 0.002568836 | 17 | 0.002585743 | 0.003890502 |
| MLP stencil run5 | 0.002905695 | 39 | 0.00330305 | 0.008783466 |
| GP run1 | 0.002474691 | 8 | 0.004243472 | 0.01171238 |

GP median online cost is **0.003608774**, mean **0.004243472**,
and last-round cost **0.002597797**. The good round-8 minimum does not imply
consistently better proposals: the mean is higher than in the cited MLP stencil runs.
Acquisition may deliberately explore, so average proposal cost is a search-efficiency description,
not a same-location surrogate-accuracy comparison.

Original pre-feedback GP nominal MAE is **0.110363 W**;
signed-response MAE is **0.0117124 W**, against a zero-response
baseline of **0.0146674 W** on its own proposals.
Plug-in cost MAE is **0.00109825**. These original predictions are kept separate
from the final model's exposed training reconstruction.

![Online costs and evaluated geometries](outputs/gp_stencil_run1_report/online_trajectory.png)

### Where the GP chose to evaluate on the Finesse ROC landscape

![All 40 chosen points across iterations over the true cached Finesse ITM/ETM ROC cost map](outputs/gp_stencil_run1_report/finesse_chosen_points.png)

The background is the saved **Finesse full-cost grid**, with ITM ROC on the horizontal axis and ETM ROC
on the vertical axis. Colored markers show all **40 original chosen designs** at their exact coordinates;
color gives the iteration, and the thin connecting line follows evaluation order. Labels identify the
iterations, with close revisits grouped on the full map and individually labelled in the right-hand close-up.
The star marks round 8's best online design; the diamond marks the initial-training incumbent.
Gray-blue regions fail the all-five geometric stability gate. The teal contour marks true cost 0.003.

The close-up enlarges the same cached 50×50 grid; its large background cells are not additional Finesse
samples. Connecting lines indicate order only. The overlay uses the saved feedback geometries and does
not interpolate or move the chosen points. Download the [plot as PDF](outputs/gp_stencil_run1_report/finesse_chosen_points.pdf)
or the [coordinates and verified costs for all 40 points](outputs/gp_stencil_run1_report/chosen_points.csv).

The initial incumbent is an existing Finesse-labeled training design (`base_500.h5:design_17`).
Earlier reports quoted their best *online* designs; recognizing this training incumbent does not mean
the GP discovered a new lower cost. The cached-grid best is a third candidate set, with cost
**0.002462142438**. It is used only for development diagnostics and never sets this run's incumbent.

## Training accuracy does not transfer to validation

| GP stage | Training designs | Nominal MAE (W) | Response MAE (W) | Full-cost MAE |
| --- | --- | --- | --- | --- |
| base | 80 | 0.0004069313 | 1.328054e-05 | 1.284e-06 |
| final | 120 | 0.003506471 | 0.0003152304 | 4.087544e-06 |

The very small training errors show close interpolation of conditioning labels. Base and final training
metrics have different populations (80 versus 120), so their difference is not a matched-cohort improvement score.

| Checkpoint / same 15 validation designs | Nominal MAE (W) | Response MAE (W) | Response / zero baseline | Full-cost MAE |
| --- | --- | --- | --- | --- |
| stencil_run4_base | 7.169748 | 0.1855014 | 4.672936 | 0.03829565 |
| stencil_run4_final | 5.527128 | 0.1921839 | 4.841274 | 0.03881045 |
| stencil_run5_base | 2.506222 | 0.1085916 | 2.735514 | 0.01752255 |
| stencil_run5_final | 5.628433 | 0.1049113 | 2.642803 | 0.01804818 |
| GP base | 12.86961 | 2.694196 | 67.86907 | 0.655792 |
| GP final | 11.74319 | 2.214192 | 55.77737 | 0.541959 |

Within the GP, response MAE improves **17.8%**
and nominal MAE **8.8%** from base to final,
but both remain poor on held-out locations. The zero-response baseline is
**0.039697 W**. Response sign accuracy changes from
**55.0%** to **50.0%**.
All fifteen predicted costs are finite, so the reported MAEs do not hide discarded invalid validation predictions.
The response/cost errors were lower at round 2 than at round 40; more conditioning data did not monotonically
improve this fixed validation cohort. No checkpoint was selected retrospectively by these metrics.

![Validation accuracy through all checkpoints](outputs/gp_stencil_run1_report/validation_errors.png)

## Acquisition and uncertainty

The first fourteen proposals all used the lower-cost-q10 fallback after sampled EI was zero.
Across the full run, **27** proposals use that rule and **13** use positive sampled EI.
Zero Monte Carlo EI means none of the finite sample improvements contributed at the selected candidate;
it does not prove that exact expected improvement is mathematically zero.

Actual Finesse cost is below q10 in **35/40**, inside q10–q90 in
**5/40**, and above q90 in **0/40**.
The posterior cost distributions are predominantly pessimistic at selected locations. This is a warning
for acquisition behavior, not a formal calibration test on independent random designs: these points were
chosen adaptively using the same posterior. Plug-in mean-head costs and nonlinear posterior cost quantiles
describe different quantities and should not be interchanged.

On the adaptively selected online designs, the original latent target intervals cover **99%** of the 200 target cells at nominal 95%, and **97%** at nominal 68%. Broad target intervals therefore coexist with predominantly high sampled costs. The objective takes absolute response magnitudes, so uncertainty around small signed responses can increase sampled cost even when the true response lies near the mean. That mechanism is consistent with these diagnostics; this analysis does not isolate it from mean error or the independent-head assumption.

![Acquisition diagnostics](outputs/gp_stencil_run1_report/acquisition_diagnostics.png)

| Latent output | Final MAE | Final mean latent SD | Base 95% coverage | Final 95% coverage | Raw observation-noise SD |
| --- | --- | --- | --- | --- | --- |
| z0 | 0.04316992 | 0.0365099 | 80.0% | 80.0% | 0.0004395671 |
| a_ITM | 1.535776 | 1.429069 | 93.3% | 93.3% | 0.01064963 |
| b_ITM | 0.308698 | 0.1070708 | 86.7% | 80.0% | 0.0008343319 |
| a_ETM | 2.625701 | 3.444998 | 93.3% | 93.3% | 0.01463534 |
| b_ETM | 0.4319198 | 2.146073 | 100.0% | 93.3% | 0.00629237 |

Units are log1p power for `z0` and W for the other four outputs. There are only fifteen labels per head;
the 75 output cells are not 75 independent geometries. Nominal and ITM-even 95% interval coverage is
80% at the final checkpoint. Large intervals for other heads can cover labels despite poor mean predictions.
Latent intervals exclude observation noise and jitter and are not cost confidence bounds.

The fixed standardized noise implies raw observation SD of about **10.65 mW** for `a_ITM`,
**14.64 mW** for `a_ETM`, and **6.29 mW** for `b_ETM`, while the best online design's total signed
responses are roughly **2.7–3.5 mW**. This is a useful smoothing/noise-scale hypothesis to test;
it is not proof of the cause, and observation noise is not an irreducible floor added to the latent acquisition draws.

## Cached grid: broad basin and fine ordering

The same 50×50 cached Finesse grid contains **1,946** all-five-stable points and a **697-point** core
with true cost below 0.003. All GP costs on those stable points are finite.
Basin overlap compares the model's lowest 697 points with the true core; it does not measure whether
697 model predictions fall below the numerical threshold 0.003. Global top-50 overlap compares the
lowest fifty predictions and true costs across all 1,946 stable points.

| GP | Global cost MAE | Core cost MAE | Global Spearman | Core Spearman | Basin overlap | Selected true rank / 1946 | Selected gap | Global top-50 overlap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 0.5732684 | 0.1189665 | 0.6491092 | 0.2894914 | 66.6% | 561 | 15.938% | 6% |
| final | 0.5397571 | 0.1043256 | 0.5978424 | 0.164076 | 59.4% | 269 | 6.351% | 2% |

Feedback reduces average cost error, but basin overlap falls from **66.6% to 59.4%** and core rank
correlation from **0.2895 to 0.1641**. Lower average error does not preserve local ordering.
The single selected grid minimum does improve: true rank **561 → 269**, and gap above the cached
best **15.94% → 6.35%**. That narrower improvement coexists with weaker region-wide ranking and
top-fifty overlap (**6% → 2%**).
The base plug-in grid minimum selects (-3362.5714285714284, 2612.3469387755104) m, true cost
**0.002854560**; final selects (-2976.857142857143, 3122.5510204081634) m,
true cost **0.002618504**. These diagnostic mean-head minima are not the
actual sampled-EI acquisition choices. Grid ranks use flat-index tie breaking; Spearman uses average tie ranks.

![GP and cached Finesse cost maps, shared logarithmic color scale](outputs/gp_stencil_run1_report/grid_comparison.png)

White contours mark the true cost<0.003 region; gray points fail the external geometry gate.
The cached grid is already examined development evidence, with costs rather than five true powers per point.
It cannot establish grid-wide response accuracy or a continuous global optimum.

## Fit status and recommended next step

Of **615 optimizer starts**, **178** report unsuccessful termination;
**14/205 head fits** have no successful start. Final `z0` reports abnormal termination
for all three starts. Its best marginal likelihood changes only slightly from the warm start, so these flags
alone do not prove a corrupted checkpoint. They should be resolved before treating hyperparameters as reliably converged.

Retain the initial-training incumbent and use this run as a diagnostic baseline. Before another forty-round
experiment, inspect the saved small-response stencils around the good region, the largest validation errors,
and head-wise noise scales. A controlled offline sensitivity check of fit tolerance/noise assumptions and
acquisition sampling would help separate numerical termination, response smoothing, and sparse-sample EI effects.
Change one factor at a time and compare the same development geometries. Any later claim of improved
generalization needs fresh evaluation designs and repeated search seeds.

No settings or original run artifacts were changed by this report.

## Reproducible evidence

- [Computed overview metrics](outputs/gp_stencil_run1_report/summary.json)
- [Saved base metrics](outputs/gp_stencil_run1/base/summary.json)
- [Saved final metrics](outputs/gp_stencil_run1/final/summary.json)
- [Base diagnostic maps](outputs/gp_stencil_run1/base/report.html)
- [Final diagnostic maps](outputs/gp_stencil_run1/final/report.html)
- [Executed notebook](results_overview_gp_run1.ipynb)

Rebuild using `/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_gp_run1_report`.

- [Saved-artifact audit and source checks](outputs/gp_stencil_run1_audit/summary.json)
- [Original online predictions and recomputed costs](outputs/gp_stencil_run1_audit/online_rounds.csv)
- [Validation at all 41 stages](outputs/gp_stencil_run1_audit/validation_by_round.csv)
- [Checkpoint chain checks](outputs/gp_stencil_run1_audit/checkpoint_chain.csv)

Recompute the saved-artifact audit with
`/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.gp_run1_audit`.
