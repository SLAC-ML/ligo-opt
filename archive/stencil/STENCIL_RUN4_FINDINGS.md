# Stencil run4: more stable training data, mixed search gains and worse held-out responses

## Main result

**Adding seventeen stable training designs produced a small improvement over run3's verified search,
but did not improve shared-validation or reserved-test response accuracy.** Run4's best cost is
**0.002568835836**, in **round 17**: **0.185% lower than run3**,
yet **3.090% higher than run1**. Run1 round1 remains the incumbent.
Run4's mean verified cost improves **3.123%** against run3.

On the **same fifteen validation designs**, final signed-response MAE rises from
**0.160711 to 0.192184 W**
(**19.58% worse**). On the **five new reserved test designs**, it rises from
**0.193945 to 0.266419 W**
(**37.37% worse**). Run2 final is better on both shared cohorts.
The reserved test is small; this is evidence about these labels, not a population-wide ranking.

The cached stable-grid mean cost error improves slightly, but error in the useful low-cost region worsens.
Thus restoring the training count to eighty has not solved response fitting or established a better surrogate.
This is one matched recorded seed schedule with different adaptive trajectories, not repeated-seed evidence.

All forty feedback rounds and post-training evaluation completed. This analysis reads saved powers and
weights, performs NN inference/beam tracing, and reuses an existing cost cache. It starts no fitting, PSO,
or new Finesse power simulations. Open [the executed overview notebook](../../analysis/surrogate_diagnostics/results_overview_stencil_run4.ipynb)
for editable round inspection and complete plots.

| Metric | Run1 | Run2 | Run3 | Run4 |
| --- | --- | --- | --- | --- |
| Best Finesse-verified full cost | 0.002491834 | 0.002497888 | 0.002573588 | 0.002568836 |
| Round of best verified design | 1 | 27 | 14 | 17 |
| Mean verified full cost | 0.002503181 | 0.002520762 | 0.002669101 | 0.002585743 |
| Median verified full cost | 0.002503153 | 0.002517719 | 0.002611543 | 0.002583878 |
| Final verified full cost | 0.002501828 | 0.002522863 | 0.002575969 | 0.002587501 |
| Original online nominal-power MAE [W] | 1.460864 | 1.536195 | 2.255487 | 1.869183 |
| Original online signed ΔP MAE [W] | 0.005518675 | 0.006748827 | 0.004145759 | 0.003890502 |
| Zero-response ΔP MAE on own designs [W] | 0.003120487 | 0.003188502 | 0.004176239 | 0.003350048 |
| ΔP MAE / zero-response baseline | 1.76853 | 2.116614 | 0.9927015 | 1.161327 |
| Original online full-cost MAE | 0.0004851242 | 0.001010133 | 0.0003627413 | 0.0003675047 |
| Optimistic original predicted costs / 40 | 11 | 0 | 31 | 35 |

Online error columns use each run's own chosen designs. They are not paired same-location comparisons.

![Original online costs, powers, and responses](../../analysis/surrogate_diagnostics/outputs/stencil_run4_trajectory/online_cost_power.png)

## The experiment: 80 training, 15 validation, five separate tests

| Cohort | Existing stable designs | New designs | Total designs | Power labels |
| --- | ---: | ---: | ---: | ---: |
| Training | 63 | 17 | 80 | 400 |
| Validation used for checkpoint selection | 15 | 0 | 15 | 75 |
| Separate post-training evaluation | 0 | 5 | 5 | 25 |

Each design has nominal, ITM+, ITM−, ETM+, ETM− powers with nominal input q held fixed for the four partners.
The original 500-row file is byte-identical across runs1–4; its excluded groups remain on disk for provenance.
The new training file contains **85 labels**, and the test file **25 labels**. Those are power-label counts,
not design counts. Test geometry and role assignments were fixed before generating new labels.

The seventeen new training locations fill geometric coverage gaps using seeded LHS candidates and maximin
selection, seed **10402**. Every new stencil passes strict **0 < G < 1** at all five geometries, with
`G = (1 + L/R_ITM) * (1 - L/R_ETM)`, `L = 3994.47 m`, step **0.0033** of ROC magnitude.
They avoid all original and earlier feedback nominal coordinates. This is targeted coverage expansion,
not a random sample-count experiment: added positions and label difficulty change along with count.
The g gate remains a geometric constraint and does not guarantee locking or high power.

Run4 retains run3's two-input/five-output float64 `2 → 64 → 64 → 5` SiLU architecture, nominal/odd/even
heads, λ **10**, multiplier **0.1**, reference scale **8.92519708813148 W**, effective scale
**0.892519708813148 W**, and exact run2 input normalization. The denominator is not refitted on the
new labels. Training starts fresh. All **25,940 optimizer updates**, feedback weight **100**, split
seed **9302**, PSO seed **1729**, and round seeds **1730–1769** are preserved. Both strict-domain runs
select checkpoints using the exact same fifteen original stable validation groups.

All **164 checkpoints** across runs1–4 pass their population, scale, normalization, source, chain, replay,
selected-score reconstruction, and update-budget checks. Run4's training extension has frozen hashes,
roles and membership in every stage. All 200 online graphs match their original Finesse powers, exact
ROC steps, fixed input q, and stability. The saved test comparison's eight model results independently
reconstruct with **zero numeric residual**. Test-label timing is supported by the saved driver contract
and artifacts; metadata alone cannot replay historical execution. Unarchived swarms/random draws and a
complete dirty-source snapshot are unavailable, so recorded controls are not a byte-for-byte execution replay.

## Verified best design and retained incumbent

| Quantity | Run4 best verified design |
| --- | --- |
| Round / producing checkpoint stage | 17 / 16 |
| ITM ROC | -2461.370678658 m |
| ETM ROC | 2556.401302254 m |
| Nominal Finesse power | 282.094110942182 W |
| Original NN nominal power | 280.568336796022 W |
| Verified full cost | 0.002568835836 |
| Original NN full cost | 0.002239915619 |
| All-five G range | 0.347182528–0.353606033 |

Run4 improves run3 by only **0.185%** in its best verified cost. Matching seeds permits different swarm
paths and feedback locations; that small difference is not evidence of a repeatable optimization gain.
All forty saved chosen neighborhoods are stable in every stencil run, including runs1/2 before the strict gate.

Keep **run1 round1**: ITM **−2572.854884122 m**, ETM **2647.875023767 m**, verified cost
**0.002491833946**. That geometry already passes the all-five rule.
Run4 final replays it with predicted cost **0.01395495** and its own best
with **0.003534991**; predictions do not replace the verified ranking.
Own-best replay includes fitting exposure.

![Geometry trajectories](../../analysis/surrogate_diagnostics/outputs/stencil_run4_trajectory/online_geometry.png)

## Same fifteen validation designs

These are the same 75 power labels and sixty signed responses for all eight checkpoints. The labels were
held out of weight updates but repeatedly used for checkpoint selection, so they are a selection holdout.
The flat-response baseline on this cohort is **0.039696965 W**.

| Checkpoint | Nominal MAE [W] | All-row MAE [W] | ΔP MAE [W] | ΔP / zero baseline | Full-cost MAE |
| --- | --- | --- | --- | --- | --- |
| Run1 base | 21.42456 | 21.43597 | 0.4455989 | 11.22501 | 0.09608821 |
| Run1 final | 18.30404 | 18.2995 | 0.501447 | 12.63187 | 0.1049223 |
| Run2 base | 4.381878 | 4.383682 | 0.1109991 | 2.796162 | 0.02055757 |
| Run2 final | 2.608809 | 2.617174 | 0.1057599 | 2.664182 | 0.02044518 |
| Run3 base | 9.366627 | 9.371191 | 0.1076736 | 2.71239 | 0.02102038 |
| Run3 final | 4.487956 | 4.498393 | 0.1607109 | 4.048443 | 0.02723704 |
| Run4 base | 7.169748 | 7.165843 | 0.1855014 | 4.672936 | 0.03829565 |
| Run4 final | 5.527128 | 5.563672 | 0.1921839 | 4.841274 | 0.03881045 |

Run4 final nominal-power error is **23.15% higher** than run3,
response error **19.58% higher**, and cost error
**42.49% higher**. Its response MAE is
**4.841×** the zero-response baseline.
Restoring the design count did not restore the earlier valid-domain accuracy on these labels.

![Shared validation metrics](../../analysis/surrogate_diagnostics/outputs/stencil_run4_checkpoints/shared_validation_metrics.png)

## Five new reserved test designs

These five designs were assigned to evaluation before any new powers were generated. Their labels did
not enter fitting, fine-tuning, or checkpoint selection. All eight saved models are compared on exactly
the same **25 powers and twenty signed differences**. Source/hash and exact-coordinate overlap checks
against original, supplemental and feedback data pass. All five have complete valid fixed-q labels.

| Checkpoint | Nominal MAE [W] | All-row MAE [W] | ΔP MAE [W] | ΔP / zero baseline | Full-cost MAE |
| --- | --- | --- | --- | --- | --- |
| Run1 base | 11.35182 | 11.44481 | 0.4114047 | 22.66379 | 0.09821918 |
| Run1 final | 7.681012 | 7.714118 | 0.422426 | 23.27094 | 0.09746788 |
| Run2 base | 4.366175 | 4.362937 | 0.09493558 | 5.229887 | 0.01739258 |
| Run2 final | 1.087301 | 1.097316 | 0.08223282 | 4.530107 | 0.01425191 |
| Run3 base | 8.375355 | 8.381288 | 0.1705521 | 9.395509 | 0.03851631 |
| Run3 final | 2.896407 | 2.906558 | 0.1939453 | 10.68422 | 0.04270889 |
| Run4 base | 5.86631 | 5.905536 | 0.2726723 | 15.02119 | 0.05896426 |
| Run4 final | 4.635611 | 4.653333 | 0.2664194 | 14.67673 | 0.057845 |

The zero-response baseline is **0.018152511 W**. Run4 final response error is
**14.677×** that baseline, versus
**10.684×** for run3 and
**4.530×** for run2. Run4 has no invalid predicted costs here;
these are finite but inaccurate responses, not excluded examples or missing-label failures.

Run4 final response error exceeds run3 on **4/5** individual test designs. Its largest
single-design contribution is **36.53%**
of the summed response MAE, and the largest cost-error contribution is
**33.11%**. Thus one location alone
does not account for a majority of response or cost error, although the cohort remains small.

![Reserved test comparison](../../analysis/surrogate_diagnostics/outputs/stencil_run4_notebook/reserved_test_metrics.png)

![Per-design test response errors](../../analysis/surrogate_diagnostics/outputs/stencil_run4_notebook/reserved_test_per_design.png)

Five geometry-selected tests are too few for a strong global claim, and nearby samples need not be
independent. Per-design evidence is shown rather than treating twenty correlated responses as twenty
independent test designs. Now that these results are examined for choosing the next experiment, future
reuse is a development comparison; a later final accuracy claim should use additional untouched labels.

## Did the seventeen additional training designs help where they were fitted?

![Original and added stable design coverage](../../analysis/surrogate_diagnostics/outputs/stencil_run4_notebook/initial_and_supplemental_coverage.png)

The new cohort has much larger true responses than the online optimum region: its zero-response MAE is
**9.209512 W**, compared with run4 online's
**0.003350 W**. These are different geometries, so their MAEs should not
be interpreted as a single accuracy scale. New training coverage includes difficult response behavior.

| Cohort | Designs | Nominal minimum [W] | Median \|ΔP\| [W] | ΔP RMS [W] | Maximum \|ΔP\| [W] | \|ΔP\| > frozen scale |
| --- | --- | --- | --- | --- | --- | --- |
| Original stable training | 63 | 64.19447 | 0.007215046 | 8.573228 | 60.8899 | 22/252 |
| New supplemental training | 17 | 14.96528 | 0.04413117 | 24.48272 | 146.5234 | 19/68 |
| Fixed validation | 15 | 280.9325 | 0.006795129 | 0.07869695 | 0.2926906 | 0/60 |
| Reserved test | 5 | 281.8964 | 0.004845163 | 0.02932009 | 0.08220014 | 0/20 |

The supplemental response RMS is **24.48 W**, versus **8.57 W** on the original 63 stable training
designs, and maximum |ΔP| is **146.52 W**, versus **60.89 W**. The new all-five G range reaches down to
**0.0000920**, compared with **0.001432** in the original stable training subset. These are more than
seventeen additional examples from an unchanged interior distribution. They extend toward difficult
stable edges, with lower nominal powers and a wider response range. All new labels are nonzero with
valid fixed input q, so these differences are not explained by missing or failed labels.

| Checkpoint | Nominal MAE [W] | All-row MAE [W] | ΔP MAE [W] | ΔP / zero baseline | Full-cost MAE |
| --- | --- | --- | --- | --- | --- |
| Run1 base | 85.09359 | 83.96862 | 9.267362 | 1.006282 | 1.816227 |
| Run1 final | 87.5502 | 86.12048 | 9.315023 | 1.011457 | 1.921387 |
| Run2 base | 65.30755 | 67.60938 | 9.206076 | 0.9996269 | 1.798811 |
| Run2 final | 58.94783 | 61.2546 | 9.194321 | 0.9983505 | 1.795868 |
| Run3 base | 49.93044 | 51.55055 | 8.82758 | 0.9585285 | 1.720563 |
| Run3 final | 45.89545 | 48.00583 | 8.746109 | 0.9496821 | 1.704395 |
| Run4 base | 34.9083 | 37.53184 | 8.079452 | 0.8772943 | 1.60077 |
| Run4 final | 34.55347 | 36.91348 | 7.963072 | 0.8646573 | 1.582381 |

Run4 final response MAE on its seventeen new training designs is **7.963072 W**,
an improvement over earlier models on those same labels but still **0.8647×**
the zero-response baseline. This is exposed training replay, not held-out generalization. Substantial error
even on fitted additions means that data availability alone has not produced accurate response fitting.
Label dynamic range, representation, loss balance, and optimization remain hypotheses; this audit does
not measure gradients or prove which mechanism caused the tradeoff.

![Supplemental training cohort metrics](../../analysis/surrogate_diagnostics/outputs/stencil_run4_checkpoints/supplemental_training_metrics.png)

## Online response shape and fine-tuning

Run4's original online nominal MAE improves **17.13%** and response MAE
**6.16%** relative to run3, on different chosen designs. However, its response error is
**1.161×** its own zero-response baseline, whereas run3 was
approximately **0.993×**. Run4 does not beat the flat baseline online.
Full-cost MAE is **1.31% higher**, despite the smaller watt response error.

| Metric | Run1 | Run2 | Run3 | Run4 |
| --- | --- | --- | --- | --- |
| Correct signs at \|true ΔP\| > 0.0001 W | 93/160 | 155/160 | 107/160 | 90/160 |
| NN predicts both ITM partners lower power / 40 | 21 | 39 | 15 | 18 |
| NN predicts both ETM partners lower power / 40 | 13 | 36 | 23 | 12 |
| ITM odd-response MAE [mW] | 4.173128 | 5.306837 | 2.926268 | 2.287147 |
| ETM odd-response MAE [mW] | 2.85594 | 7.997024 | 2.116505 | 1.724305 |
| ITM even-response MAE [mW] | 4.775932 | 3.721541 | 2.616699 | 2.90345 |
| ETM even-response MAE [mW] | 4.922877 | 5.115879 | 3.851271 | 3.907678 |

All 160 true online responses decrease power in each run. A constant negative sign would therefore
score 100%; sign accuracy alone is weak evidence here. Run4 gets **90/160**, down from run3's 107/160.
No responses exceed the older 0.1 W significance threshold. The objective uses absolute response
magnitudes, so signs and the full cost measure different aspects of fit.

![Original online responses](../../analysis/surrogate_diagnostics/outputs/stencil_run4_trajectory/online_responses.png)

| Run | Own forty selected designs evaluated with | Nominal MAE [W] | ΔP MAE [mW] | Full-cost MAE |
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
| Run4 | Original pre-update model | 1.869183 | 3.890502 | 0.0003675047 |
| Run4 | Immediately updated model | 1.901077 | 4.77534 | 0.0004690283 |
| Run4 | Final model: exposed replay | 2.425702 | 5.434156 | 0.0005663922 |

Each pre/post pair uses the same new design around its own update. Final replay includes exposure to
that feedback. For run4, immediate updates improve nominal error on
**21/40** designs, response error on
**14/40**, and full-cost error on
**22/40**. Later replay need not preserve the latest local accuracy.

| Same feedback labels | Final checkpoint | Nominal MAE [W] | ΔP MAE [mW] | ΔP / zero | Fitting exposure |
| --- | --- | --- | --- | --- | --- |
| Run1: 40 designs | Run1 final | 1.75984 | 12.47322 | 3.997202 | Own feedback replay |
| Run1: 40 designs | Run2 final | 0.9037382 | 20.7482 | 6.649026 | No fitting of these labels |
| Run1: 40 designs | Run3 final | 3.200147 | 29.40454 | 9.423061 | No fitting of these labels |
| Run1: 40 designs | Run4 final | 0.6702725 | 45.37986 | 14.54256 | No fitting of these labels |
| Run2: 40 designs | Run1 final | 1.77212 | 121.2462 | 38.02608 | No fitting of these labels |
| Run2: 40 designs | Run2 final | 1.66201 | 5.453013 | 1.710212 | Own feedback replay |
| Run2: 40 designs | Run3 final | 3.114711 | 33.75054 | 10.58508 | No fitting of these labels |
| Run2: 40 designs | Run4 final | 0.8499105 | 35.87829 | 11.2524 | No fitting of these labels |
| Run3: 40 designs | Run1 final | 2.990799 | 286.0014 | 68.483 | No fitting of these labels |
| Run3: 40 designs | Run2 final | 1.213467 | 58.74008 | 14.06531 | No fitting of these labels |
| Run3: 40 designs | Run3 final | 2.65752 | 7.665753 | 1.835564 | Own feedback replay |
| Run3: 40 designs | Run4 final | 1.858951 | 43.27202 | 10.36148 | No fitting of these labels |
| Run4: 40 designs | Run1 final | 1.380652 | 74.33287 | 22.1886 | No fitting of these labels |
| Run4: 40 designs | Run2 final | 0.4027774 | 21.70622 | 6.479376 | No fitting of these labels |
| Run4: 40 designs | Run3 final | 2.990974 | 8.739668 | 2.608819 | No fitting of these labels |
| Run4: 40 designs | Run4 final | 2.425702 | 5.434156 | 1.622113 | Own feedback replay |

Compare models within each cohort. Final own-feedback entries are fitted replay; other feedback labels
are unfitted by that model but adaptive and spatially correlated. They are not interchangeable test sets.

![Checkpoint and feedback evolution](../../analysis/surrogate_diagnostics/outputs/stencil_run4_checkpoints/checkpoint_and_feedback_evolution.png)

![Run4 best round: original and final responses](../../analysis/surrogate_diagnostics/outputs/stencil_run4_notebook/selected_round_17_responses.png)

## Checkpoint selection

| Run | Selected epoch | Power-loss minimum epoch | Nominal loss | Weighted ΔP loss | Joint score | ΔP share |
| --- | --- | --- | --- | --- | --- | --- |
| Run1 | 260 | 975 | 1.22575 | 0.04962679 | 1.275376 | 3.89% |
| Run2 | 25 | 980 | 1.377257 | 0.1911644 | 1.568422 | 12.19% |
| Run3 | 260 | 365 | 0.1374639 | 0.1313705 | 0.2688344 | 48.87% |
| Run4 | 235 | 585 | 0.07341842 | 0.3656214 | 0.4390398 | 83.28% |

Run4 selects base epoch **235**, while the diagnostic all-row power minimum is at **585**.
The weighted response term contributes **83.28%** of the selected joint validation score, versus
**48.87%** in run3. These are loss-value shares, not measured gradient shares. Run3 and run4 use the same
fifteen validation designs, lambda and denominator, so their selected joint scores can be compared directly.
Run1 uses another response scale, and run2's selection includes five additional unstable groups.
All selected-weight component reconstructions pass; the largest run4 score residual is
**4.55e-15**.
Alternative-epoch weights were not saved, so this does not replay counterfactual selections or searches.

![Base training histories](../../analysis/surrogate_diagnostics/outputs/stencil_run4_notebook/base_training_histories.png)

## Existing 50×50 Finesse grid

All eight models use the same **1,946 all-five-stable points**, including **697** with true cost below 0.003.
Every eligible point receives native beam tracing plus NN inference. The 554 excluded geometries are
counted separately from invalid NN costs. Run1 final has six invalid costs; all other models have zero.
A secondary eight-model complete-case comparison uses the same 1,940 finite points for every model.
All **72** production-adapter arithmetic checks agree. No new Finesse powers are solved.

| Checkpoint | Finite / eligible | Invalid in domain | Cost MAE | Core cost MAE | Median absolute relative error |
| --- | --- | --- | --- | --- | --- |
| Run1 base | 1946/1946 | 0 | 0.2792567 | 0.07835098 | 1754.58% |
| Run1 final | 1940/1946 | 6 | 0.2838136 | 0.08111466 | 2029.52% |
| Run2 base | 1946/1946 | 0 | 0.2327145 | 0.0177892 | 356.83% |
| Run2 final | 1946/1946 | 0 | 0.2303586 | 0.0149404 | 308.01% |
| Run3 base | 1946/1946 | 0 | 0.2035559 | 0.009562995 | 315.76% |
| Run3 final | 1946/1946 | 0 | 0.1997952 | 0.01093407 | 353.48% |
| Run4 base | 1946/1946 | 0 | 0.2025749 | 0.0191935 | 646.77% |
| Run4 final | 1946/1946 | 0 | 0.1969549 | 0.01495021 | 552.36% |

Run4 final's overall mean cost error improves **1.42%** against run3,
but its core-region mean error worsens **36.73%**. Median absolute
relative error rises from **353.48%** to
**552.36%**.
Relative error is `abs(predicted−true)/true`. A small improvement in an edge-sensitive global mean does
not establish better calibration in the useful low-cost region.

![Eligible grid and cached Finesse costs](../../analysis/surrogate_diagnostics/outputs/stencil_run4_grid/stability_domain.png)

![Run4 predicted cost surfaces and relative errors](../../analysis/surrogate_diagnostics/outputs/stencil_run4_grid/overview.png)

| NN grid minimum | ITM ROC [m] | ETM ROC [m] | Predicted cost | Cached Finesse cost | True rank / 1946 | Gap above cached best |
| --- | --- | --- | --- | --- | --- | --- |
| Run1 base | -2591.143 | 2663.367 | 0.004652082 | 0.002484331 | 46 | 0.901% |
| Run1 final | -2591.143 | 2561.327 | 0.004831657 | 0.002510271 | 90 | 1.955% |
| Run2 base | -2425.837 | 2663.367 | 0.005103318 | 0.002541421 | 146 | 3.220% |
| Run2 final | -2536.041 | 2714.388 | 0.00327132 | 0.002489445 | 55 | 1.109% |
| Run3 base | -2811.551 | 3275.612 | 0.00346623 | 0.002724631 | 418 | 10.661% |
| Run3 final | -2756.449 | 2255.204 | 0.002363581 | 0.002605355 | 248 | 5.817% |
| Run4 base | -2591.143 | 2306.224 | 0.006196783 | 0.002659654 | 328 | 8.022% |
| Run4 final | -2536.041 | 2459.286 | 0.002703352 | 0.002581119 | 210 | 4.832% |

The eligible cached best remains **0.002462142438**, at ITM
**-2756.448980 m**, ETM **2714.387755 m**. Run4's online best is
**4.333% above** this sampled minimum.
Run4 final's predicted grid minimum has true cached rank **210**, versus run3's **248** and run2's **55**.
Its true cost gap is **4.832%**, versus run3's **5.817%** and run2's **1.109%**.

The cached best ranks previously simulated grid points; the predicted best minimizes NN cost; the online
best ranks forty Finesse-verified PSO candidates. None proves a continuous global optimum. The cache
stores costs rather than five powers, so true grid ΔP MAE cannot be recovered. Its objective/detector/step
are checked, but it lacks a complete optical-model source hash and has no asserted spatial independence.

## Recommendation

1. **Keep run1's best verified online design as the incumbent and retain the all-five g gate.** The
   constraint meets the specified geometry requirement. It does not guarantee a better trained model.
2. **Do not attribute run3's regression simply to having 63 rather than 80 training designs.** Restoring
   eighty with these added geometries did not improve the same validation or reserved-test responses.
   Count and chosen coverage changed together, so this also does not show that more data is harmful.
3. **A beam-size input experiment is now a reasonable next comparison.** Use exactly run4's labels,
   split, g policy, loss, normalization policy, update budget and recorded seed schedule; append only
   nominal ITM and ETM beam radii from the cheap trace. The NN continues to predict nominal power and
   four signed responses directly. These features are derived from geometry, so they add a potentially
   useful representation rather than independent physical information. Preserve the existing ROC
   normalization; fit new beam-feature statistics using training designs only and freeze them during
   feedback. Improvement remains a hypothesis.
4. **Judge any next representation on common labels and verified search costs.** Keep the existing
   fifteen-design selection cohort fixed; use the already-examined five-design test for diagnostic
   comparisons and reserve additional untouched designs for a later final claim. Additional matched seeds
   would establish whether small verified cost differences repeat.

No training, next-run preparation, production setting changes, or new simulations were performed for this analysis.

## Reproduce and inspect

Restricted numeric/graph readers and safe weights-only checkpoint loading preserve the original artifacts.
Each audit records and verifies source hashes. The notebook uses completed CSV/JSON evidence only.
All **104 diagnostics regression tests pass**. The final preservation check verifies **519 existing
run, data, model, evaluation and plan artifacts unchanged**; all nine notebook code cells execute successfully.

- [Trajectory and controls](../../analysis/surrogate_diagnostics/outputs/stencil_run4_trajectory/summary.json)
- [Detailed frozen controls](../../analysis/surrogate_diagnostics/outputs/stencil_run4_trajectory/controls.json)
- [Original online rounds](../../analysis/surrogate_diagnostics/outputs/stencil_run4_trajectory/online_rounds.csv)
- [Checkpoint, cohort and test audit](../../analysis/surrogate_diagnostics/outputs/stencil_run4_checkpoints/summary.json)
- [All checkpoint checks](../../analysis/surrogate_diagnostics/outputs/stencil_run4_checkpoints/checkpoint_audit.csv)
- [Same-cohort metrics](../../analysis/surrogate_diagnostics/outputs/stencil_run4_checkpoints/cohort_metrics.csv)
- [Original, supplemental and test label distributions](../../analysis/surrogate_diagnostics/outputs/stencil_run4_checkpoints/label_distributions.json)
- [Reserved-test results by design](../../analysis/surrogate_diagnostics/outputs/stencil_run4_checkpoints/reserved_test_by_design.csv)
- [Independent reserved-test reconstruction](../../analysis/surrogate_diagnostics/outputs/stencil_run4_checkpoints/reserved_test_checks.csv)
- [Recomputed reserved-test metrics](../../analysis/surrogate_diagnostics/outputs/stencil_run4_checkpoints/reserved_test_recomputed.csv)
- [Per-update metrics](../../analysis/surrogate_diagnostics/outputs/stencil_run4_checkpoints/feedback_pre_post.csv)
- [Later-feedback transfer](../../analysis/surrogate_diagnostics/outputs/stencil_run4_checkpoints/feedback_transfer.csv)
- [Grid metrics, minima and provenance](../../analysis/surrogate_diagnostics/outputs/stencil_run4_grid/summary.json)
- [Common-domain grid metrics](../../analysis/surrogate_diagnostics/outputs/stencil_run4_grid/metrics.csv)
- [NN grid minima](../../analysis/surrogate_diagnostics/outputs/stencil_run4_grid/minima.csv)
- [Native adapter checks](../../analysis/surrogate_diagnostics/outputs/stencil_run4_grid/native_adapter_spotchecks.csv)
- [Derived interpretation metrics](../../analysis/surrogate_diagnostics/outputs/stencil_run4_report/interpretation_metrics.json)
- [Final validation and artifact-preservation checks](../../analysis/surrogate_diagnostics/outputs/stencil_run4_report/validation.json)

Choose new output directories when repeating audits. Builders read the canonical completed folders above.

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_replenishment_run_audit --output analysis/surrogate_diagnostics/outputs/stencil_run4_trajectory_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_replenishment_checkpoint_audit --output analysis/surrogate_diagnostics/outputs/stencil_run4_checkpoints_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_replenishment_grid_audit --output analysis/surrogate_diagnostics/outputs/stencil_run4_grid_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_stencil_run4_notebook.py --execute
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_stencil_run4_report
```

The HTML embeds figures and linked CSV/JSON evidence for sharing. Earlier reports:
[run1](../../analysis/surrogate_diagnostics/STENCIL_RUN1_FINDINGS.html), [run2](../../analysis/surrogate_diagnostics/STENCIL_RUN2_FINDINGS.html), [run3](../../analysis/surrogate_diagnostics/STENCIL_RUN3_FINDINGS.html).
