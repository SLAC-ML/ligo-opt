# Stencil run5: beam inputs improve response fitting, but worsen optimization

## Main result

**Nominal beam-size inputs helped fit the response map, but did not produce a better optimizer.**
Against run4, run5 final reduces signed-response MAE by **45.4%** on the same fifteen
validation designs and **43.8%** on the same five examined evaluation designs.
However, its best Finesse-verified cost is **0.002905695388** in round **39**:
**13.1% higher than run4**, and
**16.6% higher than run1**.
Mean verified cost is **27.7% higher than run4**.
Run1 round1 remains the best verified design among the saved online runs.

The cached-grid result shows the same distinction. Run5 final has lower average cost error, yet its
selected grid point has true rank **717/1946**, **22.714% above the cached best**. Run4 final selects
rank **210/1946**, **4.832% above the cached best**. Better average error did not yield better local ranking.

All forty feedback rounds and ten-model post-training evaluation completed. This analysis reads saved
powers/checkpoints and performs NN inference and beam tracing only; no training, PSO or new Finesse
power solves were run. Open [the executed overview](results_overview_stencil_run5.ipynb).

## What changed, and what stayed controlled

The float64 NN input is now `[ITM_Rc, ETM_Rc, ln(w_ITM/1m), ln(w_ETM/1m)]`, with a
`4 → 64 → 64 → 5` network and the same nominal/odd/even output heads. The two beam radii and nominal
input q come from one unforced nominal beam trace. The four perturbations still keep that nominal q fixed.
The NN directly predicts nominal power and signed responses; no analytic power model or residual target is used.
Beam radii are determined by geometry here: they change the representation, not the available physical information.

The original 500 labels, 85 supplemental training labels, 25 evaluation labels and their sample CSVs are
**byte-identical to run4**. Training begins with **80 designs**, selection uses the same **15 validation
designs**, and post-training comparison uses the same **five already examined evaluation designs**.
Initial labels are reused, while all forty feedback stencils are run5's own newly chosen designs.
Final fitting includes 120 designs. Evaluation labels never enter fitting, replay, normalization or selection.

Run4/run5 recorded settings match outside the declared input representation and run/path identifiers:
all-five g gate, lambda **10**, reference scale **8.92519708813148 W**, multiplier **0.1**, effective scale
**0.892519708813148 W**, feedback weight **100**, split seed **9302**, 1000/20 epochs,
**25,940 planned optimizer updates**, PSO seed **1729** and round seeds **1730–1769**.
The first two normalization entries exactly match run2/run4; log-radius statistics use only the eighty
training designs. Every normalization entry and response scale stays frozen through feedback.
Weights start fresh; changing input width also changes initialization tensor shapes, so one schedule
does not isolate a universal causal effect of beam features.

All **41 run5 checkpoints** pass source, population, replay, scale, cache, normalization and update-budget
checks. Selection scores reconstructed from saved weights agree within
**5.91e-15**. The saved ten-model evaluation reconstructs
with maximum metric residual **0**.
All 200 feedback graphs match their recorded powers/steps and have valid fixed q and all-five stability.
Saved controls and preflight support the intended experiment; they are not a complete execution replay.

## Original online search results

| Metric | Run1 | Run2 | Run3 | Run4 | Run5 |
| --- | --- | --- | --- | --- | --- |
| Best verified cost | 0.002491834 | 0.002497888 | 0.002573588 | 0.002568836 | 0.002905695 |
| Best round | 1 | 27 | 14 | 17 | 39 |
| Mean verified cost | 0.002503181 | 0.002520762 | 0.002669101 | 0.002585743 | 0.00330305 |
| Median verified cost | 0.002503153 | 0.002517719 | 0.002611543 | 0.002583878 | 0.00338378 |
| Final verified cost | 0.002501828 | 0.002522863 | 0.002575969 | 0.002587501 | 0.002951997 |
| Online nominal MAE [W] | 1.460864 | 1.536195 | 2.255487 | 1.869183 | 2.949422 |
| Online response MAE [W] | 0.005518675 | 0.006748827 | 0.004145759 | 0.003890502 | 0.008783466 |
| Zero-response MAE on own designs [W] | 0.003120487 | 0.003188502 | 0.004176239 | 0.003350048 | 0.008496156 |
| Response / zero baseline | 1.76853 | 2.116614 | 0.9927015 | 1.161327 | 1.033816 |
| Online full-cost MAE | 0.0004851242 | 0.001010133 | 0.0003627413 | 0.0003675047 | 0.0006029295 |

Online MAEs use different adaptively chosen geometries in each run; these are not same-location accuracy
comparisons. Run5's forty nominal powers remain near 282.09 W, so failure to improve the objective is
primarily about the perturbation-sensitive region being selected, rather than finding low nominal gain.
Run5's own true response baseline is **0.008496 W**, versus run4's **0.003350 W**: it searches a less
robust neighborhood. Its online response MAE is **1.034×** the zero-response baseline.

![Original online results](outputs/stencil_run5_report/online_cost_power.png)

| Quantity | Run5 best verified design |
| --- | --- |
| Round / producing checkpoint | 39 / 38 |
| ITM ROC [m] | -2775.715552839 |
| ETM ROC [m] | 3383.698511900 |
| Finesse nominal power [W] | 282.094110633910 |
| Original NN nominal power [W] | 284.701285503363 |
| Verified full cost | 0.002905695388 |
| Original NN full cost | 0.003143950311 |
| All-five G range | 0.077550434–0.080971468 |

Retain **run1 round1**, ITM **−2572.854884122 m**, ETM **2647.875023767 m**, verified full cost
**0.002491833946**. A newer model's predicted ranking does not replace this Finesse verification.
Run5 final predicts this same design at **0.008586099**, over three times its true cost; its signed-response
MAE there is **0.030929 W**, versus a zero-response baseline of **0.003100 W**. It therefore makes an
already verified good design look worse than the region it searches. This is direct same-location
evidence of a local response error that average metrics conceal.

## Same fifteen validation designs

| Checkpoint | Nominal MAE [W] | All-power MAE [W] | Signed-response MAE [W] | Response / zero baseline | Full-cost MAE |
| --- | --- | --- | --- | --- | --- |
| Run1 base | 21.42456 | 21.43597 | 0.4455989 | 11.22501 | 0.09608821 |
| Run1 final | 18.30404 | 18.2995 | 0.501447 | 12.63187 | 0.1049223 |
| Run2 base | 4.381878 | 4.383682 | 0.1109991 | 2.796162 | 0.02055757 |
| Run2 final | 2.608809 | 2.617174 | 0.1057599 | 2.664182 | 0.02044518 |
| Run3 base | 9.366627 | 9.371191 | 0.1076736 | 2.71239 | 0.02102038 |
| Run3 final | 4.487956 | 4.498393 | 0.1607109 | 4.048443 | 0.02723704 |
| Run4 base | 7.169748 | 7.165843 | 0.1855014 | 4.672936 | 0.03829565 |
| Run4 final | 5.527128 | 5.563672 | 0.1921839 | 4.841274 | 0.03881045 |
| Run5 base | 2.506222 | 2.514932 | 0.1085916 | 2.735514 | 0.01752255 |
| Run5 final | 5.628433 | 5.663088 | 0.1049113 | 2.642803 | 0.01804818 |

Run5 final response error falls from run4's **0.192184 W** to **0.104911 W**, and full-cost error
falls by **53.5%**. Its response error is close to run2 final's
**0.105760 W**; this is a small difference, not evidence of a general advantage over run2.
The zero-response baseline remains better at **0.039697 W**; run5 final is **2.643×** that baseline.
Nominal error is slightly worse than run4 final. Run5 base's nominal MAE is **2.506 W**, rising to
**5.628 W** after feedback even though response MAE changes only from **0.108592 to 0.104911 W**.
These labels repeatedly selected checkpoints and are not an untouched final test.

![Shared validation](outputs/stencil_run5_report/shared_validation.png)

## Same five examined evaluation designs

| Checkpoint | Nominal MAE [W] | All-power MAE [W] | Signed-response MAE [W] | Response / zero baseline | Full-cost MAE |
| --- | --- | --- | --- | --- | --- |
| Run1 base | 11.35182 | 11.44481 | 0.4114047 | 22.66379 | 0.09821918 |
| Run1 final | 7.681012 | 7.714118 | 0.422426 | 23.27094 | 0.09746788 |
| Run2 base | 4.366175 | 4.362937 | 0.09493558 | 5.229887 | 0.01739258 |
| Run2 final | 1.087301 | 1.097316 | 0.08223282 | 4.530107 | 0.01425191 |
| Run3 base | 8.375355 | 8.381288 | 0.1705521 | 9.395509 | 0.03851631 |
| Run3 final | 2.896407 | 2.906558 | 0.1939453 | 10.68422 | 0.04270889 |
| Run4 base | 5.86631 | 5.905536 | 0.2726723 | 15.02119 | 0.05896426 |
| Run4 final | 4.635611 | 4.653333 | 0.2664194 | 14.67673 | 0.057845 |
| Run5 base | 8.11559 | 8.118019 | 0.1190055 | 6.555868 | 0.02603675 |
| Run5 final | 8.872113 | 8.873162 | 0.1498266 | 8.253768 | 0.03238902 |

Run5 final response error improves on run4 for **3/5** individual designs, and mean full-cost error
falls by **44.0%**. Nominal-power MAE instead rises by
**91.4%**, to **8.872 W**.
The response baseline is **0.018153 W**: run5 final is still **8.254×** worse than predicting zero response.
Run2 final remains better here on nominal power, signed response and full cost.

Within run5, feedback worsens evaluation response MAE from **0.119005 to 0.149827 W** and cost MAE
from **0.026037 to 0.032389**. Thus the new representation helps relative to run4 but fine-tuning does
not improve these reused labels. All requested validation/evaluation predictions are finite with valid
native traces; these differences are not caused by silently dropping difficult designs.

These five designs were examined after run4 and reused to develop run5. They are a small development
comparison, not a fresh independent final test. Twenty partner responses are not twenty independent designs.

![Examined evaluation](outputs/stencil_run5_report/examined_evaluation.png)
![Paths and individual evaluation errors](outputs/stencil_run5_report/geometry_and_per_design.png)

## Did beam features help where the model was fitted?

| Cohort | Checkpoint | Nominal MAE [W] | Response MAE [W] | Response / zero baseline | Full-cost MAE |
| --- | --- | --- | --- | --- | --- |
| initial_train_stable | Run4 base | 14.41762 | 1.523787 | 0.8949429 | 0.3753972 |
| initial_train_stable | Run4 final | 13.10985 | 1.467579 | 0.861931 | 0.3670248 |
| initial_train_stable | Run5 base | 8.33796 | 0.4058389 | 0.2383552 | 0.06921837 |
| initial_train_stable | Run5 final | 8.018206 | 0.3404028 | 0.1999236 | 0.05345924 |
| supplemental_training | Run4 base | 34.9083 | 8.079452 | 0.8772943 | 1.60077 |
| supplemental_training | Run4 final | 34.55347 | 7.963072 | 0.8646573 | 1.582381 |
| supplemental_training | Run5 base | 17.82339 | 2.708403 | 0.2940875 | 0.4226306 |
| supplemental_training | Run5 final | 19.95527 | 2.404848 | 0.2611265 | 0.3799943 |

Yes. On the original 63 stable training designs, final response MAE falls from **1.46758 to 0.34040 W**;
on the same seventeen supplemental designs it falls from **7.96307 to 2.40485 W**. Both beat their own
zero-response baselines. Beam features substantially help fitting the larger response regimes in these
exposed cohorts. These are training errors, so they do not establish held-out accuracy or useful search ranking.

## What happens during the forty fine-tuning updates?

| Prediction stage on the same forty run5 designs | Nominal MAE [W] | Response MAE [W] | Full-cost MAE |
| --- | --- | --- | --- |
| pre | 2.949422 | 0.008783466 | 0.0006029295 |
| post | 3.015448 | 0.007866651 | 0.0004095096 |
| final | 3.494282 | 0.009929657 | 0.0007731927 |

`pre` reconstructs each original prediction using the checkpoint that selected the design; `post` uses
the immediately updated checkpoint; `final` replays all forty locations with round40. Post/final have
fitting exposure. Immediate response error improves modestly, but final replay is worse than the original
pre-update mean. Newest-design weight 100 therefore does not guarantee durable response fitting across
all past designs or better generalization. The original online errors above are never replaced by replay.

![Matched per-update errors](outputs/stencil_run5_report/feedback_pre_post.png)

The base model selected epoch **370**; round40 selected epoch **1**.
At those checkpoints the weighted response term contributes about **78.4%** and **77.0%** of validation
selection score. A scalar score can improve while nominal MAE or local ranking worsens, because these
quantities weight errors differently. This observation alone does not prove a particular gradient conflict.

## Cached 50×50 grid: lower error, worse local ranking

The fixed comparison contains **1,946** all-five-stable points, excluding **554** other points. The useful
core is the same **697 points with true cost below 0.003**. All model predictions use native beam-trace
guards. There are **1,939 jointly finite points** across all ten models; the core is finite for all ten.

| Checkpoint | All-stable cost MAE | Core cost MAE | NN minimum true rank | Gap above cached best | Top-50 overlap | Core Spearman rho | Invalid / 1946 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Run1 base | 0.2792567 | 0.07835098 | 46 | 0.901% | 58% | 0.6633306 | 0 |
| Run1 final | 0.2838136 | 0.08111466 | 90 | 1.955% | 36% | 0.6777464 | 6 |
| Run2 base | 0.2327145 | 0.0177892 | 146 | 3.220% | 46% | 0.5710557 | 0 |
| Run2 final | 0.2303586 | 0.0149404 | 55 | 1.109% | 46% | 0.5957825 | 0 |
| Run3 base | 0.2035559 | 0.009562995 | 418 | 10.661% | 0% | 0.009923612 | 0 |
| Run3 final | 0.1997952 | 0.01093407 | 248 | 5.817% | 0% | 0.00572265 | 0 |
| Run4 base | 0.2025749 | 0.0191935 | 328 | 8.022% | 0% | 0.3267677 | 0 |
| Run4 final | 0.1969549 | 0.01495021 | 210 | 4.832% | 0% | 0.402374 | 0 |
| Run5 base | 0.1521968 | 0.01211613 | 874 | 33.798% | 0% | 0.1644388 | 1 |
| Run5 final | 0.1479542 | 0.01146043 | 717 | 22.714% | 0% | 0.1314994 | 1 |

Run5 final lowers all-stable cost MAE by **24.9%**
and core MAE by **23.3%** against run4.
The same conclusion holds on the common finite intersection. However, core Spearman correlation drops
from **0.4024 to 0.1315**, and both run4/run5 have **zero overlap with the true top fifty points**.
Run1 base still has the best selected-point gap (**0.901%**) and top-fifty overlap (**58%**) despite much
larger absolute cost error. A biased surface can preserve its minimum; a surface with lower average
error can distort the small differences that determine the best geometry. This is not a paradox or a
rule that better models search worse: these metrics measure different properties.

Run5 base selects (−2095.224490, 3479.693878) m: cached true cost **0.003294287**, rank **874**,
gap **33.798%**. Run5 final selects (−2811.551020, 3428.673469) m: cached true cost **0.003021405**,
rank **717**, gap **22.714%**. The cached best is (−2756.448980, 2714.387755) m with cost
**0.002462142438**. Gap means `true_cost(selected) / true_cached_best - 1`.
That cached grid cost is lower than run1's online best; the grid-best and online-best labels refer to
different candidate sets. The grid entry is an existing Finesse cost, not an NN prediction or a new
verification performed by this analysis.
Argmin/top-fifty ties use flat grid index; Spearman uses average tie ranks in the fixed core.

Each run5 checkpoint has one invalid predicted objective on stable geometry, caused by two negative
reconstructed partner powers at one point, with **zero native trace rejections**. That point is outside
the core. Run1 final has six invalid objectives. Invalid costs rank last and are explicitly counted;
they are not fabricated zero powers or silently accepted finite costs.

![Run5 maps](outputs/stencil_run5_grid/overview.png)
![All ten cost maps](outputs/stencil_run5_grid/common_domain_costs.png)
![All ten relative-error maps](outputs/stencil_run5_grid/common_domain_relative_errors.png)

The reused grid contains true objective costs, not five true powers per point. Grid power/response MAEs
cannot be recovered from it. This is a discrete diagnostic, not a continuous global optimum; the cache
has objective/grid metadata but no complete historical optical-source fingerprint.

## Recommended next step

Keep run1's verified incumbent and retain run4/run5 as separate experimental branches. Beam inputs are
promising for fitting larger responses, but this single run does not justify replacing the optimizer model.
I would next inspect **individual small responses and true cost ordering near the retained design**,
starting with the forty already saved run1 feedback stencils. Run5 final has response MAE **0.025880 W**
on those exact locations, versus their **0.003120 W** zero-response baseline; those labels already
demonstrate a local accuracy problem. Use the existing grid costs to map where ordering fails. If these
saved stencils lack adequate local coverage, a small separately assigned Finesse stencil set can extend
that diagnostic before another full run. No extra labels were generated in this analysis.

Use that evidence to test targeted coverage or relative weighting of small-response designs before
another full adaptive run. Avoid changing feature set, global scale, training coverage and weighting
together. A further global scale reduction is not automatically the right fix: current selection is
already response-dominated, and run5 lost nominal accuracy. Select changes on development data, then
check fresh evaluation designs and additional matched seeds before making a broad accuracy claim.
No new run settings were changed as part of this analysis.

## Reproducible evidence

- [Checkpoint controls and all same-cohort results](outputs/stencil_run5_checkpoints/summary.json)
- [Run5 versus run4 intervention and data checks](outputs/stencil_run5_report/summary.json)
- [All 41 checkpoint checks](outputs/stencil_run5_checkpoints/checkpoint_audit.csv)
- [Cohort metrics](outputs/stencil_run5_checkpoints/cohort_metrics.csv)
- [Per-design errors](outputs/stencil_run5_checkpoints/cohort_groups.csv)
- [Matched pre/post/final errors](outputs/stencil_run5_checkpoints/feedback_pre_post.csv)
- [Grid metrics and ranking definitions](outputs/stencil_run5_grid/summary.json)
- [Selected grid points](outputs/stencil_run5_grid/minima.csv)
- [Executed overview notebook](results_overview_stencil_run5.ipynb)
