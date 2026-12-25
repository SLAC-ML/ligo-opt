# Stencil run7: Monte Carlo dropout uncertainty

Two ROC inputs, two 64-neuron SiLU layers and 10% dropout after each hidden layer. PSO uses deterministic dropout-off predictions. The recorded uncertainty uses 64 draws before each selected design is evaluated with Finesse; post-run diagnostics use 256 draws.

**These are raw model-spread intervals, not calibrated confidence guarantees.** Validation selected checkpoints and the five evaluation designs were examined previously. More draws improve Monte Carlo precision without adding independent evaluation designs.

## Same-cohort diagnostics

| Checkpoint / cohort | Designs | Samples | Nominal MC MAE [W] | Response MC MAE [W] | Cost MC MAE | Cost interval coverage | Unavailable cost intervals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base / initial_training | 80 | 256 | 27.202 | 2.99622 | 0.660034 | 7.5% | 1 |
| base / validation | 15 | 256 | 19.5077 | 0.126792 | 0.0344279 | 20.0% | 0 |
| base / examined_evaluation | 5 | 256 | 16.6984 | 0.233446 | 0.0555265 | 0.0% | 0 |
| base / cached_grid | 1946 | 256 | unavailable | unavailable | 0.206289 | 9.3% | 13 |
| final / initial_training | 80 | 256 | 23.6026 | 2.95157 | 0.651758 | 8.8% | 1 |
| final / validation | 15 | 256 | 15.8691 | 0.11727 | 0.0304659 | 20.0% | 0 |
| final / examined_evaluation | 5 | 256 | 13.9162 | 0.213787 | 0.0505842 | 0.0% | 0 |
| final / cached_grid | 1946 | 256 | unavailable | unavailable | 0.20051 | 10.6% | 11 |

Intervals are the empirical 2.5%–97.5% quantiles. Coverage counts unavailable intervals as misses; availability and coverage conditional on available intervals are both recorded in the evidence. Any invalid cost draw makes unconditional cost moments and intervals unavailable. Raw invalid values remain in NPZ files; no draws are silently discarded or clipped. The nominal and response errors use the same joint samples, and full cost is calculated for each draw before averaging.

The initial-training cohort has fitting exposure. Four signed responses from one design are correlated. The cached grid supplies objective costs only, so power/response coverage cannot be inferred there. Dropout spread does not automatically include systematic model bias or optical model discrepancy.

## Uncertainty and error plots

![Development interval coverage](../../MLP/stencil/data/run7/uncertainty_diagnostics/coverage.png)

![Final-model uncertainty maps](../../MLP/stencil/data/run7/uncertainty_diagnostics/uncertainty_maps.png)

![Does uncertainty track cost error?](../../MLP/stencil/data/run7/uncertainty_diagnostics/error_vs_uncertainty.png)

[Aggregate metrics](../../MLP/stencil/data/run7/uncertainty_diagnostics/metrics.csv)

[Provenance and uncertainty settings](../../MLP/stencil/data/run7/uncertainty_diagnostics/summary.json)

Sample standard deviation uses ddof=1; it is not divided by the square root of the sample count. All stochastic draws, joint output covariance and validity masks remain in the [original run7 diagnostics directory](../../MLP/stencil/data/run7/uncertainty_diagnostics/). Sampling seeds and modes are recorded. No model fitting, PSO or new Finesse power solves occur in these diagnostics.

## Deterministic baseline comparison

The dropout-off prediction remains the PSO score. The same examined evaluation designs compare run7 with run4, run6 and earlier frozen models:

[Deterministic baseline evaluation metrics](../../MLP/stencil/data/run7/evaluation/metrics.csv)
