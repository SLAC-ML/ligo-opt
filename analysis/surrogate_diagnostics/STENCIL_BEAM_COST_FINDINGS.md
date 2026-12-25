# Stencil MLP beam-cost findings

The ROC-only surrogate guided particle swarm optimization (PSO) to a design
with a Finesse-verified cost of **0.505298**, within
**0.23%** of the continuous analytic reference. On the held-out
grid, it recovered 8 of the 9
lowest-cost points. Most of the absolute grid error came from a small set of
designs near the stability boundaries.

Jump to [beam radius prediction accuracy](#beam-radius-prediction-accuracy)
for the ITM and ETM error table.

## Finesse-verified PSO design

PSO selected ITM **-2109.869 m** and ETM
**2112.436 m**. The predicted and traced radii below
are scored with the same analytic objective.

| Quantity at the selected ROC pair | MLP prediction | Finesse beam trace |
|---|---:|---:|
| ITM spot radius (mm) | 55.445 | 54.681 |
| ETM spot radius (mm) | 55.412 | 54.751 |
| Analytic internal TEM00 loss (ppm) | 0.027024 | 0.016505 |
| Weighted round-trip loss cost | 0.013512 | 0.008252 |
| Weighted coating Brownian cost | 0.490654 | 0.497046 |
| **Total cost** | **0.504166** | **0.505298** |

The MLP overestimated both radii by about 0.7 mm. The larger predicted spots
raised the clipping term and lowered the Brownian term, so partial cancellation
left a total cost error of 0.001132.

| Reference design | ITM ROC (m) | ETM ROC (m) | Reference cost |
|---|---:|---:|---:|
| Continuous symmetric analytic reference | -2105.215 | 2105.215 | 0.504157 |
| Lowest cost on the 50 × 50 notebook grid | -2095.224 | 2102.143 | 0.506282 |
| Lowest predicted cost on that grid | -2095.224 | 2153.163 | 0.512983 |

Equal spot radii minimize clipping at fixed Brownian noise for equal apertures.
Minimizing the resulting one-dimensional cost gives a spot radius of
55.375 mm on both mirrors at a stable ROC pair within the search
bounds. PSO could select between the notebook's grid coordinates, which explains
why the verified cost is below the sampled grid minimum.

## Cost landscape

![Reference and predicted beam-cost maps on the full grid and near the minimum](outputs/stencil_beam_cost_report/cost_landscape.png)

Each tile represents a sampled ROC pair. Gray tiles indicate nominal
instability. Both columns share the same color scale within each row. The
zoom saturates above 0.658.

The model's lowest-cost grid point ranked **No. 2**
by reference cost. Cost rank correlation (Spearman ρ) was
**0.986** across the stable grid and
**0.617** within the 9
points up to 5% above the reference minimum. Broad ordering was stronger than
ordering inside the shallow basin.

## Beam radius prediction accuracy

Each output is compared with the Finesse reference radius for the same mirror
and ROC pair. Mean absolute error (MAE) is the average size of the radius
error in millimetres. The percentage in parentheses averages the absolute
error relative to each design's Finesse radius. A given millimetre
error counts as a larger percentage when the reference beam is smaller.

| Evaluation set | Designs | ITM mean absolute error | ETM mean absolute error |
|---|---:|---:|---:|
| Run 5 training split (in sample) | 80 | 0.457 mm (0.99%) | 0.473 mm (0.93%) |
| Run 5 validation split (checkpoint selection) | 15 | 0.361 mm (0.91%) | 0.462 mm (0.90%) |
| Held-out grid within 5% of the minimum reference cost | 9 | 0.690 mm (1.25%) | 0.671 mm (1.22%) |
| All stable held-out grid points | 1,997 | 1.085 mm (3.00%) | 2.031 mm (2.46%) |

The median absolute error across the held-out grid was 0.238 mm
for ITM and 0.253 mm for ETM. The 95th percentile was
3.69 mm and 5.83 mm, respectively. Signed mean error
(prediction minus reference) was +0.280 mm for ITM and
-1.108 mm for ETM. The largest ETM errors pull up its full-grid
average in millimetres.

In the upper panels below, each dot is one held-out ROC pair. The dashed
diagonal shows exact agreement between the Finesse reference on the horizontal
axis and the MLP prediction on the vertical axis.

![Spot radius accuracy and cost error on the held-out grid](outputs/stencil_beam_cost_report/prediction_errors.png)

## Accuracy near the basin and the stability boundaries

The mean absolute cost error was **0.01088** on the
9 held-out designs within 5% of the notebook minimum
and **2,762.39** across the full stable grid.
The median absolute grid cost error was **0.00495**.
The training cache required each of a nominal design's four ROC perturbations
to be stable. On the held-out grid, 51 nominally
stable points fail that criterion and account for
**90.7%** of the summed absolute cost
error. The largest error was at (-1434,
2561) m, where the model predicted a cost of
10,066 against 390,659
in the reference. Errors in large spot radii can translate into large errors
in clipping loss.

## Experiment and evidence

The float64 MLP used two nominal ROCs as inputs and fit the two log spot radii
from 80 cached Run 5 training designs. Epoch
1,494 was selected using log-radius MSE on the
15 validation designs. The 50 × 50 grid was held out from
fitting and checkpoint selection. The nominal geometry check masked
503 unstable points. The 20-particle,
100-iteration PSO run used seed 9302.

The dimensionless cost equally weights internal TEM00 loss divided by 1 ppm and
the coating Brownian proxy divided by 26 m⁻¹, using 170 mm circular apertures
on both mirrors. The notebook's 1 ppm contour is a reference for interpreting
the loss term. [Reference notebook](../../finesse_model_test/initial_model_test.ipynb)

- [Saved run summary and checkpoint provenance](../../MLP/stencil/data/beam_cost/summary.json)
- [Held-out grid predictions](../../MLP/stencil/data/beam_cost/grid_predictions.npz)
- [Trained checkpoint](../../MLP/stencil/models/beam_cost/base_beam_radii.pt)

Rebuild the report from the saved run with the repository's Python environment.

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_stencil_beam_cost_report
```
