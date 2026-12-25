# Stencil beam-radius BAX run 1

Finesse returned both radii on **40 of 40**
attempts. The best verified cost was **0.557332**, a
**0.00%** improvement from the starting incumbent. The best geometry came
from the initial training cache. The lowest new cost was **46.9491** in round 22. The median new cost was **52,058**.

The earlier one-shot PSO pilot verified **0.505298**. It used a different fit and query budget. The continuous analytic reference is **0.504157**.

## Feedback and acquisition

| Geometry | ITM ROC (m) | ETM ROC (m) | Cost |
| --- | ---: | ---: | ---: |
| Initial verified best | -2175.612 | 2206.508 | 0.55733197 |
| Final verified best | -2175.612 | 2206.508 | 0.55733197 |
| Best new Finesse trace (round 22) | -2333.047 | 1761.281 | 46.949086 |
| Notebook grid minimum | -2095.224 | 2102.143 | 0.50628168 |

The runner ranked measurement candidates by expected information gain about
the PSO minimum. Predicted cost served as a tie-break. The cost tie-break applied in 0 of 40 rounds.
Even the selected query with the lowest dropout-mean predicted cost was above
**1,116** in beam-cost units.

![Finesse costs, acquisition uncertainty, and analytic quality of sampled PSO minima by round](outputs/stencil_beam_bax_run1_report/feedback_progress.png)

**38 of 40** queries were at cavity
stability product g > 0.95, with the stability boundary at g = 1.
The median queried g was **0.99193**.
The closest query to the continuous reference was
**143 m** away in the two ROC
coordinates. A typical query was
**207 m**
from the nearest PSO minimum in its own round.

![Finesse queries and sampled PSO minima on the held-out notebook cost map](outputs/stencil_beam_bax_run1_report/query_locations.png)

The initial model already produced PSO minima near the useful region.
The notebook's analytic beam formula scored **57 of 64**
round-one minima below **0.55**.
That fell to **5 of 64** by the last
acquisition. These are analytic evaluations of saved ROC pairs. The sampled
minimizer entropy went from **3.497** to
**3.641 nats** across those acquisitions, which used
fresh dropout masks each round.

## Held-out grid before and after feedback

| Metric | Base checkpoint | Round 40 checkpoint |
| --- | ---: | ---: |
| All stable points · ITM radius MAE (mm) | 1.76511 | 2.97162 |
| All stable points · ETM radius MAE (mm) | 3.33416 | 4.39755 |
| All stable points · cost MAE | 3309.73 | 3495.72 |
| Within 5% of the reference minimum · ITM radius MAE (mm) | 2.5822 | 18.2269 |
| Within 5% of the reference minimum · ETM radius MAE (mm) | 3.10766 | 18.3275 |
| Within 5% of the reference minimum · cost MAE | 0.0764692 | 71.8869 |
| All stable points · median absolute cost error | 0.0143408 | 0.0201902 |
| All stable points · Spearman rank correlation | 0.974386 | 0.880725 |
| Lowest predicted points shared with the reference basin | 5 / 9 | 0 / 9 |
| Reference cost at surrogate grid minimum | 0.514097 | 0.578486 |

![Base, final, and reference costs near the notebook grid minimum](outputs/stencil_beam_bax_run1_report/basin_costs.png)

At the true notebook grid minimum, the final MLP predicted
**77.80/78.15 mm** radii (ITM/ETM)
against the reference **56.06/56.26 mm**.
That raised its predicted beam cost at the same geometry from
**0.6615** at round zero to **149.2** at round 40.
The reference cost was **0.506282**. The exaggerated radii raised
the clipping loss in the low-cost interior.

The notebook grid is discrete. A continuously selected design can have lower
cost than its best grid point. Large loss penalties near the stability
boundary can dominate the mean cost error, so the table also shows median
error and accuracy in the low-cost basin. The results describe this run's
combination of dropout model, acquisition, and replay schedule.

## Saved evidence

[Run summary, round records, and source hashes](outputs/stencil_beam_bax_run1_report/evidence.json)
