# Stencil run8: local uncertainty-guided PSO

This report uses the 40 finalized acquisition JSON records saved by run8. It
performs no simulation, optimization, or training. The final-result file is
checked only for existence; its pickle contents are not loaded.

## Finesse-confirmed outcome

| Quantity | Saved result |
|---|---:|
| Initial best Finesse reference cost | 0.00247396258 |
| Final best Finesse reference cost | 0.00247396258 |
| Cost reduction | 0 (0%) |
| Improvement rounds / exploration rounds | 30 / 10 |
| Initial best ROC pair (ITM, ETM; m) | [-2878.9015028984577, 2748.471577430607] |
| Final best ROC pair (ITM, ETM; m) | [-2878.9015028984577, 2748.471577430607] |

Finesse reference cost is the existing physical cost calculated from Finesse
powers. Only an improvement in this reference cost updates the best design.
Each selected design's Finesse powers teach the NN during fine-tuning, including
designs that do not improve the best cost.

![Best Finesse reference cost and individual selected costs](outputs/stencil_run8_report/best_reference_cost.png)

## How PSO selected its candidates

PSO minimized `NN-predicted cost − κ × MC cost standard deviation`. The physical
cost definition remains unchanged. With κ = 0, selection used the deterministic
NN-predicted physical cost. Exploration rounds used a positive κ to favor some
uncertain predictions. The fixed dropout-mask bank was shared across candidates
within each search and refreshed for the next model update.

The search neighborhood was centered on the best Finesse-confirmed design.
The saved evidence records contain each round's actual bounds, incumbent,
coefficient, checkpoint hash, mask seed, and mask hash.

![Selected designs and initial and final best designs](outputs/stencil_run8_report/selected_rocs.png)

<!-- run8-ground-truth-overlay:start -->
## Feedback candidates on the Finesse reference map

All 40 Finesse-evaluated feedback candidates are plotted at their exact ROC
coordinates over the existing 50-by-50 cached Finesse cost grid. Blue circles
show the 30 exploitation rounds; orange triangles show the 10 exploration
rounds. Close selections overlap. The full-domain panel uses a logarithmic
cost scale, and the local zoom uses a linear scale. Cached grid cells are
shown without smoothing. These are the selected feedback candidates; internal
PSO particle positions are not included.

![All run8 feedback candidates on cached Finesse cost: full domain and local zoom](outputs/stencil_run8_report/ground_truth_overlay.png)

The green star is the initial and final best Finesse-confirmed design. The red
cross marks the minimum on the discrete cached grid. The outlined diamond
marks the best new candidate, round 39. The dashed rectangle is the actual
search window. Twenty-eight selections lie on its upper ETM boundary.

[Overlay coordinates and cached-grid provenance](outputs/stencil_run8_report/ground_truth_overlay_evidence.json)

<!-- run8-ground-truth-overlay:end -->

## NN prediction errors and dropout spread

Positive error means the NN predicted a higher cost than Finesse returned;
negative error means the NN was optimistic. Error bars show one sample standard
deviation of the MC physical-cost draws. They are not standard errors or
calibrated confidence intervals. Small dropout spread does not guarantee an
accurate prediction. Invalid Finesse results, if present, are omitted from the
error plot and do not update the best reference cost.

![Signed NN prediction error with MC spread](outputs/stencil_run8_report/prediction_error.png)

These records establish the cost trajectory for this run. They do not by
themselves establish that the acquisition strategy outperforms run7 under an
equal simulation budget.

## Saved evidence

- [Round-by-round acquisition and Finesse costs (CSV)](outputs/stencil_run8_report/rounds.csv)
- [Full finalized records, summary, and source SHA-256 hashes (JSON)](outputs/stencil_run8_report/evidence.json)

## Deterministic comparison on examined evaluation designs

These saved development-cohort metrics compare the frozen base/final models using the existing physical objective. They are separate from online Finesse improvement and were not used to choose candidates.

[Historical and run8 deterministic evaluation metrics](../../MLP/stencil/data/run8/evaluation/metrics.csv)
