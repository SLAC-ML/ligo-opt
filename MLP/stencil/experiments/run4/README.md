# Prepared stencil run4

This folder contains the geometry-only plan. No new Finesse powers, production
model checkpoints, or PSO feedback have been generated during preparation.

| Cohort | Existing designs | New designs | Final designs |
| --- | ---: | ---: | ---: |
| Training | 63 | 17 | 80 |
| Validation for checkpoint selection | 15 | 0 | 15 |
| Separate post-training test | 0 | 5 | 5 |

The original 500-row HDF5 and its split remain unchanged. Its 22 excluded
designs stay on disk for provenance. The 17 training additions produce 85 new
power labels; the five test additions produce 25 labels after training finishes.

[`manifest.json`](manifest.json) freezes roles, coordinates, sampling seed 10402,
strict all-five stability, bounds, and source hashes. [`designs.csv`](designs.csv)
provides the same coordinates in a small table. All new nominal geometries are
distinct from the 100 original initial and 120 saved run1–run3 feedback designs.
Selection uses geometry only. Stable low-power or failed-lock labels are kept.

Launch from the repository root:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m archive.run
```

The launch generates the separate training extension, checks 80 training and
15 validation designs, trains fresh weights, and completes the 40 feedback
rounds. It saves `final_result.pkl` before generating reserved test labels and
comparing all eight run1–run4 base/final checkpoints on those same labels.
Results go to `MLP/stencil/data/run4/` and `MLP/stencil/models/run4/`.
Test tables go to `MLP/stencil/data/run4/evaluation/`.

Lambda 10, scale multiplier 0.1, effective scale 0.892519708813148 W, run2 input
normalization, float64 architecture, optimizer-update budget, feedback weight
100, split seed 9302, and PSO seed schedule 1730–1769 remain fixed. The new test
labels never enter fitting, replay, checkpoint selection, or PSO.
