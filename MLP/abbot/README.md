# Abbot and the cavity BAX loop

Run these commands from the repository root in the `ligoopt` environment.
The comparison uses the [Abbot package](https://github.com/sgasioro/abbot)
for ensemble fitting and InfoBAX. The local installation reports version
`0.4.0a1`. It is a separate dependency from the packages in
[`environment.yml`](../../environment.yml).

## Run InfoBAX

The [comparison driver](method_comparison/compare.py) starts from the first
five measurements of a saved 70-design greedy campaign. The current local
baseline lives in `MLP/abbot/runs/initial_sweep/n05_w025/`. On a fresh
checkout, follow the baseline instructions below first.

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m MLP.abbot.method_comparison.compare info --device cpu --output-dir MLP/abbot/runs/info_trial_01
```

Choose a new output directory for each trial. The runner refuses to
overwrite existing results. For GPU training, replace `cpu` with a device
such as `cuda:0`. The original comparison and plotting scripts use
`method_comparison/<method>/` when no output override is given.

1. Fit five MLPs to four signed power differences and two beam radii.
2. Score candidate geometries using Abbot's InfoBAX policy. Its goal is to
   identify the set within 1% of the minimum on a sampled cost surface.
3. Evaluate the selected point with Finesse and append its measurements.
4. Repeat through design 70, then verify one additional recommendation.

The total cost assigns 25% to perturbation and splits the remaining
weight between coating Brownian noise and round-trip loss. See the
[comparison report](method_comparison/report.md) for the recorded results.
The other method arguments are `ensemble`, `direct` and `greedy`. The last
one reads the completed baseline.

## Recreate the comparison baseline

Skip these commands if the baseline already exists. The original five
points came from a 30-design Latin hypercube. Generate that initial sample
first, then reuse its first five designs with the comparison weights.

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python run.py --run-dir MLP/abbot/runs/reference30 --initial-designs 30 --rounds 30 --seed 0
/home/xuesi.ma/.conda/envs/ligoopt/bin/python run.py --run-dir MLP/abbot/runs/initial_sweep/n05_w025 --initial-run MLP/abbot/runs/reference30 --initial-designs 5 --rounds 70 --seed 0 --perturbation-weight 0.25 --rtl-weight 0.5
```

The [standalone runner](../../run.py) uses a single MLP and MeanBAX with grid
search and Nelder–Mead refinement. It can also run independently with
different weights and budgets. For a short CPU check, use a fresh folder.

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python run.py --device cpu --initial-designs 2 --rounds 3 --run-dir MLP/abbot/runs/smoke_01
```

`config.json` records settings, `measurements.csv` records observations and
`summary.json` reports the best verified geometry. Campaigns under `runs/`
stay local. The shared [cavity helpers](../../utils/cavity_geometry.py)
define the ROC bounds, model setup and nominal beam trace.
