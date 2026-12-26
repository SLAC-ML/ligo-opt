# Direct-cost MLP diagnostic

This standalone experiment asks whether the existing two-ROC, 64×64 SiLU MLP
can reproduce **full cost directly**, using only stencil run4's saved initial
data. It does not use BAX, PSO, online feedback, new Finesse simulations, beam
features, or trained stencil weights. The existing stencil implementation is
unchanged.

**The default launcher now prepares and runs direct-cost run2 (full batch).**
Its data, seeds, architecture, loss, AdamW settings, and checkpoint criteria
match run1. The batching change is `updates_per_epoch: 13 → 1`: every update
uses all **80 training designs**, in fixed order, without shuffling. The 15
validation designs remain outside training. Run1 artifacts are preserved.

| Setting | Run1 | Run2 |
| --- | --- | --- |
| Main epochs per seed | 1,000 | 1,000 |
| Training designs per update | 6–7 | 80 |
| Updates per epoch | 13 | 1 |
| Main updates per seed | 13,000 | 1,000 |
| Capacity probe epochs | 5,000 | 5,000 |
| Capacity probe updates | 65,000 | 5,000 |

Run2 uses five fresh seeds (9302–9306), float64, learning rate 0.001, and
AdamW weight decay 0.0001. Main checkpoints still use validation selection.
Its separate full-batch capacity probe retains zero weight decay and
training-loss selection. No learning-rate schedule or new labels are added.
This compares the same number of data passes; optimizer-update counts differ.

Run1 uses the same 63 eligible original training designs plus 17 supplemental
training designs, and the same 15 validation designs. Each complete five-power
stencil produces one scalar cost target: 80 training examples and 15 validation
examples. All five geometries must pass the original stability guard. All
retained power and fixed-beam records must be valid. Preparation checks source
SHA-256 hashes, exact original split/order, supplemental roles, and normalization.

Targets are `0.5/P0 + 0.5*sum(abs(Pperturb-P0)/abs(delta_ROC))`. Training uses
MSE on log cost standardized with **training-only** target mean/population
standard deviation. The scalar head is linear, and the inverse transform is
`exp(target_mean + target_scale*output)`. ROC normalization buffers come from
the original run4 preprocessing; no trained parameters are transferred.

The five fresh seeds are 9302–9306. Each uses float64 AdamW, learning rate
0.001, weight decay 0.0001, and 1,000 epochs with **13 design batches per epoch**
(6–7 designs each). This preserves run4's 13,000-update budget. Checkpoints are
selected by validation standardized-log-cost MSE. The separate capacity probe
uses seed9302, zero weight decay, 5,000 epochs, and training-loss selection. Its
results are labeled separately and do not replace the main validation-selected
comparison.

From the repository root, validate and prepare run2 without training:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/direct_cost_mlp.py --prepare-only
```

Start run2 (five full-batch main fits, one full-batch capacity probe, then analysis):

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/direct_cost_mlp.py
```

The explicit equivalent is:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/direct_cost_mlp.py --config archive/MLP/direct_cost/configs/run2.json
```

Run2 stores prepared targets in `archive/MLP/direct_cost/data/run2/`, checkpoints and
histories in `archive/MLP/direct_cost/models/run2/`, and evaluation outputs in
`analysis/surrogate_diagnostics/outputs/direct_cost_run2/`. Its generated
reports are `DIRECT_COST_RUN2_FINDINGS.md` and `DIRECT_COST_RUN2_FINDINGS.html`.

Completed run2 now has a
[shape-focused findings report](../../analysis/surrogate_diagnostics/DIRECT_COST_RUN2_FINDINGS.html)
and [executed overview](../../analysis/surrogate_diagnostics/results_overview_direct_cost_run2.ipynb).
The main models recover the broad basin (66–74% equal-size low-cost-region
overlap), while the extended probe reaches 87% overlap and better central
ordering. Fine central contours remain less reliable than the broad landscape.
Exact-minimum accuracy is supplementary to this shape assessment. Reproduce it
from saved weights and cached labels without training or new Finesse powers:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.direct_cost_shape_audit
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_direct_cost_run2_report
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_direct_cost_run2_notebook --execute
```

The shape audit records global and core correlations, rank-based basin overlap,
and preserved source hashes in `outputs/direct_cost_run2_shape/`. The standard
`--analyze-only` command recreates the original metric report; rerun the run2
report builder afterward to restore its shape-focused conclusions.

`--device` defaults to `auto`: CUDA when available, otherwise CPU. Use
`--device cpu` or `--device cuda:0` explicitly if needed. Float64 GPU training
can be slower than CPU for this small network; the choice does not change the
data, model, seed list, or update budget. Seeds, actual device, versions, and
deterministic-algorithm settings are recorded.

The runner refuses to overwrite existing fits. `--resume` reuses completed fits
only after checking their sources/settings. Partial fits are preserved and are
not resumed mid-epoch. To regenerate analysis from all completed fits:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/direct_cost_mlp.py --analyze-only
```

That command now selects run2. To regenerate run1's original metric report,
select its saved configuration explicitly:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/direct_cost_mlp.py --config archive/MLP/direct_cost/configs/run1.json --analyze-only
```

Run1 artifacts (run2 uses the corresponding `run2` and `RUN2` paths):

- `archive/MLP/direct_cost/data/run1/`: targets NPZ/CSV, frozen configuration and provenance.
- `archive/MLP/direct_cost/models/run1/seed*/`: selected checkpoints, every-epoch histories,
  best epoch/score, update counts, and runtime metadata.
- `archive/MLP/direct_cost/models/run1/capacity_probe/`: the separate training-fit check.
- `analysis/surrogate_diagnostics/outputs/direct_cost_run1/`: metrics, predictions,
  matching-scale cost maps, error maps, parity plots, and learning curves.
- `analysis/surrogate_diagnostics/DIRECT_COST_RUN1_FINDINGS.{md,html}`: generated
  reports, with self-contained HTML.

Evaluation compares all seeds with run4's saved base predictions and nearest/
linear interpolation fitted to the same training log-cost labels. Linear
interpolation uses nearest fallback outside the training convex hull and reports
coverage. The cached grid contains 1,946 eligible stable points, including 697
with true cost below 0.003. Training/validation coordinate overlaps are identified
and excluded from held-out grid summaries. All seeds and median/range are
reported; the grid never selects an epoch or a preferred seed. The grid is an
already examined **development benchmark**, not a new independent test set.

Check training-fit errors separately from validation/grid errors. Good direct
cost generalization points toward the power/response representation or its loss
as a bottleneck. Poor held-out performance by itself does not establish that the
MLP lacks capacity; failure to fit the training set also warrants optimizer checks.

Completed run1 analysis is available in
[the findings report](../../analysis/surrogate_diagnostics/DIRECT_COST_RUN1_FINDINGS.html)
and [executed notebook](../../analysis/surrogate_diagnostics/results_overview_direct_cost_run1.ipynb).
The main models improve absolute cost accuracy but often reverse local ranking.
The capacity probe fits the core better while retaining a false global minimum.
Use the separate saved-artifact audit and report builder to reproduce the
completed interpretation without training:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.direct_cost_run_audit
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_direct_cost_run1_report
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.direct_cost_raw_output
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_direct_cost_run1_notebook
```

The standard `--analyze-only` command recreates the original metric report;
rerun the completed-run report builder afterward to add its conclusions.

The raw-output command plots `model(inputs)` before undoing target
standardization or applying `exp`: six 200×200 head-output maps and surfaces,
1,001-point ROC cuts, and autograd gradient maps. All raw-output color and
vertical scales are linear. Blanks are the external geometric mask. Figures
and raw arrays are saved under
`analysis/surrogate_diagnostics/outputs/direct_cost_run1_raw_output/` and added
to the findings report. These diagnostics load existing weights only.

Run targeted checks with:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m unittest discover -s archive/MLP/direct_cost/tests -v
```
