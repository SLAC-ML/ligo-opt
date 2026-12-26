# Surrogate diagnostics

Diagnose whether the MLP can reproduce fixed-q perturbation responses before
changing the production training loop. These scripts read existing HDF5 samples
and reuse `MLP.data`, `MLP.model`, `MLP.losses`, and `MLP.checkpoint`. They do not
run PSO, generate optical power simulations, or modify run 2 artifacts.

See [FINDINGS.md](FINDINGS.md) for the first run 2 audit and one-group experiments.

The completed [run8 fine-tuning check](STENCIL_RUN8_FINETUNE_CHECK.html) repeats
round 1 using saved Finesse labels and follows the NN before training and after
each of its twenty passes. The kept weights and saved training history exactly
match the original round, and source-file hashes confirm the original models
and data are unchanged. The report includes cost curves, their power/change
contributions, and the existing local Finesse map. Its reproducible entry point
is `-m analysis.surrogate_diagnostics.check_stencil_run8_finetuning`, using the
absolute ligoopt Python executable; choose fresh output/report paths to repeat
the check. This diagnostic trains a separate copy and runs no PSO or new
Finesse calculations.

Stencil run8 is prepared for local uncertainty-guided PSO; its report is not yet
complete. See the [run8 contract](../../MLP/stencil/experiments/run8/README.md),
[manifest](../../MLP/stencil/experiments/run8/manifest.json), and
[preflight record](../../MLP/stencil/experiments/run8/preflight.json). After the
run completes, `STENCIL_RUN8_FINDINGS.html` and `STENCIL_RUN8_FINDINGS.md` will
be generated here from saved acquisition and Finesse feedback records. Build or
refresh them with the required Python executable and
`-m analysis.surrogate_diagnostics.build_stencil_run8_report`. The report command
does not train models, run PSO, or generate new Finesse powers.

The stencil run7 uncertainty report is
[STENCIL_RUN7_FINDINGS.html](STENCIL_RUN7_FINDINGS.html), with
[written findings](STENCIL_RUN7_FINDINGS.md). It covers the completed two-input,
64-by-64 model with 10% dropout, all forty feedback rounds, and the saved
256-draw uncertainty diagnostics. The HTML embeds its figures and evidence.
The original samples and diagnostics remain in
`MLP/stencil/data/run7/uncertainty_diagnostics/`.

The first GP run analysis is [GP_RUN1_FINDINGS.html](GP_RUN1_FINDINGS.html), with
[written findings](GP_RUN1_FINDINGS.md) and an
[executed notebook](results_overview_gp_run1.ipynb). All forty feedback rounds
completed; the best online cost is 0.002474691 at round 8, while the initial
training incumbent remains lower at 0.002473963. The report compares saved
validation, acquisition uncertainty, fit status and the existing 50×50 grid
with earlier stencil results. Refresh with the required Python executable and
`-m analysis.surrogate_diagnostics.build_gp_run1_report`; refresh the notebook
with `analysis/surrogate_diagnostics/build_gp_run1_notebook.py --execute`.
These commands read saved data without fitting, PSO or new Finesse power solves.

The latest direct-cost analysis is the
[run2 shape-focused report](DIRECT_COST_RUN2_FINDINGS.html), with
[written findings](DIRECT_COST_RUN2_FINDINGS.md) and an
[executed notebook](results_overview_direct_cost_run2.ipynb). It assesses broad
landscape recovery, low-cost basin overlap, and finer central ordering, with
exact-minimum accuracy as supplementary evidence. Five full-batch main fits
recover 66–74% of the true low-cost region; the separate extended probe reaches
87%. The saved-weight audit is
`-m analysis.surrogate_diagnostics.direct_cost_shape_audit`, followed by
`-m analysis.surrogate_diagnostics.build_direct_cost_run2_report`, using the
absolute ligoopt Python executable. No training or new Finesse powers are used.

The completed direct-cost diagnostic is [DIRECT_COST_RUN1_FINDINGS.html](DIRECT_COST_RUN1_FINDINGS.html),
with [written findings](DIRECT_COST_RUN1_FINDINGS.md) and an
[executed overview notebook](results_overview_direct_cost_run1.ipynb). It compares
five fresh scalar log-cost MLPs against stencil run4 base and training-only
interpolation on the same initial 80/15 split. A separate capacity probe shows
better local fitting but a false global minimum. Reproduce the saved-checkpoint
audit with `-m analysis.surrogate_diagnostics.direct_cost_run_audit`, then build
the completed interpretation with
`-m analysis.surrogate_diagnostics.build_direct_cost_run1_report`, using the
absolute ligoopt Python executable shown below. No training or new simulations
are performed. The audit verifies all six fits and preserves 37 original files.

The direct-cost report and notebook also show the **raw scalar NN head** before
target de-standardization or exponentiation. Recreate its 200×200 maps,
surfaces, fine ROC cuts, and gradient plots with
`-m analysis.surrogate_diagnostics.direct_cost_raw_output`. These use linear
raw-output scales; geometric-mask gaps are identified separately from NN slopes.

The stencil run4 analysis is [STENCIL_RUN4_FINDINGS.html](STENCIL_RUN4_FINDINGS.html),
with [written findings](../../archive/stencil/STENCIL_RUN4_FINDINGS.md) and an
[executed overview notebook](results_overview_stencil_run4.ipynb). It compares
the stable-training replenishment experiment with stencil runs 1–3 on saved
trajectories, the same validation and feedback labels, seventeen supplemental
training designs, five new reserved tests, and the same cached 50×50 Finesse
grid. See [stencil run3](STENCIL_RUN3_FINDINGS.html) for the stability-filter
experiment and [stencil run2](STENCIL_RUN2_FINDINGS.html) for the earlier
response-scale experiment. The run4 analysis performs inference and beam traces
without fitting models, launching PSO, or solving new optical powers.

Open [results_overview_run2.ipynb](results_overview_run2.ipynb) or
[results_overview_run3.ipynb](results_overview_run3.ipynb) for each run's saved
results. [results_overview.ipynb](results_overview.ipynb) links to both reports.
Run all cells with the Python kernel from the `ligoopt` environment to refresh
audit plots, feature checks, metric comparisons, training curves, signed
responses, perturbation costs, and complete result/provenance tables. Each
notebook discovers new output folders for its run from saved configs and works
from the repository root or its own directory. The run 3 report includes run 2
checkpoints as reference baselines in the cross-run comparisons. Use the setup
cell to filter experiments, select any feedback group, display every group
response or saved figure, or export plots as PNG files.

Run the commands below from the repository root. Paths in configs and CLI
arguments are relative to the repository root, not the config file. Use the
repository's Python environment exactly as shown. All output directories must
be new; choose another name when repeating an experiment. Generated outputs
are ignored by Git through this folder's `.gitignore`.

## 1. Audit the available examples

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.audit_data \
  --all-data --output analysis/surrogate_diagnostics/outputs/run2_audit
```

`audit.json` reports fixed-q coverage, zero outputs, power ranges, plateau
membership, and perturbation directions. `samples.csv` records source files,
HDF5 keys, group identities, all four features, power, nominal power, and signed
differences. Source hashes make the audit traceable to exact input artifacts.

Add `--check-inference` to reconstruct features through the production beam-trace
helper. This checks that an unforced nominal trace followed by fixed-q
perturbations agrees with stored features. It runs no optical power solves.
Reconstructed ROCs come from float32 training inputs, so inspect the reported
errors and tolerances near stability boundaries before concluding that a
discrepancy is a data bug. To check only a handful of examples, omit `--all-data`.

Historical initial datasets without group metadata contain consecutive
nominal/joint-ROC-perturbation pairs. Run 3 records `design_group_size=5` and
contains nominal, ITM+, ITM−, ETM+, ETM− groups, as do feedback files. The
loader reads that metadata and checks direction ordering for every five-row
group; it never treats joint initial perturbations as individual-mirror
responses. Invalid/zero-q groups are included in audits but excluded from
diagnostic fitting by default, with their IDs recorded in `provenance.json`.
Zero output alone cannot distinguish instability from lock/solver failure in
the existing files. A fixed-q ROC perturbation combines geometry and mismatch
effects; these are not pure q-mismatch labels.

## 2. Can the model memorize five known samples?

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.tiny_fit \
  --rounds 10 --seeds 9302 \
  --output analysis/surrogate_diagnostics/outputs/round10_tiny

/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.plot_results \
  analysis/surrogate_diagnostics/outputs/round10_tiny
```

The default starts a fresh `[64, 64]` MLP, fits input scaling on the selected
training rows, and uses full-batch AdamW for 2,000 epochs with no weight decay.
Within each seed, every loss starts with identical weights and normalization,
verified by an initial-state hash. Epoch zero is included in training history
and checkpoint selection, so an experiment can retain the initial model if
training makes the monitored result worse. `--epochs` overrides the budget.

The three variants are:

| Variant | Objective |
| --- | --- |
| `center_focused` | Existing log-power loss plus narrow plateau emphasis |
| `log_smooth_l1` | Ordinary Smooth-L1 on log-power, without plateau emphasis |
| `paired` | Ordinary log-power loss plus Smooth-L1 on signed ΔPower error divided by a training-only scale |

For paired supervision, ΔPower is `P_perturbed - P_nominal`, computed **after**
`expm1`, with gradients through both predictions. Its scale is the RMS of true
training differences, floored at 1 W. The pair-term weight defaults to 1.
Each partner contributes a pair term, so feedback groups contribute four and
initial groups one. Absolute loss weights each row equally. The loss does not
assume that perturbation always lowers power.

All variants select their checkpoint using the same dimensionless score:

`power_MAE / training_power_RMS + delta_MAE / training_delta_RMS`

Both scales have configurable floors and are saved. Tiny-fit monitors the
training set. This common score avoids selecting one variant using a different
notion of success. It is deliberately a diagnostic, not an exact reproduction
of production checkpoint selection or the 20-epoch feedback procedure.

For round 10, the known ETM− response is approximately 37.20 → 50.61 W,
or +13.41 W. Check both absolute powers and ΔPower. An initial useful target
is less than 0.1 W error on multi-watt differences; this is a diagnostic target,
not a guaranteed result. A single group holds q constant, so success proves
local ROC-response fitting, not learned dependence on q.

## 3. Expand to several groups and test existing scaling

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.tiny_fit \
  --output analysis/surrogate_diagnostics/outputs/run2_five_groups

/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.tiny_fit \
  --config analysis/surrogate_diagnostics/configs/tiny_fit_checkpoint.json \
  --output analysis/surrogate_diagnostics/outputs/run2_warm_start
```

The first command compares rounds 1, 10, 20, 30, and 40 over three random
initializations. The second starts every variant from the run 2 base checkpoint
and preserves its normalization. It uses one seed because full-batch training
from identical pretrained weights has no seed-dependent randomness here.

Small-set normalization can amplify ROC displacements compared with production
scaling. Compare scratch/local-scaling and warm-start/original-scaling results
before attributing improvement solely to a loss. To separate initialization
from scaling, make a copy of the warm-start config and change `normalization`
to `training`; this intentionally changes the initial function as well as the
coordinates. Record that intervention rather than calling it equivalent.

## 4. Check generalization only after the tiny-fit diagnostic

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.tiny_fit \
  --config analysis/surrogate_diagnostics/configs/generalization.json \
  --output analysis/surrogate_diagnostics/outputs/run2_generalization
```

This uses fresh weights, complete disjoint groups, and training-only input/loss
scales. The config explicitly lists 70/15/15 randomly partitioned initial
designs, plus feedback rounds 1–24 / 25–32 / 33–40. Invalid fixed-q groups are
excluded and reported; actual counts may be smaller. Checkpoints are selected
on validation, and test data is evaluated only after selection. The loader
rejects cross-split reuse of a group or an exact nominal geometry.

Nearby PSO geometries remain correlated even when group IDs differ. This split
measures performance on saved held-out designs; it is not a spatial extrapolation
benchmark. Repeatedly choosing settings or loss variants from test results
invalidates the holdout. Use validation for choices and reserve a separate final
test set when moving from diagnosis to a production claim. Generalization mode
rejects pretrained initialization because its earlier exposure cannot be assumed
independent of the new split.

## Outputs and interpretation

Each experiment saves the resolved config, source hashes, selected/excluded
groups, training-only scales, and a cross-variant `summary.csv`. Each loss/seed
subdirectory contains:

- `checkpoint.pt`: diagnostic checkpoint, separate from production models.
- `metrics.json`: power MAE/max error; signed-difference MAE/max error;
  sign accuracy per direction excluding true |ΔPower| ≤ 0.1 W.
- `predictions.csv`: per-sample predictions and errors with source identities.
- `costs.json`: the four-direction sum of |ΔPower/ΔROC| for complete feedback
  groups. Joint initial pairs cannot define this cost and are not scored as such.
- `training_history.csv`: epoch-zero baseline and monitored training progress.
- `figures/`: power/ΔPower parity, training curves, and three-point fixed-q
  responses for up to eight feedback groups per split, after plotting.

The root `loss_comparison.png` compares ΔPower MAE across variants/seeds.
Sample-response lines connect known points; they are not dense Finesse sweeps.
Tiny-fit has no independent validation accuracy. A low nominal error alone is
not success. Compare maximum difference error as well as average error, since
an average can hide one poorly learned direction.

For standalone evaluation of an existing model:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.evaluate \
  --config analysis/surrogate_diagnostics/configs/tiny_fit.json \
  --checkpoint MLP/models/run2/base_200_mlp.pt \
  --output analysis/surrogate_diagnostics/outputs/base_on_selected_rounds
```

This measures predictions without asserting independence from prior training.

If ordinary loss memorizes well but held-out differences remain wrong, investigate
coverage and representation. If the paired objective improves tiny-fit and
validation, consider adding it to production training. If neither fits, inspect
feature consistency, scaling, and optimization before collecting more data.
Later experiments can add explicit cavity-relative q features, independent q
sweeps at fixed geometry, and dense Finesse sweeps comparing matched and fixed-q
beams. Those require new physics evaluations and are outside this saved-data
diagnostic.

Focused verification:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m unittest discover \
  -s analysis/surrogate_diagnostics/tests -v
```

## Run 3: inspect the changed initial sampling and actual PSO trajectory

[RUN3_FINDINGS.md](RUN3_FINDINGS.md) explains the completed run 3 analysis.
The initial dataset has 100 complete designs / 500 rows. Saved base checkpoint
indices determine the original training and validation groups; unfiltered
evaluations preserve the zero/invalid rows that production actually trained on.
Separate valid-fixed-q metrics assess physically interpretable paired responses.

The comparison command evaluates both runs' base and final checkpoints on the
same run 3 feedback designs. It also reads the original captured online powers,
reconstructs the saved full-cost components without writing production logs,
checks that they reproduce the recorded costs, and plots the search trajectory.
The training audit compares both base models on exactly the same initial designs,
checks symmetric responses, and evaluates each saved feedback checkpoint before
and after its matching update. These commands perform no training or optical
power simulations:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.compare_runs \
  --run 3 --reference-run 2 \
  --output analysis/surrogate_diagnostics/outputs/run3_comparison_new

/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.training_audit \
  --run 3 --reference-run 2 \
  --output analysis/surrogate_diagnostics/outputs/run3_training_audit_new

/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.audit_data \
  --config analysis/surrogate_diagnostics/configs/run3_tiny_fit.json --all-data \
  --output analysis/surrogate_diagnostics/outputs/run3_audit_new
```

For the controlled 25-row fitting diagnostic, `run3_tiny_fit.json` uses fresh
weights and local scaling. `run3_tiny_fit_checkpoint.json` starts from the saved
round-40 model and preserves its scaling. Within either experiment, all losses
share the same initialization and settings. Both use seed 9302 and 2,000 epochs;
these are fitting diagnostics, not global surrogate replacements:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.tiny_fit \
  --config analysis/surrogate_diagnostics/configs/run3_tiny_fit.json \
  --output analysis/surrogate_diagnostics/outputs/run3_five_groups_fresh_new

/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.tiny_fit \
  --config analysis/surrogate_diagnostics/configs/run3_tiny_fit_checkpoint.json \
  --output analysis/surrogate_diagnostics/outputs/run3_five_groups_warm_new
```

`run3_five_groups_transfer.json` selects the other 35 saved feedback groups.
Use it with `evaluate --checkpoint ... --config ... --output ...` to evaluate
fresh diagnostic checkpoints without retraining. The saved transfer experiments
show that fitting a small set well does not ensure sensible predictions at
distant geometries. Final production checkpoints have already seen feedback
labels; their feedback scores measure reconstruction, not independent accuracy.

## Run 4: nominal/difference supervision and verified optimization

Open [results_overview_run4.ipynb](results_overview_run4.ipynb) for the executed
analysis or [RUN4_FINDINGS.html](RUN4_FINDINGS.html) for the self-contained overview.
[RUN4_FINDINGS.md](RUN4_FINDINGS.md) is the source narrative. Run 3 is the reference
baseline; matched initial-validation results, original online predictions, and final
feedback replay are reported separately. Flat-response baselines and the difference
between production `nominal_delta` and diagnostic `paired` losses are explicit.

Saved artifacts live in `outputs/run4_*`. The three `configs/run4_*.json` files
reproduce the five-group fitting and remaining-group transfer selections. Adapt the
run 3 commands above to `--run 4 --reference-run 3` and the run 4 configs to regenerate
the saved diagnostics in a new output directory. Refresh the report and notebook
from existing artifacts without training or optical power solves:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_run4_report
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_run4_notebook.py --execute
```

The HTML renderer uses local Pandoc and embeds its figures and linked CSV/JSON
evidence. The notebook refresh uses IPython and the required `ligoopt` Python.

## Run 5: audit the checkpoint-selection experiment

Open [results_overview_run5.ipynb](results_overview_run5.ipynb) for the executed
analysis and [RUN5_FINDINGS.html](RUN5_FINDINGS.html) for the standalone overview.
[RUN5_FINDINGS.md](RUN5_FINDINGS.md) contains the source findings. The analysis
compares run5 with run4 using saved initial validation, common feedback
geometries, original online PSO evaluations, and the same local fitting and
transfer diagnostics as run4.

Run5 selects with `selection_score`, while `validation_loss` retains its
historical all-row power-loss meaning. The notebook marks the saved `best_epoch`
and plots both scores. The additional selection audit checks every saved
checkpoint against its recorded rule, compares the rule-specific winning epochs,
and reports metric tradeoffs for the eight fine-tuning choices that differ.
It also verifies identical base histories and model tensors. Search trajectories
already differ before feedback; their online costs are not a controlled
same-geometry comparison of checkpoint-selection policies.

Recreate the checkpoint-selection audit in a new output directory with:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.checkpoint_selection_audit \
  --run 5 --reference-run 4 \
  --output analysis/surrogate_diagnostics/outputs/run5_selection_audit_new
```

The remaining `outputs/run5_*` artifacts use the comparison/training-audit
commands with `--run 5 --reference-run 4` and the three `configs/run5_*.json`
files. Refresh the written findings and notebook from saved artifacts with:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_run5_report
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_run5_notebook.py --execute
```

Refreshing these reports does not train models or run optical power simulations.

## Run 6: increase the signed-difference weight to 10

Open [results_overview_run6.ipynb](results_overview_run6.ipynb) for the executed
analysis or [RUN6_FINDINGS.html](RUN6_FINDINGS.html) for the standalone overview.
[RUN6_FINDINGS.md](RUN6_FINDINGS.md) contains the written findings. Run6 increases
`delta_weight` from 1 to 10 in production training and joint validation selection;
the copied initial data, split, normalization, fixed 8.925197 W scale, and budgets
match run5. Best and mean verified optimization costs improve on this saved
trajectory, while matched initial-validation errors worsen. The added comparison
on both feedback cohorts exposes the regional accuracy tradeoff.

The selection audit records the weighted difference contribution and compares
λ = 1 versus λ = 10 rankings within each saved run6 history. Those rankings select
the same recorded epoch in all 41 stages; they do not recreate training under a
different loss. The five-group diagnostics retain the earlier diagnostic paired
loss with λ = 1, separately from production `nominal_delta` with λ = 10.
Their remaining-group transfer includes substantial spatial extrapolation and
fails severely for the fresh models; normalization-support evidence is saved.

The data, comparison, training, selection, and local-fit artifacts are in
`outputs/run6_*`; local selections are in the three `configs/run6_*.json` files.
Use the previous audit/comparison commands with `--run 6 --reference-run 5`.
To reproduce the additional both-cohort comparison in a new output directory:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.shared_feedback_audit --run 6 --reference-run 5 --output analysis/surrogate_diagnostics/outputs/run6_shared_feedback_new
```

Refresh the findings and notebook from existing diagnostics with:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_run6_report
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_run6_notebook.py --execute
```

The HTML embeds its figures and CSV/JSON evidence for sharing. Refreshing either
overview reads saved diagnostics and does not train models or solve optical power.

## Runs 7 and 8: matched PSO seeds for lambda 1 versus 10

Open [RUN7_FINDINGS.html](RUN7_FINDINGS.html) and
[results_overview_run7.ipynb](results_overview_run7.ipynb) for the seeded λ = 1
baseline, compared with the earlier unseeded run5. Open
[RUN8_FINDINGS.html](RUN8_FINDINGS.html) and
[results_overview_run8.ipynb](results_overview_run8.ipynb) for the primary λ = 10
versus λ = 1 comparison. The Markdown sources are
[RUN7_FINDINGS.md](RUN7_FINDINGS.md) and [RUN8_FINDINGS.md](RUN8_FINDINGS.md).

Runs7/8 record PSO seed 1729 and the same round seeds 1730–1769, alongside the
same initial data, split, scale, architecture, objective, and budgets. λ is the
only training-setting difference. Their initial swarm arrays and per-step random
draws were not archived, so the audits verify saved seed controls and source
behavior rather than independently replaying historical swarms. This is one
matched seed pair. Run8 improves best verified cost by 81.6% and mean verified
cost by 80.7%, with worse initial-validation errors and regional response tradeoffs.

The analyses include both feedback cohorts, original online predictions,
checkpoint replay, zero-response baselines, weight-based epoch reranking, and the
same separate five-group fitting/transfer diagnostics. Run8's enormous fresh
diagnostic transfer errors are explicitly separated from production predictions.
`outputs/run7_*` and `outputs/run8_*` contain the evidence; corresponding configs
are in `configs/run7_*.json` and `configs/run8_*.json`. Each selection-audit folder
includes `matched_seed_controls.json` and `normalization_controls.json`.

Refresh the findings from existing artifacts with:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_run78_reports
```

Individual findings can also be refreshed with `build_run7_report` or
`build_run8_report`. Refresh the executed notebooks separately with:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_run7_notebook.py --execute
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_run8_notebook.py --execute
```

These refresh commands read saved diagnostics without training, PSO, or Finesse
power simulations. For fresh audits, use run7 versus reference5 and run8 versus
reference7 in the comparison, training, selection, and shared-cohort commands,
always selecting new output directories.

## Stencil run 1: geometry-to-five-response model

Open [STENCIL_RUN1_FINDINGS.html](STENCIL_RUN1_FINDINGS.html) for the standalone
report, [STENCIL_RUN1_FINDINGS.md](../../archive/stencil/STENCIL_RUN1_FINDINGS.md) for its source, and
[results_overview_stencil_run1.ipynb](results_overview_stencil_run1.ipynb) for the
executed plots and tables. This run uses `MLP/stencil/data/run1` and
`MLP/stencil/models/run1`, independently of historical pointwise MLP run1.

Against pointwise run8, stencil run1 improves best verified cost by 11.35% and
mean verified cost by 46.90% on the matched recorded PSO seed schedule. Its best
design is found in round1, before feedback. Signed-response accuracy remains
weaker than the zero-response baseline, and average response errors worsen
immediately after fine-tuning. The complete stencil variant changes inputs,
outputs, precision, normalization, and batching together; this is one seed
comparison rather than an isolated architecture or precision experiment.

The audits reconstruct original online costs and controls, check all 82 saved
checkpoints, evaluate both models on identical initial and feedback cohorts,
and compare stencil predictions with an existing 50×50 Finesse cost grid.
Raw checkpoint scores and production validity policies are reported separately.
Final feedback metrics are exposed replay; initial validation was used for
checkpoint selection. Grid inference uses an analytic geometric guard, with
12 native beam-trace spot checks and the cache's provenance limitations stated.

To repeat audits, choose new output directories:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_run_audit --output analysis/surrogate_diagnostics/outputs/stencil_run1_trajectory_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_checkpoint_audit --output analysis/surrogate_diagnostics/outputs/stencil_run1_checkpoints_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_grid_audit --output analysis/surrogate_diagnostics/outputs/stencil_run1_grid_repeat
```

Refresh the notebook and HTML from the canonical saved audit folders with:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_stencil_run1_notebook.py --execute
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_stencil_run1_report
```

These commands do not train models, run PSO, or solve optical power. Restricted
numeric/graph readers load archived results; the trajectory and grid audits
verify unchanged source hashes. The HTML embeds figures and linked CSV/JSON
evidence for sharing.

## Stencil run 2: response-scale multiplier 0.1

Open [STENCIL_RUN2_FINDINGS.html](STENCIL_RUN2_FINDINGS.html),
[STENCIL_RUN2_FINDINGS.md](../../archive/stencil/STENCIL_RUN2_FINDINGS.md), or the executed
[results_overview_stencil_run2.ipynb](results_overview_stencil_run2.ipynb).
The primary comparison is stencil run2 versus stencil run1, with the same
initial labels, split, float64 model, budgets, λ = 10, and recorded PSO seed
schedule. The effective response scale decreases from 8.925197 W to 0.892520 W;
all 82 checkpoints pass the scale, selection, replay, and provenance checks.

Run2 improves signed-response accuracy on the same fifteen valid initial
validation designs and improves median cached-grid cost calibration. Online
response signs improve from 58.125% to 96.875%, while online ΔP magnitude error
increases from 5.519 to 6.749 mW. Best and mean verified search costs are 0.243%
and 0.702% higher. This is one matched recorded schedule, not repeated evidence
that such small cost differences are systematic.

The report separates raw and guarded predictions: raw all-design validation
power error worsens because five invalid nominal designs receive large network
predictions, while production beam-validity checks correctly return zero.
Shared feedback tables mark final-model replay exposure; each checkpoint's
training objective and selection score use its own frozen scale.

Repeat the saved-artifact audits into new folders:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_run_audit --stencil-data MLP/stencil/data/run2 --reference-data MLP/stencil/data/run1 --output analysis/surrogate_diagnostics/outputs/stencil_run2_trajectory_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_scaling_checkpoint_audit --output analysis/surrogate_diagnostics/outputs/stencil_run2_checkpoints_repeat
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_grid_audit --stencil-data MLP/stencil/data/run2 --trajectory-summary analysis/surrogate_diagnostics/outputs/stencil_run2_trajectory/summary.json --output analysis/surrogate_diagnostics/outputs/stencil_run2_grid_repeat
```

Refresh the report and notebook from the canonical completed audits with:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_stencil_run2_notebook.py --execute
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_stencil_run2_report
```

These commands perform no training, PSO, or optical power solves. The HTML
embeds linked plots and CSV/JSON evidence. Both runs recorded a dirty working
tree at the same commit; their metadata verifies recorded settings but does
not preserve a complete historical source snapshot.


## Stencil run 5: nominal beam-size inputs

Run5 adds nominal log ITM/ETM beam radii to the ROC inputs while reusing run4's
exact labels, split, stability gate, lambda, scale and optimizer budgets.
Read [the findings](STENCIL_RUN5_FINDINGS.html),
[Markdown source](STENCIL_RUN5_FINDINGS.md), or
[executed overview](results_overview_stencil_run5.ipynb).

Beam features improve larger-response training fits and response MAE versus
run4 on the shared validation/evaluation cohorts, but verified search and
low-cost ranking worsen. Keep run1's verified incumbent. The five reused
evaluation designs are an examined development cohort, not a fresh final test.

The analysis reads saved powers and weights and reuses the same cached 50x50
grid. It performs no fitting, PSO, or new Finesse power solves. Reproduce it
with the required Python environment, using unused audit output directories:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_beam_checkpoint_audit
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_beam_grid_audit --output analysis/surrogate_diagnostics/outputs/stencil_run5_grid
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_stencil_run5_report.py
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_stencil_run5_notebook.py --execute
```
