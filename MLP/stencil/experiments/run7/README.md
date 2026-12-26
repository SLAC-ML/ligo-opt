# Prepared stencil run7: 64-by-64 Monte Carlo dropout

The current `archive/run.py` selects `MLP_VARIANT="stencil"`, `RUN_NUMBER=7`:

```text
[ITM_Rc, ETM_Rc] -> Linear(2,64) -> SiLU -> Dropout(p=0.1)
                -> Linear(64,64) -> SiLU -> Dropout(p=0.1)
                -> existing nominal log-power head (1) + odd/even response head (4)
```

The network has **4,677 trainable parameters**, all float64. The only network
inputs are the two nominal ROCs. Both hidden layers use dropout during base
training and every fine-tuning epoch. Weights start fresh with seed 9302.
Old checkpoints default to zero dropout and keep their original weight names
and exact dropout-off predictions.

## Launch

From `/home/xuesi.ma/ligo-opt`:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m archive.run
```

Preparation does not start the experiment. Repeat the real-data preflight with:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m MLP.stencil.preflight_dropout_run
```

It runs actual startup and data preparation in temporary directories, replaces
fitting with an inspector, and forbids PSO, new Finesse powers, beam-radius
features, and supplemental/evaluation label simulation. It checks fresh
64-by-64 weights, the exact run4 split/labels, normalization, scale, 64 stochastic
draws, seed reproducibility, unchanged deterministic predictions and RNG state,
online NPZ/JSON recording, old checkpoint compatibility, and overwrite refusal.

`manifest.json` pins the source hashes, cached grid, comparison checkpoints,
network and training/uncertainty settings. Startup validates those frozen
expectations again. `preflight.json` and `validation.json` record readiness.

## Fixed experimental controls

Reuse the completed run4 base data, original sample CSV, seventeen supplemental
training designs and sample CSV, and five examined evaluation designs and CSV.
The original 100-design/500-row file stays intact. Its eligible original split
provides **63 training + 15 validation** designs; the supplemental seventeen
make **80 initial training designs / 400 labels**. The five examined evaluation
designs are copied only after all training and `final_result.pkl` are saved.
No initial or evaluation powers are regenerated.

| Control | Value |
| --- | --- |
| Features | `rocs_v1`, `[ITM_Rc, ETM_Rc]` in metres |
| Base / fine-tuning epochs | 1000 / 20 per feedback round |
| Base / fine-tuning learning rate | 0.001 / 0.0001 |
| Weight decay / row-equivalent batch budget | 0.0001 / 32 |
| Loss and selection | Existing nominal-plus-response loss, `nominal_delta_loss` |
| Response weight / scale multiplier | 10 / 0.1 |
| Frozen effective response scale | 0.892519708813148 W |
| Preprocessing reference | Run2 base checkpoint; no weight transfer |
| Validation prediction | Deterministic, dropout off |
| Planned optimizer updates | 13,000 base; 25,940 total |
| Newest feedback weight | 100; older/base/supplemental designs weight 1 |
| Feedback rounds | 40 |
| PSO | Existing deterministic objective; 20 particles, 100 iterations |
| PSO seed / round seeds | 1729 / 1730–1769 |
| Geometry and objective | Existing all-five stability, fixed nominal q, 0.0033 ROC step, equal full-cost weights |

## Online uncertainty: sixty-four masks per selected design

PSO always uses the trained model with dropout **off**, preserving a stable
fitness function. At each selected design, before obtaining its Finesse labels
or updating weights, run **64 forward passes** with dropout enabled and fixed
trained weights. Every pass uses new independent masks. Sampling uses seed
`271828 + selection_round`, separately from the PSO random stream. CPU and any
touched CUDA RNG states and every module's previous mode are restored after
sampling, including when an exception occurs. Online diagnostics run on CPU.

Each draw jointly predicts all five outputs, decodes them into nominal power
and four signed responses, reconstructs partner powers, and calculates full
cost **before** summarizing uncertainty. Covariance between the outputs is
preserved. The deterministic PSO score and MC mean cost are distinct quantities.

The reported standard deviation is sample SD (`ddof=1`), not the standard error
of the mean. Raw model-spread intervals use 2.5%–97.5% empirical quantiles; these
are approximate uncertainty estimates rather than calibrated coverage promises.
Dropout need not reveal systematic model bias or optical-model discrepancy.

Invalid negative/nonfinite reconstructed powers retain invalid costs. If any
draw has invalid cost, unconditional cost mean, SD and interval are unavailable
(`null` in JSON). Counts/fractions and failure reasons are explicit. NPZ retains
raw infinity/NaN and validity masks; JSON is strictly finite or null. Nothing is
silently clipped, discarded, or replaced by a finite prediction.

## Outputs and post-run diagnostics

Production outputs start only when launched:

```text
MLP/stencil/data/run7/
    metadata.json, experiment_manifest.json, copied initial labels and CSVs
    round1.h5 ... round40.h5, final_result.pkl
    uncertainty/round1.npz, round1.json ... round40.npz, round40.json
    evaluation_25.h5, evaluation_25_samples.csv, evaluation/{summary.json,metrics.csv,...}
    uncertainty_diagnostics/
        base_<cohort>.npz/.json, final_<cohort>.npz/.json
        metrics.csv, summary.json, coverage.png, uncertainty_maps.png
        error_vs_uncertainty.png, report.md, report.html
MLP/stencil/models/run7/
    base_500_stencil.pt/.txt
    stencil_predictor_finetuned_round1.pt/.txt ... round40.pt/.txt
```

Each original-online uncertainty reference is attached to its surrogate
evaluation record in `final_result.pkl`. Sidecars identify the selection round,
producing checkpoint round (`round - 1`), model hash, sample hash, seed and rate.
An uncertainty artifact failure stops before spending the selected Finesse
evaluation. Existing run artifacts cause startup to refuse; interrupted runs
are not automatically resumed.

After completion, the usual deterministic evaluation compares run1–run4, run6
and run7 base/final models on the same five examined development designs.
Then **256-draw** diagnostics run for base/final run7 models on initial training,
validation, examined evaluation and the existing all-five-stable cached cost
grid. They use saved true powers/costs, native beam guards and NN inference
only. The automatic HTML report embeds plots and CSV/JSON evidence.

Diagnostics compare dropout-off and MC mean accuracy, raw interval coverage,
interval width, error versus spread, invalid draws, and the zero-response
baseline. Unavailable intervals count as misses, with conditional coverage
and availability also reported. Four responses from a design are correlated.
The 15 validation and five previously examined evaluation designs are development
cohorts. The grid contains costs only, so it cannot assess true power coverage.
Increasing the draw count does not increase the number of independent designs.

To generate an additional diagnostic copy after completion, choose a new output:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m MLP.stencil.dropout_diagnostics --output /tmp/stencil_run7_uncertainty_review
```

This experiment reports uncertainty. Its PSO acquisition rule does not reward
or penalize that uncertainty; uncertainty-guided exploration is separate work.

## Recover HTML rendering after a completed run

HTML conversion uses the Pandoc executable bundled with `pypandoc-binary`,
declared in the pip dependencies in `environment.yml`. The renderer checks the
Python environment's `bin` directory, then `PATH`, then the bundled executable
through `pypandoc`. Set `PANDOC_PATH` or pass `--pandoc` to use an external
executable. A missing renderer does not invalidate the completed
training, saved results, uncertainty samples, metrics, plots or `report.md`.

If only HTML conversion failed, render the existing Markdown directly:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.render_findings \
  MLP/stencil/data/run7/uncertainty_diagnostics/report.md \
  MLP/stencil/data/run7/uncertainty_diagnostics/report.html \
  --template analysis/surrogate_diagnostics/RUN3_FINDINGS.html
```

Do not restart `archive/run.py` or recompute the diagnostics to repair this last step.
