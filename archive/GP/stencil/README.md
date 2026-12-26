# Stencil Gaussian-process experiment

For a proposed spectral-normalized neural GP variant, see the
[SNGP run1 design draft](SNGP_RUN1_DRAFT.md) and its
[configuration draft](experiments/sngp_run1_draft.json). They specify a separate
surrogate family; the current model below remains the exact Matérn GP.

This is a separate surrogate family alongside `MLP/` and `GNN/`. Run1 uses
five independent, exact, float64 Matérn-5/2 GPs implemented with GPyTorch.
Training likelihoods, posterior predictions, and Monte Carlo acquisition
arithmetic run on the selected CUDA device. Each GP learns one of
`z0, a_ITM, b_ITM, a_ETM, b_ETM` from two nominal
ROCs. Nominal power is `expm1(z0)`; signed responses are `b +/- a`.

GPyTorch 1.15.2 is installed in `ligoopt`. To reproduce that installation:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m pip install -r archive/GP/stencil/requirements.txt
```

## Launch

From the repository root, select a GPU and run the complete experiment. For
example, use logical CUDA device 3:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m archive.GP.stencil.run --device cuda:3
```

Equivalent convenience entry point:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/gp_stencil.py --device cuda:3
```

The default configuration is `archive/GP/stencil/configs/run1.json`. Preparation has
already been performed when this experiment is handed over; the full command
accepts that prepared state and begins fitting. The experiment fits the base,
writes its diagnostic report, then performs 40 Finesse feedback attempts.

The configured default `runtime.device="auto"` uses logical CUDA 0 when CUDA is
available, otherwise CPU. It does not search for an idle GPU. `--device cuda:N`
selects one explicitly and raises if unavailable; `--device cpu` forces CPU.
`CUDA_VISIBLE_DEVICES=3` exposes physical GPU 3 as logical CUDA 0, so use `auto`
or `--device cuda:0` in that case. The requested/resolved device, GPU name, Torch,
GPyTorch and CUDA versions are recorded in `runtime.json` and final results.

Useful controls:

```bash
# Validate source hashes and prepare targets, without fitting or simulation.
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m archive.GP.stencil.run --prepare-only

# Fit and inspect the initial GP model without online Finesse evaluations.
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m archive.GP.stencil.run --base-only --device cuda:3

# Continue after base-only, or resume a previously started full experiment.
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m archive.GP.stencil.run --resume --device cuda:3
```

Use `--config PATH` for another run and assign new data/model/report directories.
Existing started runs require `--resume`; artifacts cannot silently be reused
with another configuration. `--no-reports` skips plots but retains numerical
validation. Thread defaults are one CPU BLAS/OpenMP thread unless the caller
explicitly sets them; small exact-GP matrices rarely benefit from many threads.

## Initial data and training

Run1 reconstructs the exact stencil run4 cohort from the original source files:
63 eligible original training designs plus 17 supplemental designs, and 15
eligible validation designs. All source hashes and split roles are checked.
The 500 original power labels are 100 five-point stencils, not 500 independent
nominal training examples. Existing NN weights and online feedback are not used.

The initial input domain is ITM `[-4134,-1434] m`, ETM `[1745,4245] m`. Inputs
are normalized using these fixed bounds. Each target uses its own initial
training mean/std, frozen throughout the run. Five independent negative log
marginal likelihoods fit two length scales and one kernel variance per output.
Observation-noise variance is fixed at `1e-6` in standardized target units;
numerical jitter is separately `1e-10`. Predictive uncertainty is for the latent
function and excludes both observation noise and numerical jitter. Two random
restarts supplement the current/default parameters, with at most 250 optimizer
iterations per start. Convergence status for every start is saved.

GPyTorch computes exact Matérn covariances, summed marginal likelihoods and
autograd gradients on the selected device. SciPy L-BFGS-B still coordinates the
bounded three-parameter optimization on the host; PSO, geometric eligibility,
file I/O and Finesse remain CPU operations. Float64 posterior calculations and
MC stencil/cost/EI calculations stay on the GPU. Only compact candidate
summaries return to CPU for PSO and logging. The NumPy predictor API remains
available for existing plots and diagnostics. No approximate GP solver or new
loss/scaling settings are introduced by the device change.

The NN's lambda, response-loss scale, center-focused loss, checkpoint selection,
and feedback weight100 do not apply to this GP experiment. Each successful new
stencil is one additional observation per GP. Kernel parameters are warm-started
and refitted using all accumulated training observations. Validation never
conditions a GP or defines the optimization incumbent.

## Search and physical cost

The physical full cost is the existing half inverse-nominal-power plus half
absolute signed-response-over-ROC-step sum. Strict `0<g<1` must hold at nominal
and all four perturbed geometries before GP inference or Finesse. Perturbations
remain 0.33% of each ROC magnitude, using the nominal beam q held fixed.

PSO minimizes **negative sampled expected improvement**, not physical cost.
For each candidate, 1024 fixed scrambled-Sobol Gaussian draws generate five
GP outputs; these are decoded jointly into powers and costs. Independent latent
outputs still produce correlated powers through their shared nominal and a/b
components. This is a q=1 acquisition at each candidate, not a joint function
draw over all PSO particles. Base random draws stay fixed within a round.

Negative/nonfinite power samples and nonpositive nominal samples receive
infinite physical cost and zero improvement, remaining in the sample count.
Nothing is clipped or silently dropped. This avoids computing raw-cost means
or variances near the inverse-power singularity. Decoded mean-head cost is a
separate plug-in diagnostic, not posterior expected cost.

If Monte Carlo EI is zero at the best PSO candidate, a 35x35 surrogate-only grid
and already scored PSO points provide a documented lower-cost-quantile fallback.
This uses no cached Finesse grid labels. Candidates within 1 m Euclidean ROC
distance of any conditioning, validation, or previously attempted design are
excluded, so feedback cannot add a held-out validation geometry to training.

PSO retains the existing population20, 100 iterations, coefficients, and seed
schedule `1729+round`. GP fitting uses `9302+round`; MC uses `19302+round`.
The incumbent is the best verified initial-training or successful online
design; validation and diagnostic-grid minima cannot set it. Best online design
is recorded separately. Forty attempts is a Finesse budget, not a promise of
forty successful labels. Failed complete stencils stay on disk with rejection
reasons and do not enter GP training or become incumbents. Their nominal/partner
q validity is checked even when their computed cost happens to be finite.

## Artifacts and recovery

```text
archive/GP/stencil/data/run1/
  initial_data.npz, manifest.json, run_config.json
  base_validation.json, runtime.json
  roundN.h5                     # original Finesse feedback
  rounds/roundN_proposal.json    # acquisition, predictions, seeds, parent hash
  rounds/roundN_evaluation.json  # physical result and feedback hash
  rounds/roundN.json             # committed round, validation, verified incumbent
  full_cost_records.csv          # physical Finesse logging for this run
  state.json, final_result.json, final_result.pkl
archive/GP/stencil/models/run1/
  base_gp.npz, base_fit.json
  roundN_gp.npz, roundN_fit.json
analysis/surrogate_diagnostics/outputs/gp_stencil_run1/
  base/                         # HTML/Markdown, figures, predictions, metrics
  final/
```

Checkpoints include conditioning inputs, labels, masks, normalization, kernel
parameters, physics contract, configuration digest, and parent provenance.
Checkpoints store portable arrays rather than binding to a GPU index; the same
file can be loaded on CPU or a different GPU with `--device` during resume.
The original NumPy-backend NPZ schema is also readable. Device overrides do not
change the saved scientific run configuration or authorize changing its data.
Finesse runs write into `roundN.pending.h5` before a complete stencil is committed.
Resume reuses a complete saved evaluation without another simulation, verifies
completed checkpoint/feedback hashes, and reconstructs conditioning data.
An interrupted incomplete H5 is preserved and causes a clear error instead of
appending/repeating an uncertain simulation attempt automatically.

The cached run4 50x50 Finesse grid is an already examined development benchmark.
It is used only for reports, never fitting, kernel selection, or acquisition.
Reports include nominal/response/cost errors, zero-response baseline, latent
interval coverage, basin overlap/ranks, mean-head maps and uncertainty maps.

## Code

`data.py` validates/encodes labels; `model.py` computes exact GP posteriors;
`training.py` fits/refits; `predictor.py` decodes and propagates uncertainty;
`acquisition.py` scores PSO points; `checkpoint.py` persists complete models;
`evaluation.py` and `report.py` generate diagnostics; `run.py` owns the workflow.

Regression checks:

```bash
OPENBLAS_NUM_THREADS=1 /home/xuesi.ma/.conda/envs/ligoopt/bin/python -m unittest discover -s archive/GP/stencil/tests -v
```

CPU checks compare likelihoods, gradients, posterior means and uncertainty with
the NumPy reference. CUDA checks also exercise fitting, acquisition and portable
checkpoint reloads; they use GPU 3 when visible on this shared eight-GPU server.
