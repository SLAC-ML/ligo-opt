# Stencil MLP

The stencil power model predicts a nominal design's five-point ROC neighborhood
together. Stencil source, tests, datasets, and checkpoints live under `MLP/stencil/`.

## Beam-radius cost experiment

The ROC-only beam model predicts the nominal ITM and ETM Gaussian radii in
metres. Its training targets come from `data/run5/features/initial_features.npz`
using the recorded 80 training and 15 validation designs. The runner evaluates
the shared Brownian and TEM00 loss cost against the held-out notebook grid,
searches the nominally stable domain with PSO, and traces the selected design
in Finesse.

From the repository root, run the experiment with the notebook defaults.

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m MLP.stencil.beam_cost_run
```

The checkpoint goes to `MLP/stencil/models/beam_cost/base_beam_radii.pt`.
The summary and grid predictions go to `MLP/stencil/data/beam_cost/`. Pass
`--model-dir` and `--data-dir` to write a separate trial. The runner rejects
existing outputs at its destination. See the
[reference notebook](../../finesse_model_test/initial_model_test.ipynb) for the
cost definition and plots.

## Beam-radius BAX feedback

The 40-round beam-radius experiment trains a fresh ROC-only stencil with 10%
hidden dropout on the cached 80 training designs. In each round, 64 fixed
dropout draws each get a continuous global PSO search. BAX chooses the next
Finesse query by estimating how much its two radii would reduce entropy over
the sampled minimum locations. It scores a fixed Sobol candidate bank and the
current PSO minima, breaking ties by lower mean predicted beam cost.

Each round stores one nominal Finesse trace attempt and its result. A successful
trace contributes both Gaussian radii to equal-weight replay for 20 warm-start
epochs. The original 15 validation designs calibrate the log-radius observation
scale at round zero. The notebook grid supplies the post-run comparison.

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m MLP.stencil.beam_bax_run --run-number 1
```

Run 1 writes to `MLP/stencil/data/beam_bax/run1/` and
`MLP/stencil/models/beam_bax/run1/`. Add `--resume` to continue that run or
choose an unused run number for a fresh run. Override directory locations with
`--data-dir` and `--model-dir`.

After all 40 rounds, render the recorded results and figures as Markdown and
standalone HTML.

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_stencil_beam_bax_report --run-number 1
```

## Prepared full run: stencil run8

The current [`../../archive/run.py`](../../archive/run.py) selects `MLP_VARIANT="stencil"`,
`RUN_NUMBER=8` and two ROC inputs. The float64 network is
**2 -> 64 -> 64 -> 5**, with SiLU and **10% dropout after each hidden layer**.
It has 4,677 trainable parameters and starts from an exact copy of run7's base
checkpoint, including frozen normalization and response scale. Base preparation
performs no optimizer updates.

Launch from the repository root:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m archive.run
```

Run8 keeps run4's exact **80 training + 15 validation + five examined evaluation
designs**, frozen run2 preprocessing, loss and stability policy. PSO minimizes
`NN-predicted physical cost - kappa * MC cost standard deviation`, using 64 fixed
dropout masks shared across candidates throughout each search. Three rounds
with `kappa=0` are followed by one with `kappa=0.25`, repeated for 40 rounds.

Search stays within **±270 m ITM / ±250 m ETM** of the best Finesse-confirmed
training/feedback design, clipped to global bounds. Only a better Finesse
reference cost moves the center. Each selected design's Finesse powers teach
the NN through 20 fine-tuning epochs with newest-feedback weight 100, even if
its cost is worse. The physical cost in `utils/calc.py` is unchanged; acquisition
scores are recorded separately. No run7 feedback enters fitting or the incumbent.

Full controls, output files and interpretation are in
[`experiments/run8/README.md`](experiments/run8/README.md). Sources and settings
are pinned in [`experiments/run8/manifest.json`](experiments/run8/manifest.json),
with readiness checks in [`experiments/run8/preflight.json`](experiments/run8/preflight.json).
Repeat the preparation checks without fitting, PSO or power simulations:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m MLP.stencil.preflight_acquisition_run
```

Outputs go to `MLP/stencil/data/run8/` and `MLP/stencil/models/run8/` only after
launch. Existing artifacts are rejected and interrupted runs are not resumed.
The completed-run report will be written to
`analysis/surrogate_diagnostics/STENCIL_RUN8_FINDINGS.html`.
Historical checkpoints preserve their dropout-free behavior. Pointwise MLP
and GNN variants keep their separate paths.

### Completed run7: Monte Carlo dropout

Run7 trained the two-input 64-by-64 model with 10% hidden dropout. PSO used
dropout-off predictions, with 64 stochastic passes recorded before each Finesse
evaluation and 256-draw post-run uncertainty diagnostics. Its completed
[HTML report](../../analysis/surrogate_diagnostics/STENCIL_RUN7_FINDINGS.html)
and [experiment contract](experiments/run7/README.md) remain available. These
are raw model-spread estimates rather than calibrated confidence guarantees.

### Completed run6: two-input width comparison

Run6 used `2 -> 32 -> 32 -> 5`, retaining the two ROC inputs. Its labels,
models and preparation contract remain available under run6; see
[`experiments/run6/README.md`](experiments/run6/README.md).

### Historical run5: four-input beam representation

Run5 used `4 -> 64 -> 64 -> 5` with two additional nominal log beam radii.
Its implementation, checkpoints and labels remain available. See
[`BEAM_SIZE_RUN5_PLAN.md`](BEAM_SIZE_RUN5_PLAN.md) and
[`experiments/run5/README.md`](experiments/run5/README.md) for that experiment.
Run6 uses the original two-ROC feature mode.

## Model and data contract

Each dataset item is one nominal design plus four partners, ordered nominal,
ITM+, ITM-, ETM+, ETM-. Raw dataset geometry remains nominal `(ITM_Rc, ETM_Rc)` in metres. Legacy models use these two inputs; run5 also uses the two log nominal beam radii.
The input beam is the nominal cavity beam, held fixed across the four partners;
it is determined by the nominal geometry and is not a free network input.
The partner step is fixed at 0.33% of each mirror's ROC magnitude. Checkpoints
record that convention, and prediction rejects a different configured step.
This model does not provide arbitrary-input-q or arbitrary-step power estimates.

Runs1–4 use two inputs and `[64,64]` hidden widths; run5 uses four inputs and
the same widths. Run6 uses two inputs and `[32,32]` widths; runs7/8 use two inputs, `[64,64]` widths and hidden dropout. All variants use
float64 arithmetic and the same five outputs:

\[
z_0,\ a_I,\ b_I,\ a_E,\ b_E,
\qquad \hat P_0=\exp(z_0)-1,
\qquad \widehat{\Delta P}_{m\pm}=b_m\pm a_m.
\]

Only the nominal log-power head uses Softplus. Response heads are signed watt
quantities; they do not force symmetry or negative perturbations. Labels are
derived in float64 from the saved powers:
`delta = partner_power - nominal_power`, `a = (delta_plus-delta_minus)/2`,
`b = (delta_plus+delta_minus)/2`.

All existing labels are retained on disk, including failed nominal designs.
Runs3/4 filter whole groups only when their nominal geometry or one of their four
partners is geometrically unstable. Stable low-power or zero-power labels are
retained. Legacy run1/run2 checkpoints retain their original unfiltered policy;
their failed nominal groups can include independently traced partners, and their
nominal-only failed feedback has its response targets masked.

For this repository's signed mirror curvatures, the shared analytic gate is

\[
G=(1+L/R_{\mathrm{ITM}})(1-L/R_{\mathrm{ETM}}),\qquad 0<G<1.
\]

Both boundaries are rejected. The gate uses each partner's actual perturbed
ROCs with the existing 0.0033 step. It needs no power simulation or beam trace.
It checks geometric stability; it does not classify every possible locking
failure. The shared implementation is [`../../utils/cavity_stability.py`](../../utils/cavity_stability.py).

## Training and checkpoint selection

The group loss compares the nominal log-power and four decoded signed responses:

\[
L_g=L_{\rm nominal}(\hat z_0,\log(1+P_0))+
\frac{\lambda}{4}\sum_d\operatorname{SmoothL1}
\left(\frac{\widehat{\Delta P}_d-\Delta P_d}{s}\right).
\]

`L_nominal` is the parent's center-focused power criterion. Run2 calculated the
reference scale from the original initial training labels and applied the
stencil-only multiplier once:

\[
s_{\mathrm{reference}}=\max(1\ \mathrm W,\operatorname{RMS}(\Delta P_{\mathrm{train}})),
\qquad s=\alpha s_{\mathrm{reference}},\qquad \alpha=0.1.
\]

Runs3/4 copy the recorded reference scale **8.92519708813148 W** and effective
loss scale **0.892519708813148 W** from the checked run2 reference. It does not
recalculate them after excluding unstable groups. The floor applies to the
reference scale before multiplication; it does not clamp the effective scale
back to 1 W. Checkpoints record the reference scale, effective scale, and
multiplier. Fine-tuning inherits the frozen effective scale and does not apply
the multiplier again. Missing multipliers in legacy run1 checkpoints mean 1.0.

The multiplier is a top-level stencil training parameter, outside the shared
scalar `MLP_LOSS_CONFIG`. It affects training and joint validation selection;
it does not rescale watt-valued response targets or prediction outputs.
Difference labels, scale, loss, network, and input statistics use float64. No
relative-response loss, asinh transform, or additional partner-power penalty
is introduced.

The initial 80/20 whole-design split uses seed 9302. Runs3/4 copy run2's
training-only input normalization and response scale; both stay fixed during
feedback. Checkpoints are chosen by the unweighted validation
nominal-plus-difference loss on the **15 eligible validation stencils**, using
the same lambda and scale as training. The other five validation groups cannot
affect selection. Logs also report nominal/all-row power MAE,
response MAE and zero-response baseline, directional/sign diagnostics, and
perturbation-cost error. These diagnostics do not replace the selection rule.

`batch_size=32` is a simulation-row-equivalent budget. Whole groups remain
together. Runs3/4 preserve the original unfiltered row budget:
`ceil(original_training_rows / batch_size)` optimizer updates per epoch. The
63 original eligible base groups therefore still receive **13 updates per epoch**, as
in run2's original 400-row training set, using smaller whole-group batches.
Run4's additional 17 groups restore 80 training groups within the same update
budget. Base training uses 1000 epochs; fine-tuning uses 20. Replay includes eligible
original training groups, the frozen training extension, and prior eligible feedback. Newest-feedback weighting
remains 100 for a complete five-row feedback group, based on the original
500-row initial dataset rather than its filtered size.

The prepared run retains stencil run2's bounds, finite-candidate objective,
20-particle/100-iteration searches, PSO seed 1729, and round seeds 1730-1769.
The all-five-stable policy changes which candidates are permitted and which
initial groups are used for training and selection.
Matching seeds does not make their adaptive search trajectories identical.
The earlier stencil run1 versus pointwise run8 comparison also changed
architecture, input coordinates, precision, and grouped optimization.

## Inference and optical verification

`StencilPowerPredictor.predict_stencil_batch()` returns nominal power, four
signed differences, reconstructed powers, nominal q, steps, and validity flags.
Runs3/4 check all five geometries analytically before evaluating the NN or tracing
beams. An unstable nominal or partner geometry gives infinite objective cost.
The same policy guards the Finesse verification wrapper and defensively guards
`utils.calc.calc_cost()`. An all-rejected swarm fails clearly before a Finesse
feedback evaluation. Legacy checkpoints missing a policy retain the earlier
behavior: an invalid nominal returns zero power and an invalid partner returns
zero partner power.
Negative or nonfinite network predictions are not clipped into plausible data:
the existing objective rejects them.

PSO and the MLP cost-map script share `stencil_cost()`, which calls the existing
`utils.calc.calc_cost()` with the reconstructed five powers. Finesse still
evaluates each chosen design and supplies the feedback labels. Records contain
the powers actually used for the objective, along with checkpoint provenance.
The final result retains generic and `*_mlp` keys and adds `*_stencil` aliases
and an explicit `surrogate_variant` field.

## Code map and checks

| Module | Responsibility |
| --- | --- |
| `data.py` | Read existing HDF5 graphs as complete stencils and availability masks |
| `model.py` | Float64 backbone, nominal/odd/even heads, response decoding |
| `losses.py` | Group nominal-plus-response loss and training-only RMS scale |
| `training.py` | Whole-design batching, validation, base training, logs |
| `finetune.py` | Restore original split, validate provenance, replay feedback |
| `replenishment.py` | Geometry-only role plan, stable training/test label generation |
| `evaluation.py` | Separate post-training comparison on reserved test designs |
| `checkpoint.py` | Independent versioned stencil format and compatibility checks |
| `predictor.py` | Beam validity, batched prediction, shared objective adapter |
| `tests/` | Data, loss, checkpoint, training, inference, and driver integration checks |

The scalar MLP loader and checkpoints retain their existing format. Stencil
checkpoints have an explicit model-kind discriminator and their own loader.

Run the focused tests with the repository's Python environment:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m unittest discover -s MLP/stencil/tests -v
```
