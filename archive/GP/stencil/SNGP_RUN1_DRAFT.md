# Draft change: stencil SNGP regression experiment

Status: design and configuration draft. The SNGP implementation is proposed below;
the current exact-GP implementation and completed run remain the reference.
The machine-readable companion is
[`experiments/sngp_run1_draft.json`](experiments/sngp_run1_draft.json).

## Proposed change

Replace the direct ROC-to-Matérn GP mapping with a small spectrally normalized
residual feature network followed by random-feature Gaussian-process regression
heads:

```text
ITM / ETM ROCs [2]
  -> existing fixed input normalization
  -> fixed distance-preserving embedding [16]
  -> two spectrally normalized residual blocks [16]
  -> 256 fixed random Fourier features per head
  -> five Gaussian regression posteriors
  -> existing stencil decoding, physical cost and sampled EI
```

This is a **regression adaptation of SNGP**. Spectral normalization and a
random-feature GP output are its defining changes. Gaussian observations permit
an analytic posterior over output weights conditional on the learned features;
classification-specific softmax and Laplace corrections are unnecessary here.
The full model still approximates a GP through finite random features and treats
learned network weights and kernel hyperparameters as point estimates.

The hypothesis is that a constrained learned representation improves the
response map and useful uncertainty near the low-cost region. Two inputs and
80–120 designs are also a favorable setting for an ordinary GP, so an SNGP is
an experiment, rather than an assumed upgrade. It does not automatically solve
the existing noise-scale, validation-error or acquisition-calibration issues.

## Data, outputs and physical controls

Use the immutable sources, expected hashes and split roles from
[`configs/run1.json`](configs/run1.json). Verify the source hashes before
preparation. Reconstruct the same 63 original plus 17 supplemental training
designs and the same 15 validation designs. The 500 original power rows describe
100 five-point stencils, rather than 500 independent nominal designs.

Copy the exact current input bounds and initial-training target means/stds.
Alternatively, reconstruct them independently from the same eighty designs and
assert equality to the saved GP preprocessing. Freeze them for all stages.
No validation, grid or later feedback label contributes to preprocessing.

Keep the existing output order and units:

| Output | Meaning | Decoding |
| --- | --- | --- |
| `z0` | log1p nominal power | `P0 = expm1(z0)` |
| `a_ITM`, `b_ITM` | ITM odd and even response components, W | `delta_ITM+ = b_ITM + a_ITM`; `delta_ITM- = b_ITM - a_ITM` |
| `a_ETM`, `b_ETM` | ETM odd and even response components, W | Equivalent ETM decoding |

Keep all-five strict stability, the nominal-q convention, 0.0033 ROC
perturbations, detector, cavity length and half-power/half-perturbation physical
cost. Reuse the same PSO settings, seed schedule, 1 m exclusion distance,
1,024 fixed Sobol-normal samples per round, and zero-EI q10 fallback.
Validation never conditions a head, determines the incumbent, or selects a
training checkpoint in this first controlled comparison.

For a later online experiment, start with the same initial-training incumbent
and allow forty Finesse attempts. Successful new stencils are each included once
per observed head, with no inherited MLP feedback weight of 100. Previous GP
feedback may be used in a separately labelled offline comparison, but must not
silently become the initial training population of a fresh online experiment.

## Feature network

Proposed initial settings are width 16, two residual blocks and float64 arithmetic.
These are draft starting settings, not values selected by the cached grid.

1. Normalize the two ROCs with the existing fixed physical bounds to `[0,1]^2`.
2. Embed them as `h0 = [u_ITM, u_ETM, 0, ..., 0]` in sixteen dimensions.
   This fixed embedding preserves normalized input distances exactly.
3. Apply two blocks with independent weights:

   ```text
   h_next = h + 0.5 * W2_SN * ReLU(W1_SN * h + b1) + b2
   ```

   Bias location does not change the Lipschitz bound; implement one convention
   consistently and save it in the architecture contract.

4. Bound each block matrix's largest singular value by 0.9. For these small
   matrices, use exact SVD-based spectral rescaling:

   ```text
   W_SN = W / max(1, sigma_max(W) / 0.9)
   ```

   Save the underlying learned weights, and differentiate through the rescaling.
   This avoids power-iteration state changing during acquisition. If a later
   version uses PyTorch's power-iteration parametrization, record its iteration
   count and buffers and independently check the actual singular values.

Each nonlinear residual branch has a Lipschitz upper bound of
`0.5 * 0.9 * 0.9 = 0.405`. In exact arithmetic, a block therefore bounds distance
ratios between 0.595 and 1.405. The fixed embedding and residual skips matter:
spectral normalization of an arbitrary learned input projection alone only
controls expansion and can still collapse input directions.

Do not add dropout, batch normalization or feature layer normalization in v1.
Inference features must be deterministic, independent of batch composition,
and identical to the features used to build the saved posterior.
These constraints do not establish calibrated uncertainty or an OOD guarantee.

## Random-feature heads and consistent posterior

Draw one fixed, shared frequency matrix `W_rf[16,256]` from a standard Gaussian
and phases `b_rf[256]` uniformly from `[0,2*pi)`, using seed 39302. Persist the
actual arrays. They stay fixed through all feedback rounds.

Use five independent output-weight priors and separate scalar length scales
`ell_j` and kernel variances `v_j`. The feature map for head `j` is

```text
phi_j(x) = sqrt(2*v_j/256) * cos(h_theta(x) @ W_rf / ell_j + b_rf)
beta_j ~ Normal(0, I)
y_standardized_j = phi_j(x) @ beta_j + epsilon_j
epsilon_j ~ Normal(0, sigma_j^2)
```

Gaussian random frequencies approximate an RBF kernel on learned features.
This differs from the current Matérn-5/2 kernel as well as adding a network;
report that compound change explicitly. Begin with `ell_j=1`, `v_j=1`,
length-scale bounds `[0.01,5]` and variance bounds `[1e-4,1e4]`. Do not add
sixteen separate length scales per head in this small-data first version.

For head `j`, use only rows selected by that head's observation mask. Let
`Phi_j` contain their final feature vectors and `y_j` their standardized targets.
For the statistical model without numerical jitter,

```text
Lambda_j = I + Phi_j.T @ Phi_j / sigma_j^2
m_j = solve(Lambda_j, Phi_j.T @ y_j / sigma_j^2)
mean_standardized_j(x) = phi_j(x) @ m_j
latent_variance_standardized_j(x) = phi_j(x) @ solve(Lambda_j, phi_j(x))
```

Compute mean and covariance from the **same** Gaussian posterior. Do not attach
a ridge covariance to independently trained, inconsistent output weights.
For at most 120 designs and 256 features, the equivalent data-space form is
cheaper:

```text
C_j = Phi_j @ Phi_j.T + (sigma_j^2 + numerical_jitter) * I
L_j = cholesky(C_j)
alpha_j = cholesky_solve(L_j, y_j)
k_j(x) = Phi_j @ phi_j(x)
mean_standardized_j(x) = k_j(x).T @ alpha_j
latent_variance_standardized_j(x) = phi_j(x).T @ phi_j(x)
                                  - ||solve_triangular(L_j, k_j(x))||^2
```

The jittered data-space expressions match the feature-space expressions after
replacing `sigma_j^2` there by `sigma_j^2 + numerical_jitter`. Use this same
`C_j` for the training marginal likelihood and final posterior conditioning.

Use Cholesky solves instead of explicit matrix inverses. Start with the current
numerical jitter `1e-10`; record any changed numerical regularization rather than
silently increasing it. Small negative variances within a declared numerical
tolerance may be clamped to zero; materially negative or nonfinite variance
must raise a diagnostic.

Convert posterior mean and std back to original target units using the frozen
target mean/std. The public std is **latent**: observation noise and numerical
jitter are not added to test variance. An observation-variance diagnostic can
add physical observation noise separately. Do not confuse the two quantities.

The five heads are conditionally independent given the shared learned feature
network and fixed hyperparameters. Shared learned features do not imply a
nonzero cross-head posterior covariance under this model. Preserve the existing
five independent normal target draws for acquisition. A correlated-head model
would need a separate sampling change.

## Training and feedback lifecycle

Use a differentiable summed Gaussian negative log marginal likelihood over the
five heads, with the correct per-head masks. Train the feature-network weights
and ten log kernel parameters; integrate output weights analytically. Proposed
initial optimization settings are full-batch AdamW, base 1,000 steps at `1e-3`,
feedback 200 steps at `1e-4`, and weight decay `1e-4` on network weights only.
Each step evaluates every current conditioning design once per observed head.
These budgets are new SNGP settings, rather than matched compute with L-BFGS-B.

Initialize the base network with seed 9302. Warm-start weights and kernel
parameters after each successful feedback stencil. Use a fresh optimizer state
per stage, with fit seed `9302 + round`, while keeping random features fixed.
Retain the best finite training-objective state within that stage, including
the incoming state. Report objective progress, gradient norms, completed steps,
spectral norms and numerical failures. A fixed Adam step budget is not evidence
that an optimum has been reached. Nonfinite loss, gradient or factorization
failure stops the stage with preserved evidence; it must not produce an
apparently successful checkpoint.

After restoring the selected state:

1. Switch the feature network to evaluation mode and freeze inference state.
2. Recompute all training features with those exact weights.
3. Build each head's posterior from the complete current conditioning set,
   including each observed design once.
4. Save the coherent network, random features, conditioning data and posterior.
5. Only then run diagnostics or score acquisition candidates.

Any feature-weight or kernel change invalidates the previous posterior.
Rebuild after every fit. Do not accumulate the same training rows into a
precision matrix across epochs or append the entire historical dataset again
at each round. Candidate predictions and reports must never update posterior
statistics or spectral-normalization buffers. `torch.no_grad()` alone does not
enforce evaluation mode for modules with mutable training behavior.

### Observation noise is a separate experimental decision

For the primary architecture comparison, retain the exact GP's fixed
standardized noise variance `1e-6` for all five heads. Do not silently claim
the SNGP architecture fixes the known noise-scale issue.

With the current frozen scaling, this corresponds to raw observation SD of
approximately 10.65 mW for `a_ITM`, 14.64 mW for `a_ETM` and 6.29 mW for `b_ETM`.
The best online responses are only about 2.7–3.5 mW. A separately labelled
training-only sensitivity check of per-head noise is warranted. Any selected
noise change becomes a new declared configuration; do not tune it on the grid,
held-out validation labels or online outcomes while calling the comparison
architecture-only.

## Implementation layout and interfaces

Implement a separate `SNGP/stencil/` surrogate family. Its model kind is
`sngp_stencil`; existing `gp_stencil` checkpoints retain their meaning.

| Proposed file | Required change |
| --- | --- |
| `SNGP/stencil/model.py` | Residual feature map, spectral constraints, fixed RFF, independent Gaussian heads and deterministic posterior prediction |
| `SNGP/stencil/training.py` | Full-batch marginal-likelihood fitting, frozen preprocessing, finite-state diagnostics and posterior rebuilding |
| `SNGP/stencil/data.py` | Reuse verified `archive.GP.stencil.data` loaders/target encoding; write SNGP-correct manifest identity |
| `SNGP/stencil/checkpoint.py` | New schema/model kind, portable numerical arrays, atomic writes and strict contract validation |
| `SNGP/stencil/predictor.py` | Thin adapter using existing stencil decoding and latent Gaussian sampling; enforce immutable evaluation mode |
| `SNGP/stencil/run.py` | Own config loader and output roots; preserve existing proposal/evaluation/commit and resume semantics |
| `SNGP/stencil/report.py` | Reuse numerical metrics and maps; replace exact-GP labels and kernel-only fit tables with SNGP diagnostics |
| `SNarchive/GP/stencil/configs/run1.json` | Frozen source hashes/roles, same physics/search controls, explicit SNGP settings and isolated paths |
| `SNGP/stencil/tests/` | Posterior reference, inference immutability, checkpoint and interrupted-run tests |

Expose the current predictor contract:

```python
model.predict(rocs, return_std=True)        # NumPy mean/std [N,5]
model.predict_torch(rocs, return_std=True)  # float64, on model.device
```

Preserve `input_bounds`, `target_mean`, `target_scale`, `X`, `Y`, `mask`,
`config`, `fit_summary`, `backend_metadata` and `device` attributes.
Validate shape, dtype, device, masks and output order explicitly.
Reuse `archive.GP.stencil.acquisition.StencilExpectedImprovement` and backend-neutral
evaluation metrics. The current GP runner, checkpoint loader and report cannot
be reused unchanged: their config/path/model-kind checks and kernel metadata
are exact-GP-specific. Do not give an SNGP a misleading `log_parameters` field
just to satisfy the old report.

Proposed isolated artifacts:

```text
SNGP/stencil/data/run1/
SNGP/stencil/models/run1/
analysis/surrogate_diagnostics/outputs/sngp_stencil_run1/
```

Checkpoints contain underlying neural weights, architecture/spectral settings,
actual RFF frequencies/phases, per-head kernel/noise parameters, frozen
preprocessing, observed inputs/targets/masks, posterior reconstruction state,
fit diagnostics, seeds, configuration hash and parent/feedback provenance.
Use NPZ numerical arrays with a versioned JSON contract; loading performs no
optimization and rejects exact-GP checkpoints or incompatible settings.
Since optimizer state resets per stage, it is not carried between committed
round checkpoints. Persist that policy explicitly.

Keep the existing transactional guarantees: a proposal references its producing
checkpoint; complete saved feedback is reused after interruption; ambiguous
partial H5 files remain preserved and require resolution; failed evaluations
consume attempts without conditioning or improving the incumbent. Resume
rejects changed source/config/conditioning identities. Selecting a CPU or a
different available CUDA device is a runtime override, not a scientific change.

## Offline review before an online run

First implement and test the model on synthetic regression. Then compare saved
data using the same eighty training designs and fifteen validation designs:

| Model | Purpose |
| --- | --- |
| Existing exact Matérn GP | Actual GP run1 baseline |
| Exact RBF GP on normalized ROCs | Optional control for the kernel-family change |
| Fixed-embedding RFF GP | Control for finite RFF approximation without learned features |
| Proposed SNGP | Learned, spectrally constrained features plus the same RFF head |

The exact-RBF and fixed-feature controls must share their noise/amplitude/length
definitions with the SNGP comparison. Keep frozen preprocessing and report every
head's raw noise SD. Use training-only folds for any hyperparameter selection.
The fifteen validation designs and cached grid are examined development
evidence; they do not become fresh tests by changing the surrogate family.

Evaluate nominal/response/cost errors, the zero-response baseline, uncertainty
coverage by head, interval widths, invalid samples, grid basin overlap, core
rank correlation, top-fifty overlap and the true cost of model-selected grid
points. Check acquisition EI/fallback behavior and empirical cost quantiles on
the already saved GP feedback as an offline diagnostic, clearly distinguishing
training exposure and original online predictions from retrospective scores.
Do not describe this as a counterfactual replay of an adaptive SNGP run.

Repeat the fixed-feature sensitivity check with a small, recorded set of RFF
seeds before attributing an advantage to feature learning. Any later claim of
better generalization needs fresh evaluation geometries; an online claim needs
additional search seeds. Release of a full forty-attempt run is a later step
after the implementation and offline evidence are reviewable.

## Acceptance checks for implementation

1. Fixed-feature posterior means and latent variances agree with an independent
   small Bayesian-linear-regression calculation in both feature/data space.
2. Spectral bounds and the fixed embedding hold numerically. Predictions are
   deterministic, batch/order independent and leave all inference state unchanged.
3. Each observation enters its own head exactly once. Masked labels and
   validation-label perturbations cannot affect fitted preprocessing or posterior
   conditioning. No covariance accumulation across epochs occurs.
4. Every feature refit triggers full posterior reconstruction. Reloaded models
   reproduce means/stds and the next seeded fitting stage; loading does not fit.
5. CPU and available CUDA agree within stated float64 tolerances; an explicitly
   unavailable device fails clearly. Checkpoint schema/kind/dtype/shape errors
   are rejected before inference.
6. Existing geometry rejection, negative/nonfinite power handling, nonlinear
   physical cost, invalid-sample denominator, exclusions and EI fallback remain
   correct with the SNGP adapter.
7. A synthetic-oracle runner exercises full and interrupted resume paths without
   optical solves or expensive production PSO. Completed feedback is never repeated.
8. Preparation/base-only paths do not solve Finesse powers. Existing GP/MLP
   source artifacts and checkpoints remain unchanged, confirmed by hashes.

Use `/home/xuesi.ma/.conda/envs/ligoopt/bin/python` for implementation checks.
This draft introduces no new dependency installation or experimental result.

## Primary references

- Liu et al., [SNGP, NeurIPS 2020](https://arxiv.org/abs/2006.10108): neural
  spectral normalization and a random-feature GP output layer.
- Liu et al., [extended JMLR treatment](https://jmlr.org/papers/v24/22-0479.html):
  distance preservation, residual architecture and posterior construction.
- [Official SNGP tutorial](https://www.tensorflow.org/tutorials/understanding/sngp):
  covariance lifecycle and fixed random features; its classifier training recipe
  is adapted here to Gaussian regression rather than copied directly.
- [Official Gaussian/random-feature layer](https://github.com/tensorflow/models/blob/master/official/nlp/modeling/layers/gaussian_process.py):
  reference support for a Gaussian likelihood and population covariance updates.

The exact architecture, Gaussian-regression objective, sizes, step budgets,
artifact contract and comparison design above are repository-specific proposals,
not claims that the reference papers prescribe these settings for this problem.
