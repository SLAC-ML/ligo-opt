# Stencil run5: beam-size input specification

Status: implemented and prepared as stencil run5. The full run has not started.
See `experiments/run5/manifest.json` for frozen sources and
`experiments/run5/preflight.json` for read-only real-data launch checks.
The specification below remains the experiment's acceptance contract.

## 1. Experiment and hypothesis

Compare completed stencil run4 with a fresh stencil run5 that adds nominal
mirror beam radii to the NN inputs. Keep the data, output heads, loss, stability
policy, and optimization budgets fixed. The hypothesis is that explicit optical
coordinates make the response map easier to represent.

Beam radii are derived from the nominal geometry in this cavity, so they add a
representation, not independent information. The NN continues to predict
nominal power and four perturbation responses directly from Finesse labels.
The experiment does not introduce an analytic power predictor, residual target,
auxiliary beam-size loss, arbitrary-q input, or new initial simulation labels.

The first linear layer expands from two to four inputs. All weights start fresh
with seed 9302. The shared seed does not imply identical initial weight tensors
across architectures with different input dimensions.

## 2. Exact data and experiment controls

Use these immutable sources, recording SHA256 checksums before launch:

| Purpose | Source |
| --- | --- |
| Original 100 designs / 500 power rows | `MLP/stencil/data/run4/base_500.h5` |
| Original sample manifest | `MLP/stencil/data/run4/initial_samples.csv` |
| Seventeen added training designs / 85 rows | `MLP/stencil/data/run4/initial_extra_train_85.h5` and its samples CSV |
| Five common evaluation designs / 25 rows | `MLP/stencil/data/run4/evaluation_25.h5` and its samples CSV |
| Predetermined data roles | `MLP/stencil/experiments/run4/manifest.json` |
| ROC normalization and response-scale reference | `MLP/stencil/models/run2/base_500_stencil.pt` |
| Primary reference models | Run4 base and round40 checkpoints |

Verify these checksums against the completed run4 metadata, checkpoint
provenance and role manifest; do not merely record and accept whatever bytes
happen to be present at launch.

Retain the original split seed 9302 and original 80/20 split identities. Its
all-five-stable subset contains 63 training and 15 validation designs. Append
the same seventeen supplemental training designs, yielding:

| Cohort | Designs | Power labels | Use |
| --- | ---: | ---: | --- |
| Initial training | 80 | 400 | Weight updates and new-feature normalization |
| Original stable validation | 15 | 75 | Checkpoint selection and diagnostics |
| Previously examined evaluation | 5 | 25 | Post-training common-cohort comparison |

Keep excluded original groups on disk for provenance. Never repartition the
supplemental or evaluation designs. Do not generate new LHS candidates or
regenerate their Finesse powers. The five evaluation designs have already been
examined; subsequent results on them are a development comparison, not a fresh
final test.

Use these run5 settings. Apart from the declared input-feature mode and input
width, the controls match run4:

| Control | Run5 value |
| --- | --- |
| Network | Float64 `4 -> 64 -> SiLU -> 64 -> SiLU -> 5` |
| Output heads and decoding | Existing nominal log-power and ITM/ETM odd/even heads |
| Loss and checkpoint selection | Existing nominal-plus-signed-response loss and `nominal_delta_loss` selection |
| Lambda | 10 |
| Reference response scale | 8.92519708813148 W |
| Response-scale multiplier | 0.1, applied once |
| Effective response scale | 0.892519708813148 W, frozen |
| Base epochs / learning rate | 1000 / 0.001 |
| Fine-tuning epochs / learning rate | 20 / 0.0001 |
| Weight decay | 0.0001 |
| Row-equivalent batch budget | 32 |
| Base updates | 13 per epoch; 13,000 total |
| Feedback round N reference row budget | `400 + 5*N` |
| Planned total optimizer updates | 25,940 |
| Newest feedback weight | Explicit 100; older/base/supplemental groups weight 1 |
| Feedback rounds | 40 |
| PSO | 20 particles, 100 iterations, w=0.9, c1=2, c2=0.4 |
| PSO seed / round seeds | 1729 / 1730 through 1769 |
| Nominal ITM bounds | -4134 to -1434 m |
| Nominal ETM bounds | 1745 to 4245 m |
| Perturbation fraction | 0.0033 of each ROC magnitude |
| Full objective weights | Power 0.5; perturbation 0.5 |
| Detector | `p_ITM_p2_i` |

Initial-power labels are reused; the forty adaptive feedback rounds still
require their usual new Finesse evaluations. Their selected geometries can
differ from run4 despite matching seeds.

## 3. Feature definition and optical convention

The new mode is `rocs_log_beam_radii_v1`, with this exact feature order:

```text
0  ITM_Rc                  metres
1  ETM_Rc                  metres
2  log_w_ITM_over_1m        dimensionless
3  log_w_ETM_over_1m        dimensionless
```

For each nominal design:

```text
x = [R_ITM, R_ETM, ln(w_ITM / 1 metre), ln(w_ETM / 1 metre)]
```

Use the natural logarithm and the radii reported by Finesse, not diameters.
The extraction convention is:

| Quantity | Definition |
| --- | --- |
| Optical template | Same configured `gnn_base_kat` core used by surrogate inference |
| Beam preparation | Unforced nominal cavity eigenmode; no partner/fixed-q override |
| Input q returned for partner preparation | `trace['ITM.p1.i'].qx` |
| ITM radius | `trace['ITM.p2.o'].qx.w` |
| ETM radius | `trace['ETM.p1.i'].qx.w` |
| Radius units | Metres |
| Wavelength | Resolve from the model; current value 1.064e-6 m |
| Geometry | Actual candidate nominal float64 ROCs |
| Stencil beam convention | Preserve nominal input q for all four partner geometries |

Extract input q and both radii from the same nominal trace. Keep existing native
partner-validity checks. New features describe the nominal design; no additional
partner beam-size inputs are introduced in this experiment.

This v1 recipe supports the current axisymmetric cavity. Verify x/y radii agree
at both nodes using `rtol=1e-9`, `atol=1e-12 m`; reject a mismatched optical
contract rather than silently treating an astigmatic model as axisymmetric.
Record feature recipe/version, node names, axis, units, wavelength, resolved
optical-template fingerprint, and installed Finesse version.

Apply the existing strict all-five gate before tracing:

```text
G = (1 + L/R_ITM) * (1 - L/R_ETM), L = 3994.47 m
require 0 < G < 1 for nominal and all four actual partners
```

This requirement applies to run5 beam mode and checkpoints already declaring
the strict policy. It must not retroactively change run1/run2 legacy inference:
those checkpoints retain their saved nominal/partner validity behavior, including
the legacy invalid-partner zero-power convention.

Required radii must be finite and strictly positive. Do not clip them, add an
epsilon to make an invalid logarithm finite, substitute zero radii, or infer
features from saved powers. Stable low/zero-power labels remain eligible when
their independently computed beam features are valid.

## 4. Data flow, normalization, and failure behavior

Keep `StencilDataset.x` as raw nominal ROC geometry `[N,2]` for backward
compatibility. Its row geometry/q fields and power targets keep their current
meaning. Construct separate network inputs for selected groups:

```text
raw geometry -> original split -> all-five eligibility -> select 63 + 17 train
                                                     -> select same 15 validation
selected geometry -> shared nominal trace -> four unnormalized features
training-only preprocessing -> NN -> existing outputs/loss
```

The internal fitting tensors may continue to call the network input `x`, but
their shape is mode-dependent `[N,2]` or `[N,4]`. Geometry checks must explicitly
use the dataset's raw ROCs, never the four-column input matrix.

Do not construct beam features for all 100 original designs before filtering:
the copied base file intentionally contains unstable groups. Reference ROC
statistics and response scales are still validated against their original
unfiltered reference population before copying the saved values.

Normalization rules:

1. Copy the first two means/scales exactly from the run2 reference. Do not
   recompute them using the eighty eligible run5 training designs.
2. Compute mean and population standard deviation (`unbiased=False`) of each
   log-radius column over exactly eighty nominal training designs, once per
   design. Include the seventeen supplemental training designs.
3. Validation, evaluation, feedback, and excluded original groups do not
   contribute to these statistics. If a training column has zero standard
   deviation, use scale 1 and record that fallback, matching existing behavior.
4. Save all four normalization entries as float64 checkpoint buffers. Freeze
   every entry for all forty feedback rounds.
5. Copy the saved response scales unchanged; do not refit or multiply them
   again because feature or data representations have changed.

Failure behavior is explicit:

| Situation | Required behavior |
| --- | --- |
| Original geometry is excluded by g | Retain source labels; omit it from fitting/selection and do not trace it |
| Required training/validation geometry has invalid beam features | Abort preflight with cohort/group/ROC/reason; do not silently drop the design |
| Required new feedback design has invalid beam features | Abort the stage with a diagnostic; do not silently alter replay membership |
| Inference candidate fails g or trace/feature validation | Skip NN evaluation, record invalidity, and return infinite objective cost |
| Checkpoint/cache feature definition conflicts with live model | Reject with a contract error |

Nominal g/beam validity remains independent of lock success or a saved power
label. No output-label threshold determines whether feature extraction runs.

## 5. Shared feature API and cache

Create `MLP/stencil/features.py` with these responsibilities:

```text
feature_names(feature_mode)
    -> ordered feature names for legacy ROC mode or beam mode

trace_nominal_features(kat)
    -> nominal input q, ITM radius, ETM radius, validity/diagnostic
       one beam_trace call, no power solve

encode_inputs(raw_rocs, radii=None, *, feature_mode)
    -> unnormalized float64 [N,D] features; validate shape/order/positivity

build_feature_batch(raw_rocs, base_kat, *, feature_mode, feature_config, cache)
    -> features, nominal q values, per-design validity, diagnostics
       geometry gate precedes traces; invalid rows are never fed to the NN
```

For legacy `rocs_v1`, feature assembly is a two-column pass-through and does
not introduce new beam traces or a new stability policy. The existing predictor
continues to enforce the policy saved by that checkpoint.

The same pure encoder and nominal extraction routine must serve training,
feedback replay, prediction, evaluation, and diagnostics. The predictor's public
`predict_stencil_batch` still accepts nominal ROC `[N,2]` arrays. PSO remains
two-dimensional. The predictor reuses the nominal trace for features and q
instead of performing a second nominal trace just to obtain radii.

Cache unnormalized geometry-derived features and nominal q, not values already
normalized with a particular checkpoint. Precompute the initial 80+15 valid
designs once; compute each new feedback design once and reuse it during replay.
Persist the initial feature cache as numeric NPZ with `allow_pickle=False` and
a JSON provenance sidecar. It contains the eighty training and fifteen
validation feature rows with their separate roles/IDs. Persist each feedback
design's features in a separate immutable round-specific NPZ/JSON pair. Compute
and persist the five evaluation feature rows only during post-run evaluation.
PSO candidates use per-predictor in-memory memoization rather than writing a
disk file for every candidate. Helpers may accept `cache=None` for tests/direct
calls; the run5 driver uses these defined persistent cohort caches.

The cache key contains exact float64 ROC bytes, feature recipe/configuration
hash, Finesse version, and the resolved nominal optical-template fingerprint.
Obtain the canonical template description before mutating candidate ROCs;
include wavelength, cavity length, modes, and any nominal beam settings in the
fingerprint. Use the same template across all feature-producing entry points.
The key must not depend on rounded ROCs, timestamps, powers, or current NN
weights. Changed model settings invalidate the cache. Changing checkpoint
normalization alone does not invalidate unnormalized feature values.

A cache miss computes features. An existing matching entry is reused only
after key/provenance/shape/dtype checks. An existing incompatible or corrupted
disk cache raises an error; it is never silently overwritten or accepted as a
miss. Initial, round and evaluation cache files are created exclusively and
their content hashes are recorded in the corresponding checkpoint/run metadata.
Runtime trace failures are diagnostic results, not valid numeric cache entries.

## 6. Model and checkpoint contracts

Support two explicit feature modes:

| Mode | Inputs | Checkpoint behavior |
| --- | ---: | --- |
| Legacy ROC mode, `rocs_v1` | 2 | Version-1 checkpoints retain their historical interpretation and configuration representation |
| `rocs_log_beam_radii_v1` | 4 | New version-2 checkpoints carry the full feature contract |

Keep `model_kind='stencil'`, existing five output names/units, response decoding,
nominal Softplus, and float64 behavior. Only input construction, first-layer
width, and normalization-buffer lengths change for the new mode. Validate that
feature names/counts match model input size; never infer beam mode by relabeling
an old two-input checkpoint.

Version-2 metadata must include:

- Feature mode, ordered names, recipe version, log reference length, nodes,
  axis, units, wavelength, optical-template fingerprint and Finesse version.
- Four-entry normalization buffers and the training design IDs/source hashes
  used to fit the two new columns.
- Separate provenance for reference ROC normalization and new beam statistics.
- Existing loss/scale/split/eligibility/supplement/replay/source metadata.
- Data-source hashes and feature-config hash used by the run and cache.

The existing reference checks require identical model configurations. Replace
that condition with an explicit preprocessing-reference contract for beam mode:
validate the original dataset, split, detector, perturbation, loss, precision,
reference scale, and unchanged hidden/output architecture; permit only the
declared input-feature expansion. Copy only reference ROC statistics and scales.
Do not load learned reference weights into run5. Reference model construction
must not change fresh-initialization RNG state.

Fine-tuning restores all four saved statistics and the saved feature definition.
Reject attempts to change feature mode, nodes, wavelength/model fingerprint,
normalization, reference, scale, supplemental membership, or loss mid-run.

## 7. Driver, storage, and evaluation lifecycle

Implement explicit run5 data reuse instead of relying on run4's
`RUN_NUMBER == 4` replenishment branch. That branch currently controls access to
the seventeen added designs and five evaluation designs; merely setting the
run number to five would lose the intended experiment controls.

Preparation/startup order:

1. Select `MLP_VARIANT='stencil'`, run number 5, and beam feature mode explicitly.
2. Validate an unused run5 output location, all run4 source hashes/roles,
   reference preprocessing, optical/feature configuration, fixed split counts,
   and the required 80+15 feature traces. Read-only preflight creates no
   production checkpoint or optical-power labels.
3. Copy the original base file/sample CSV and supplemental training file/CSV
   byte-for-byte into run5. Preserve the run4 role manifest and its source hash.
4. Save a run5 experiment manifest describing feature mode and data reuse;
   record feature-cache provenance in run metadata.
5. Fit fresh weights and complete the same forty search/feedback stages.
6. Save the completed final result before post-run comparison.
7. Copy/reuse the existing five-design evaluation file/CSV and evaluate selected
   run5 base/final checkpoints alongside run1–run4 base/final checkpoints. Do
   not regenerate evaluation powers. No evaluation label may enter fitting,
   replay, normalization, checkpoint selection, or PSO.

Planned output layout:

```text
MLP/stencil/data/run5/
    metadata.json, README.md, experiment_manifest.json
    base_500.h5, initial_samples.csv
    initial_extra_train_85.h5, initial_extra_train_85_samples.csv
    features/initial_features.npz
    features/initial_features.json
    features/round1_features.npz ... features/round40_features.npz
    features/round1_features.json ... features/round40_features.json
    round1.h5 ... round40.h5
    evaluation_25.h5, evaluation_25_samples.csv
    features/evaluation_features.npz
    features/evaluation_features.json
    evaluation/summary.json, metrics.csv, powers.csv, costs.csv
    final_result.pkl

MLP/stencil/models/run5/
    base_500_stencil.pt, base_500_stencil.txt
    stencil_predictor_finetuned_round1.pt ... round40.pt
    corresponding training logs
```

The `base_500` filename describes the unchanged original file; checkpoint
metadata separately records the eighty effective training designs and extension.
Keep run1–run4 data, checkpoints, evaluation outputs and reports unchanged.

## 8. Files and implementation order

| Order | File(s) | Required work |
| --- | --- | --- |
| 1 | New `MLP/stencil/features.py` | Recipe, nominal extraction, pure encoder, validity diagnostics and cache |
| 2 | `MLP/stencil/model.py` | Feature-mode-aware input layer/buffers; retain legacy two-input construction |
| 3 | `MLP/stencil/checkpoint.py` | Version-2 feature metadata and validation; version-1 compatibility |
| 4 | `MLP/stencil/data.py` | Keep raw geometry; expose selected-group feature construction without modifying labels |
| 5 | `MLP/stencil/training.py` | Resolve groups before tracing, assemble four-input tensors, mixed-source normalization, preprocessing-only reference |
| 6 | `MLP/stencil/finetune.py` | Frozen four-feature preprocessing and cached replay features with provenance checks |
| 7 | `MLP/stencil/predictor.py` | Same two-ROC public interface; g first, shared nominal trace/encoder, four-feature forward pass |
| 8 | `MLP/stencil/evaluation.py` | Per-checkpoint feature dispatch; geometry-only overlap checks and separate evaluation labels |
| 9 | `run.py` | Explicit run5 feature mode, exact run4 label reuse, metadata, preflight, ten-model post-run comparison |
| 10 | `analysis/perturbation_cost_map_mlp.py` | Verify/configure shared predictor dispatch, feature-aware cache/resume metadata |
| 11 | Stencil checkpoint/grid diagnostic helpers and new run5 audit/builders | Replace direct `model(ROCs)` assumptions, support feature modes and common-domain metrics |
| 12 | New/updated `MLP/stencil/tests/`, relevant diagnostic tests, README files | Contract/integration tests and clear launch/data documentation |

`utils/calc.py`, the g equation, the loss formula in `MLP/stencil/losses.py`,
and the PSO search variables do not need new behavior for this experiment.
`MLP/stencil/replenishment.py` retains run4's role-plan meaning; run5 reuses
its completed files rather than sampling additional geometries.

Existing diagnostics that request raw predictions on all 100 original designs
must explicitly mark beam-mode outputs unavailable outside the feature domain.
They must not fabricate radii or zero predictions for those rows. Common-domain
comparisons use the shared stable cohorts and preserve exclusion/invalid counts.

## 9. Technical acceptance checks before full launch

Implementation is ready to launch when these checks pass:

1. Feature extraction uses no Finesse power solve and agrees between training,
   cached preparation and production inference on representative stable designs
   (`rtol=1e-10`, `atol=1e-12` for radii/log features). Single-design and batched
   paths preserve design identity, including repeated mutable-model calls.
2. Changing only power labels leaves beam features unchanged. Stable zero-power
   examples with valid traces remain eligible. g-rejected candidates perform
   neither feature traces nor NN inference.
3. All eighty training and fifteen validation designs yield valid features,
   and original/supplemental/evaluation membership is unchanged. Normalization
   uses exactly eighty training designs, counting each design once.
4. Perturbing validation/evaluation labels or their feature values cannot
   change fitted normalization. Feedback cannot refit the four saved entries.
5. ROC statistics exactly equal the reference buffers; beam statistics equal
   independent float64 training-only calculations. Response scales remain
   exactly the saved reference/effective values.
6. Version-1 checkpoints load and reproduce historical predictions, including
   legacy nominal-failure and invalid-partner behavior; new
   checkpoints round-trip with four inputs and reject incompatible feature
   metadata, units/order/nodes or optical configuration.
7. Training/fine-tuning/reference checks preserve 80+r fitting groups, fifteen
   validation groups, feedback weight 100, source hashes, and 25,940 updates.
   The five evaluation labels never appear in fit tensors or selection scores.
8. Bad traces, missing nodes, nonpositive radii, stale caches and attempted
   feature/preprocessing changes follow the specified failure paths.
9. CPU/GPU network execution uses the same float64 feature contract; a CPU
   fallback works. Unit checks exercise features and routing without full runs.
10. Existing relevant stencil, scalar/shared-driver and diagnostics regressions
    pass. Final read-only preflight verifies data hashes, fresh seeded weight
    initialization under a mocked fit, exact cohort counts and prepared paths.

These are correctness criteria, not a promise that scientific accuracy improves.
Preparation must leave the full run unstarted for the user to launch with:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python run.py
```

## 10. Prespecified outcome analysis after completion

Primary comparison is run5 versus run4 base/final on identical geometries.
Report surrogate accuracy and optimization behavior separately:

| Evidence | Prespecified measures |
| --- | --- |
| Same fifteen selection-validation designs | Nominal/all-row power MAE, signed-response MAE, zero-response baseline/ratio, signs, full-cost MAE, joint selection score |
| Same five examined evaluation designs | Same measures and per-design errors; retain the small-cohort/development-use qualification |
| Original and supplemental training cohorts | Separate fitted-error/response-range diagnostics, explicitly labeled exposure |
| Original online forty-round trajectory | Recorded pre-update errors, zero-response baseline, verified best/mean/median/final cost and incumbent retention |
| Per-update learning | Matching pre/post design errors and final exposed replay |
| Same cached 50x50 Finesse grid | All 1,946 strict-stable points; 697-point true-cost<0.003 core; cost errors, invalid counts and native-guard verification |
| Local search ranking | NN grid minimum's true cached cost/rank/gap; top-50 overlap; Spearman rho within the fixed true-cost<0.003 core |

For the grid, define `x_hat = argmin predicted_cost` over eligible points and:

```text
gap_above_cached_best = true_cached_cost(x_hat) / min_eligible(true_cached_cost) - 1
```

Use the cached-best denominator, not prediction error or reduction relative to
the chosen candidate. Argmin and top-50 ties use ascending flat grid index. Top-50 overlap is
the intersection size of predicted and true top-50 sets divided by 50. Invalid
predicted costs are ranked last and counted; fewer than fifty finite predictions
makes that model's top-50 measure unavailable. Compute Spearman rho using
`scipy.stats.spearmanr`, with average ranks for tied values, on the fixed core
and jointly finite pairs. Show the comparison count and invalid count; fewer
than two pairs, constant arrays, and other undefined correlations are reported
as unavailable. Include a common finite
intersection when finite denominators differ across models.

The cached grid stores costs, not the five true powers; do not invent grid
power or delta labels. It is a reused discrete diagnostic, not an independent
continuous global optimum. Additional matched seeds remain a later repeatability
experiment; they are not silently added to this single-schedule run.

Report mixed outcomes as mixed. A lower global MAE alone does not establish
better local ranking or verified search, and an improved selected geometry alone
does not establish better power/response accuracy. Keep run1's verified incumbent
until a new Finesse result actually beats it.
