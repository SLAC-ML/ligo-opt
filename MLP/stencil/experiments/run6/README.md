# Prepared stencil run6: two ROC inputs, two 32-neuron hidden layers

The driver selects a fresh float64 network:

```text
[ITM_Rc, ETM_Rc] -> Linear(2,32) -> SiLU -> Linear(32,32) -> SiLU
                -> nominal log-power head (1) + signed odd/even head (4)
```

There are **1,317 trainable parameters**. The primary comparison is run4's
two-input `2 -> 64 -> 64 -> 5` model with 4,677 parameters. Both receive the
same two ROC values in metres. Run6 uses `rocs_v1`; it does not build beam-radius
features or feature caches. Optical beam preparation and the fixed nominal q
for the four perturbations retain the existing two-input stencil convention.

## Launch

From `/home/xuesi.ma/ligo-opt`, run:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m archive.run
```

Preparation does not start training or PSO. Production directories remain
absent until launch. To repeat the real-data preparation check without training:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m MLP.stencil.preflight_width_run
```

The preparation check executes the real driver startup and dataset construction
in a temporary directory, with model fitting replaced by an inspector. It
checks fresh seeded weights, exact run4 design membership/order and source
hashes, frozen normalization/scaling, tensor shapes, parameter count, copied
metadata, and refusal to overwrite. PSO, new power solves, beam feature extraction
and supplemental/evaluation simulation are forbidden during this check.
`preflight.json` records the completed check; `manifest.json` pins sources and
controls. Startup validates them again rather than regenerating expected hashes.

## Fixed data and training controls

Reuse the completed run4 files without new initial power calculations:

| Purpose | Source under `MLP/stencil/data/run4/` | Designs |
| --- | --- | ---: |
| Original data and original split | `base_500.h5`, `initial_samples.csv` | 100 on disk |
| Eligible original training designs | Original frozen split and all-five gate | 63 |
| Supplemental training | `initial_extra_train_85.h5` and sample CSV | 17 |
| Validation / checkpoint selection | Original frozen split and all-five gate | 15 |
| Examined development evaluation | `evaluation_25.h5` and sample CSV | 5 |

The effective initial fit uses **80 designs / 400 power labels**. Validation
uses 15 complete designs / 75 labels. Excluded original groups stay on disk.
Evaluation labels do not enter fitting, normalization, replay or checkpoint
selection; they are copied for comparison after all forty feedback rounds and
`final_result.pkl` have been saved. Their previous examination makes this a
development comparison, not a fresh final test.

| Control | Value |
| --- | --- |
| Split and fresh initialization seed | 9302 |
| Normalization and response-scale reference | Run2 base checkpoint; preprocessing only |
| Loss / checkpoint selection | Existing center-focused nominal-plus-response loss / `nominal_delta_loss` |
| Response weight / scale multiplier | 10 / 0.1 |
| Frozen effective response scale | 0.892519708813148 W |
| Base epochs / learning rate | 1000 / 0.001 |
| Fine-tuning epochs per round / learning rate | 20 / 0.0001 |
| Weight decay / row-equivalent batch budget | 0.0001 / 32 |
| Base updates / planned full-run updates | 13,000 / 25,940 |
| Newest feedback weight | 100; older/base/supplemental weights 1 |
| Feedback rounds | 40 |
| PSO seed / per-round seeds | 1729 / 1730–1769 |
| PSO | 20 particles, 100 iterations, w=0.9, c1=2, c2=0.4 |
| Nominal ROC bounds | ITM [-4134,-1434] m; ETM [1745,4245] m |
| Stability | Strict `0<G<1` for nominal and all four partners; L=3994.47 m |
| Perturbation fraction | 0.0033 of each ROC magnitude |
| Objective / detector | Full, equal 0.5 weights / `p_ITM_p2_i` |

Weights start fresh, with no weight transfer from a 64-neuron model. The
standalone model default remains `[64,64]`; run6 supplies its own width override.
Fresh initialization tensors differ between widths despite the shared seed.

## Outputs and interpretation

Data, metadata, copied labels, round files and the final result go to
`MLP/stencil/data/run6/`. Base and round1–40 checkpoints and logs go to
`MLP/stencil/models/run6/`. Existing artifacts cause startup to refuse the run;
interrupted runs are not automatically resumed.

After completion, evaluation compares run1–run4 and run6 base/final models on
the same five examined designs. The direct width comparison is run4 versus
run6. Compare nominal/response validation errors and cost ranking in the useful
low-cost region, alongside Finesse-verified selected costs. A single run does
not establish that smaller width generalizes better. The optional matched
three-initialization width comparison proposed during planning has not been
executed; the ready-to-launch experiment uses the predetermined seed 9302.

No historical models, labels or analysis notebooks are changed by launch.
