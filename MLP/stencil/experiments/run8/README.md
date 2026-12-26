# Prepared stencil run8: local uncertainty-guided PSO

Run8 keeps the two-input **64 → 64** Stencil NN with SiLU activations, **10%
dropout** after both hidden activations, five existing outputs, and float64
weights. It changes how PSO chooses the next design for Finesse evaluation.

For a candidate ROC pair `x`, PSO minimizes:

```text
acquisition(x) = NN-predicted physical cost(x) - kappa * MC cost standard deviation(x)
```

The first term uses dropout-off NN powers. The standard deviation comes from
64 dropout predictions, with physical cost calculated separately for every
joint five-power draw. Standard deviation uses `ddof=1`; it is not the standard
error of the mean. This score supplies an exploration bonus, not a calibrated
confidence bound or a guarantee of lower Finesse reference cost.

## Launch and preparation checks

From `/home/xuesi.ma/ligo-opt`:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m archive.run
```

Preparation does not launch the experiment. Run the scratch-directory preflight
with:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m MLP.stencil.preflight_acquisition_run
```

`manifest.json` freezes initial labels, source checkpoints, the cached diagnostic
grid, and experiment settings. Startup validates the manifest before creating
production outputs. `preflight.json` and `validation.json` record readiness.
Existing production artifacts cause startup to refuse; interrupted runs are not
automatically resumed.

## Where the objective change lives

| File | Responsibility |
| --- | --- |
| `MLP/stencil/acquisition.py` | PSO acquisition score, candidate validity, selected-candidate records |
| `MLP/stencil/uncertainty.py` | Fixed dropout-mask bank and joint stochastic NN predictions |
| `MLP/stencil/acquisition_run.py` | Frozen run8 settings, exact base checkpoint copy, Finesse incumbent, local bounds, duplicate exclusions |
| `archive/run.py` | Connect acquisition PSO, Finesse evaluation, replay fine-tuning, and saved records |
| `analysis/surrogate_diagnostics/build_stencil_run8_report.py` | Completed-run Markdown, plots, evidence tables, and HTML report |

**`utils/calc.py` keeps the existing physical cost definition.** NN powers and
Finesse powers use that same cost arithmetic. Acquisition scores are recorded
separately from physical costs. Only the Finesse reference cost decides whether
a candidate becomes the new best design.

## Initial NN, labels, and best design

Run8 copies **run7's base checkpoint** into its own model directory. Every weight,
normalization buffer, and frozen response scale is copied exactly. It does not
train a fresh base model or copy run7's final weights or feedback labels.
Run-local supplemental paths and group identifiers are relocated while their
source hashes and original role manifest remain frozen.

The exact completed run4 initial data are reused:

- **80 initial training designs:** 63 eligible designs from the original split,
  plus 17 supplemental training designs.
- **15 validation designs:** retained for the existing checkpoint selection and
  validation diagnostics; never added to training replay or the initial incumbent.
- **5 previously examined evaluation designs:** retained for post-run comparison;
  their labels do not enter training, the acquisition score, or the incumbent.

No initial power simulations are repeated. The original 100-design/500-row base
file remains intact, including designs excluded by the all-five stability rule.
Run2's preprocessing reference, the nominal-plus-response loss, and the effective
response scale **0.892519708813148 W** stay frozen.

The initial incumbent is selected by calculating the **Finesse reference cost**
from the saved five powers of the 80 eligible initial training designs. Its
prepared value is:

```text
ITM ROC:                 -2878.9015028984577 m
ETM ROC:                  2748.471577430607 m
Finesse reference cost:   0.00247396258238461
Initial lower bounds:   [-3148.9015028984577, 2498.471577430607] m
Initial upper bounds:   [-2608.9015028984577, 2998.471577430607] m
```

Neither held-out/evaluation reference labels, the cached grid's reference costs,
nor run7 feedback are used to initialize the incumbent or choose online candidates.
Comparison checkpoints and the cached grid are frozen for reporting only.

## Search and feedback controls

| Control | Run8 setting |
| --- | --- |
| Feedback budget | 40 Finesse-selected designs, each with five power evaluations |
| PSO | 20 particles, 100 iterations per round; existing coefficients |
| PSO round seeds | `1729 + selection_round` |
| Kappa schedule | Rounds 1–3: `0`; round 4: `0.25`; repeat for all 40 rounds |
| Improvement / exploration rounds | 30 / 10 |
| Local half widths | ITM ±270 m, ETM ±250 m |
| Global ROC bounds | ITM `[-4134, -1434]` m; ETM `[1745, 4245]` m |
| Duplicate exclusion | Maximum absolute coordinate difference ≤0.1 m from an eligible initial training design or run8 feedback design |
| Dropout draws | 64 fixed masks shared across candidates throughout each PSO search |
| Mask-bank seed | `271828 + selection_round`; refreshed after fine-tuning |
| Fine-tuning | 20 epochs per round, learning rate `0.0001`, existing loss and replay |
| Newest feedback weight | 100; older feedback/base/supplemental training designs weight 1 |
| Physical objective | Existing full cost with equal power/perturbation weights |
| Geometry | Existing all-five stability, fixed nominal q, ROC perturbation fraction `0.0033` |

The local search rectangle is centered on the lowest **Finesse reference cost**
seen in the eligible initial training data and run8 feedback. Its half widths
stay fixed, with bounds clipped to the global limits. The center moves only when
Finesse confirms a strict improvement. Worse candidates remain useful training
examples and are excluded from repeat selection.

Each search uses a fixed dropout-mask bank shared across particles, batches, and
repeated evaluations. Candidate ordering does not redraw the masks. The bank is
replaced for the next round's updated checkpoint, and sampling preserves the
training RNG state. A candidate is rejected if deterministic powers/cost are
invalid, any dropout cost draw is invalid, its geometry fails the existing
guards, or it duplicates an evaluated design. A round with no finite candidate
stops before a new Finesse evaluation.

## What happens in every round

1. **PSO selects using the NN.** Minimize the acquisition score in the current
   local rectangle using the preceding round's checkpoint and mask bank.
2. **Finesse evaluates the selected design.** Calculate its nominal power and
   four perturbed powers, then calculate its unchanged Finesse reference cost.
3. **Update the best design.** Compare Finesse reference costs and move the center
   only if the selected design improves the best value.
4. **Teach the NN using Finesse powers.** Replay initial training designs and
   previous feedback, adding the new nominal power and four changes
   `P_perturbed - P_nominal`. The acquisition score and Finesse reference cost
   are not NN training targets. Fine-tune even when the candidate's cost is worse.
5. **Repeat with the updated NN.** Load the new checkpoint, create the next fixed
   mask bank, and search again. Validation remains deterministic with dropout off.

## Saved outputs and report

```text
MLP/stencil/data/run8/
    metadata.json, experiment_manifest.json, copied initial labels and CSVs
    round1.h5 ... round40.h5
    final_result.pkl, acquisition_state.json
    acquisition/
        initial_state.json
        round1_selected.npz, round1_selected.json ... round40_selected.npz/.json
        round1.json ... round40.json
        state_round1.json ... state_round40.json
    evaluation_25.h5, evaluation_25_samples.csv, evaluation/{summary.json,metrics.csv,...}
MLP/stencil/models/run8/
    base_500_stencil.pt
    stencil_predictor_finetuned_round1.pt/.txt ... round40.pt/.txt
analysis/surrogate_diagnostics/
    STENCIL_RUN8_FINDINGS.md
    STENCIL_RUN8_FINDINGS.html
```

The selected NPZ/JSON uncertainty artifacts are written **before Finesse** and
identify the producing checkpoint, hashes, mask seed, and round. A write failure
stops before spending that Finesse evaluation. The completed `roundN.json` record
is saved **after fine-tuning**, with separate NN physical cost, uncertainty,
kappa, acquisition score, Finesse reference cost, incumbent before/after, search
bounds, and feedback checkpoint provenance. State files retain the evaluated
coordinates and incumbent history.

After the 40-round loop, the completed report compares best Finesse reference
cost versus feedback budget, individual candidates, exploration rounds, local
search movement, and recorded uncertainty. The examined evaluation cohort is
reported with the existing historical comparisons. Raw dropout spread is an
exploration signal; successful acquisition must be judged by the best Finesse
reference cost reached under the same evaluation budget.

The report can also be generated from completed artifacts with:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_stencil_run8_report
```

Use `--data-dir` and `--output-dir` to review a different completed artifact copy.
Report generation reads saved JSON and optional evaluation CSV evidence; it
does not load model weights, launch PSO, fit the NN, or generate Finesse powers.
