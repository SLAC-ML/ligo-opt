# Prepared stencil run5: nominal beam-radius inputs

Run5 completed all forty rounds and post-training evaluation. See the
[findings](../../../../analysis/surrogate_diagnostics/STENCIL_RUN5_FINDINGS.html),
[full specification](../../BEAM_SIZE_RUN5_PLAN.md),
[source manifest](manifest.json) and [read-only preflight evidence](preflight.json).

The NN takes four inputs: both nominal ROCs and natural logs of the nominal
ITM/ETM beam radii in metres. Its five output heads, grouped loss, lambda 10,
effective response scale 0.892519708813148 W, strict all-five gate, seed schedule,
feedback weight 100 and 25,940 planned optimizer updates retain run4's controls.

The exact run4 labels are copied on launch. Initial fitting uses 80 designs;
checkpoint selection uses the same 15 validation designs. The five previously
examined evaluation designs are copied only after the completed final result
is saved. No new initial/evaluation powers or LHS designs are generated.
The forty adaptive feedback rounds still obtain their usual new Finesse labels.

Only the two ROC normalization entries and response scale come from run2.
Beam normalization uses the eighty training designs. Every normalization entry
then stays fixed. All model weights start fresh with seed 9302.

Run from the repository root:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m archive.run
```

Outputs will be under `MLP/stencil/data/run5/` and `MLP/stencil/models/run5/`.
Startup rejects existing artifacts. CPU is supported; CUDA is selected when
available for network execution. Beam traces run on CPU. Earlier runs are kept.

Before starting, the same preflight can be repeated without creating production
outputs, fitting weights or solving optical powers:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m MLP.stencil.preflight_beam_run
```

After the full run finishes, these commands reuse the saved powers and cached
50x50 cost grid. The audits refuse to overwrite existing output directories.

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_beam_checkpoint_audit
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.stencil_beam_grid_audit --output analysis/surrogate_diagnostics/outputs/stencil_run5_grid
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_stencil_run5_report.py
/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_stencil_run5_notebook.py --execute
```

The analyses compare ten base/final models on shared cohorts, reconstruct all
41 run5 checkpoint selection scores, verify frozen preprocessing/cache hashes,
retain original online errors, and measure grid cost errors plus top-50 overlap
and Spearman ranking in the fixed low-cost core. Grid truth contains costs only;
no true grid power/response labels are inferred. The overview reports evidence;
scientific interpretation follows after inspecting completed results.

Validation designs selected checkpoints. The five evaluation designs are a small
examined development comparison. Online locations differ adaptively, and this
is one seed schedule. Keep the existing verified incumbent until a new Finesse
result beats it.
