# Archive

The current [Abbot BAX workflow](../MLP/abbot/README.md) uses shared
geometry helpers in `utils/cavity_geometry.py`. The following experiments
are retained for comparison and reproducibility.

| Experiment | Source or findings |
| --- | --- |
| Particle swarm optimization | [Workflow and commands](PSO.md) |
| Graph neural network | [GNN](GNN/) |
| Gaussian process | [GP stencil](GP/stencil/README.md) |
| Direct regression of cost | [Direct-cost MLP](MLP/direct_cost/README.md) |
| Early stencil experiments | [Run 1](stencil/STENCIL_RUN1_FINDINGS.md), [run 2](stencil/STENCIL_RUN2_FINDINGS.md), [run 3](stencil/STENCIL_RUN3_FINDINGS.md), [run 4](stencil/STENCIL_RUN4_FINDINGS.md) |

Run the previous PSO driver from the repository root with
`/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m archive.run`.
Its settings are in [run.py](run.py). The GNN, GP and direct-cost data
and model folders now sit beside their archived source code and remain
ignored by Git. Pointwise and stencil files stay under `MLP/`.
Early stencil reports are snapshots. Rebuilding them writes local copies
under `analysis/surrogate_diagnostics/`, where the plot and evidence files live.

## Locking-parameter template

`locking_template/` contains the original files moved from the repository root:

| File | Original role |
| --- | --- |
| `algorithm.py` | mpBAX candidate selection through `LockingAlgorithm` |
| `generators.py` | Uniform initial sampling through `gen_locking_initial` |
| `oracles.py` | Early Finesse wrapper through `FPOracle` |
| `test_locking.ipynb` | Demonstration of the earlier locking workflow |

The files were moved without changing their contents. Their original imports
were preserved; moving them does not make the old workflow runnable. In
particular, the notebook expects the missing `engine.py`, `LockingOracle`, and
`calc_objective` interfaces, and `algorithm.py` also expects `calc_objective`.

The earlier PSO workflow starts in `archive/run.py`. `SteppablePSO` now lives in
`../algorithm.py`; `ParallelPSO` remains in `../analysis/run_finesse_pso.py` for the
Finesse-only baseline. Finesse execution now lives in
`../oracles.py`. The root `../generators.py` has been repurposed for optimized-LHS
sampling and bounds validation; `../fabry_perot.py` coordinates initial simulations
and graph storage. The archived `locking_template/generators.py` is the original
uniform sampler and remains unchanged. The root `../oracles.py` now contains the
simulation functions formerly in `../utils/sim.py`; the archived oracle is unchanged.
The root `../algorithm.py` contains the steppable PSO class formerly in
`../PSOoptimizer.py`; the archived locking algorithm remains unchanged.

## Neural-network playground

`notebooks/NN_Playground.ipynb` was moved unchanged from the repository root.
It preserves an earlier inference experiment that imports the removed `run_GNN`
interface and references missing dataset/checkpoint paths. Its original imports,
paths, and outputs are retained for reference; it is not a runnable example of
the current workflow.
