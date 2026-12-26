# PSO and surrogate workflows

Optimize the radii of curvature (ROC) of the input test mass (ITM) and end test mass (ETM) in a Fabry–Perot cavity. A selectable graph neural network (GNN) or multilayer perceptron (MLP) predicts optical powers, particle swarm optimization (PSO) searches for a low-cost geometry, and Finesse simulations provide feedback to improve the selected surrogate.

The objective combines nominal optical power and sensitivity to small changes in mirror curvature. Lower cost is better. Finesse supplies the training labels and evaluates the geometry selected by each PSO search.

## Workflow

```text
Sample ITM/ETM radii using optimized Latin hypercube sampling
    ↓
Run Finesse and save five graphs per design
    ↓
Train the selected surrogate
    ↓
Search with PSO using surrogate-predicted powers ←────────┐
    ↓                                                   │
Evaluate the selected geometry with Finesse              │
    ↓                                                   │
Save the new graphs and fine-tune the surrogate ──────────┘
    ↓ after the final round
Save selected geometries, costs, powers, and evaluation metadata
```

Each initial design contributes five training graphs, matching the cost evaluations: its nominal cavity, ITM positive and negative perturbations with ETM unchanged, and ETM positive and negative perturbations with ITM unchanged. All four perturbations hold the nominal beam parameter `q` fixed to capture beam mismatch when mirror geometry changes. The step for each mirror is 0.33% of its ROC magnitude. All five graphs stay together in the initial 80/20 training/validation split for either surrogate.

The GNN consumes graph features describing mirror properties, beam parameters, and optical connections. It learns `log1p(power)` per node; inference converts predictions back to powers before calculating the objective. The surrogate path still uses Finesse model construction and beam tracing, but avoids full Finesse power simulations during PSO searches.

## Choose GNN or MLP

Set `SURROGATE_TYPE = "MLP"` in [archive/run.py](run.py) to select the MLP for base training,
PSO inference, and every fine-tuning round. `"GNN"` selects the graph network.
`MLP_VARIANT = "stencil"` selects the prepared two-input/five-output stencil
model, with code and outputs isolated in `MLP/stencil/`. See the
[stencil tutorial](../MLP/stencil/README.md). `MLP_VARIANT = "pointwise"` selects
the original scalar MLP, whose runs write to `MLP/data/runN/` and `MLP/models/runN/`;
GNN runs keep their existing paths.
Choose an unused `RUN_NUMBER` within the selected model's directories.

The pointwise MLP uses four inputs (both mirror curvatures and the real/imaginary input q),
two 64-neuron hidden layers, and one output for `DETECTOR`. It reuses saved Finesse
graphs as tabular training examples and still uses beam tracing for q during PSO.
Its learning rates and batch sizes are configured separately through
`MLP_BASE_TRAINING_PARAMS` and `MLP_FINETUNE_PARAMS` in `archive/run.py`.

Start with the [MLP tutorial](../MLP/README.md) for an explanation of each module,
input scaling, layers, training, checkpoints, and feedback. The MLP's base
validation designs remain held out throughout fine-tuning, and its initial
training-only input scaling stays fixed. `MLP_LOSS_CONFIG` adds extra loss sensitivity
near the 282.09 power plateau, with center-only validation error recorded in each
checkpoint and training log. See the [loss tutorial](../MLP/README.md#6-learn-the-central-power-plateau-more-accurately)
for the formula and settings.

## Environment

Run commands from the repository root. On the project machine, use the existing environment explicitly:

```bash
cd /home/xuesi.ma/ligo-opt
/home/xuesi.ma/.conda/envs/ligoopt/bin/python --version
```

The main dependencies are Finesse, PyTorch, PyTorch Geometric, scikit-opt (`sko`), NumPy, SciPy, NetworkX, h5py, tqdm, and Matplotlib. Notebook work also needs a Jupyter environment using the same Python interpreter. Training and inference select CUDA when available and otherwise use the CPU. The multiprocessing baseline and Finesse cost-map scripts target Linux.

This repository does not yet provide a dependency lockfile or environment specification. Use the existing `ligoopt` environment; for a new machine, obtain its environment specification from the project maintainer. If installing packages into this environment, invoke pip as `/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m pip`.

## Start an optimization experiment

Edit [archive/run.py](run.py) before launching. Its experiment settings are grouped as Python constants at the top; it has no command-line argument parser or YAML configuration loader.

| Setting | Location | Current value or behavior |
| --- | --- | --- |
| Surrogate | `archive/run.py`: `SURROGATE_TYPE`, `MLP_VARIANT` | `"MLP"`, `"stencil"` for the prepared run8; pointwise MLP and GNN also supported |
| Experiment ID | `archive/run.py`: `RUN_NUMBER` | `8` within the stencil directories; choose an unused positive integer for later experiments |
| Initial sampling seed | `archive/run.py`: `INITIAL_DATA_SEED` | 9302 |
| Initial design count | `archive/run.py`: `INITIAL_DESIGN_POINTS` | Reuse run4 labels: 80 train / 15 validation / five examined evaluation stable designs; no new initial powers |
| Initial data source | `archive/run.py`: `INITIAL_DATA_REUSE_SOURCE` | Copy `MLP/stencil/data/run4/base_500.h5` and its `initial_samples.csv` at startup; supplemental labels stay separate |
| ITM ROC bounds | `archive/run.py`: `ITM_ROC_BOUNDS` | Global caps −4134 to −1434 m; run8 searches ±270 m around the best Finesse-confirmed ITM ROC |
| ETM ROC bounds | `archive/run.py`: `ETM_ROC_BOUNDS` | Global caps 1745 to 4245 m; run8 searches ±250 m around the best Finesse-confirmed ETM ROC |
| Feedback rounds | `archive/run.py`: `TOTAL_ROUNDS` | 40 |
| PSO settings | `archive/run.py`: `PSO_SETTINGS` | 20 particles, 100 iterations per round |
| PSO random seed | `archive/run.py`: `PSO_SEED` | 1729; round N uses `PSO_SEED + N` (rounds 1–40 use 1730–1769) |
| Selected detector | `archive/run.py`: `DETECTOR` | `p_ITM_p2_i` |
| GNN base training | `archive/run.py`: `GNN_BASE_TRAINING_PARAMS` | 200 epochs, learning rate `1e-5` |
| GNN fine-tuning | `archive/run.py`: `GNN_FINETUNE_PARAMS` | 20 epochs per round, learning rate `5e-7` |
| MLP base training | `archive/run.py`: `STENCIL_BASE_TRAINING_PARAMS` / `MLP_BASE_TRAINING_PARAMS` | Run8 copies run7's base checkpoint with zero new base optimizer updates; ordinary MLP base training uses 1,000 epochs, learning rate `1e-3` |
| MLP fine-tuning | `archive/run.py`: `STENCIL_FINETUNE_PARAMS` / `MLP_FINETUNE_PARAMS` | 20 epochs per round, learning rate `1e-4` |
| MLP checkpoint selection | `archive/run.py`: both MLP training dictionaries, `checkpoint_selection` | `"nominal_delta_loss"`: lowest validation nominal-power plus signed-difference loss |
| MLP difference-loss weight | `archive/run.py`: `MLP_LOSS_CONFIG['delta_weight']` | `10.0` in both training and the combined validation selection score |
| Stencil response-scale multiplier | `archive/run.py`: `STENCIL_BASE_TRAINING_PARAMS`, `STENCIL_FINETUNE_PARAMS` | Top-level `delta_scale_multiplier=0.1`; effective scale ≈0.89252 W from the ≈8.9252 W training reference |
| Stencil stability policy | `archive/run.py`: both stencil training dictionaries | `stability_policy='all_five'`, length 3994.47 m; require strict `0<G<1` for nominal and all four partners |
| Stencil preprocessing reference | `archive/run.py`: both stencil training dictionaries | Run8 copies run7 base weights and frozen run2 normalization/scales; no run7 feedback is reused |
| Newest-data loss weight | `archive/run.py`: `FINETUNE_WEIGHT` | Explicit 100 for stencil run8; `None` selects automatic weighting for other prepared variants |
| Stencil architecture | `archive/run.py`: `_active_training_settings()` | Run8 selects float64 2 → 64 → 64 → 5 with ROC inputs and 10% hidden dropout; standalone default has zero dropout |
| Pointwise MLP architecture | `MLP/model.py`: `DEFAULT_MODEL_CONFIG` | 4 → 64 → 64 → 1, with saved input standardization |
| GNN architecture | `archive/GNN/power_predictor.py`: `DEFAULT_MODEL_CONFIG` | Shared by base training, fine-tuning, and inference |
| Objective | `utils/calc.py`: `COST_MODE` | `"full"`, with both weights set to `0.5` |
| Run8 PSO acquisition | `MLP/stencil/acquisition.py` | NN physical cost minus κ × 64-draw MC cost SD; κ cycles `0,0,0,0.25`; physical cost unchanged |
| Evaluation mode | `PSOoptimizer.py`: `EVALUATION_MODE` | `"perturbed"` |
| Initial and optimization perturbation | `perturbation.py`: `roc_perturbation_percent` | `0.0033`, or 0.33% of each ROC magnitude |

Data and model paths in `archive/run.py` are anchored to the repository, so launching it from a different working directory uses the same locations.

Initial data and cost evaluation both use `perturbation.calc_perturbed_params`. Sampling bounds apply to nominal designs; their four perturbations may extend slightly beyond those bounds, matching the cost evaluation.

The prepared stencil run8 uses two ROC inputs, two 64-neuron SiLU layers,
and 10% hidden dropout. It starts from an exact copy of run7's base checkpoint,
performs zero new base optimizer updates, and reuses run4's exact 80 training,
15 validation and five examined evaluation designs. PSO minimizes the unchanged
NN-predicted physical cost minus κ times MC cost standard deviation, using 64
fixed dropout masks shared across candidates throughout each search. Three
improvement rounds with κ=0 are followed by one exploration round with κ=0.25.

The search rectangle has fixed half widths of 270 m ITM and 250 m ETM around
the best Finesse-confirmed training/feedback design, clipped to global bounds.
Only a better Finesse reference cost moves that center. Each selected design's
Finesse nominal power and four power changes supply the NN training targets,
including candidates that do not improve the best cost. Forty rounds retain
20 fine-tuning epochs, newest-feedback weight 100, and 12,940 fine-tuning
optimizer updates. No run7 feedback, evaluation labels or cached reference costs
enter the incumbent or acquisition. See the
[run8 contract](../MLP/stencil/experiments/run8/README.md),
[manifest](../MLP/stencil/experiments/run8/manifest.json), and
[preflight record](../MLP/stencil/experiments/run8/preflight.json). The completed-run
report will be `analysis/surrogate_diagnostics/STENCIL_RUN8_FINDINGS.html`.

Completed run7 retained deterministic PSO while reporting 64-draw online and
256-draw post-run uncertainty. Its development diagnostics and completed
[report](../analysis/surrogate_diagnostics/STENCIL_RUN7_FINDINGS.md) remain
available; the raw dropout spread is not a calibrated confidence guarantee.

Each round resets NumPy's MT19937 stream to `PSO_SEED + round` immediately before
constructing its swarm. Seed 1729 gives round seeds 1730-1769, matching runs7/8;
different model costs can still produce different trajectories. Startup records
the seed schedule and the stencil contract. The full run starts when you launch:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m archive.run
```

Startup rejects a run if its data or model directory contains artifacts. The script starts a fresh experiment; it does not resume an interrupted optimization. Initial training and per-round files are written along the way, while `final_result.pkl` is written only after all rounds finish.

For the prepared run, startup validates the source dataset, sample index,
reference checkpoint, preprocessing, and eligible split before creating the run
directories, copies both data files, and records source/reference hashes and
eligibility masks in metadata. The full run begins only when you execute the launch
command. To generate initial data for another run, choose an unused run number
and set `INITIAL_DATA_REUSE_SOURCE = None`.

Round 1 searches with the base checkpoint. Round N searches with the checkpoint produced by fine-tuning round N−1. Every graph from the newest Finesse round participates in fine-tuning; historical graphs supply replay and validation data. The default newest-data loss weight is `max(1, initial_graph_count / newest_round_graph_count)`.

### Objective and evaluation modes

Configure the objective in [utils/calc.py](../utils/calc.py):

- `design_power`: inverse nominal power, `1 / P_nominal`.
- `perturbation`: sum of the four absolute power changes divided by their corresponding ROC step magnitudes.
- `full`: weighted sum of the two terms using `FULL_POWER_WEIGHT` and `FULL_PERTURBATION_WEIGHT`. These terms have different units; the weights control their relative contribution.

Invalid nominal power receives infinite cost. Perturbation cost also rejects nonfinite or negative selected powers and invalid step magnitudes.

In [PSOoptimizer.py](../PSOoptimizer.py), `EVALUATION_MODE="perturbed"` supplies all five evaluations. `"nominal"` supplies only the design point and requires `COST_MODE="design_power"`. In perturbed mode, pointwise MLP and GNN evaluate a swarm in two batches: nominal geometries followed by their fixed-q perturbations. Finesse feedback writes five graphs per selected design; nominal mode writes one.

The stencil variant predicts all five powers in one joint network batch, while
retaining the five-geometry stability/beam checks and the same cost calculation.
Its full run stores data under `MLP/stencil/data/runN/` and checkpoints under
`MLP/stencil/models/runN/`.

`RECORD_FULL_COST=True` in `utils/calc.py` currently appends full-cost evaluations to `analysis/results/full_cost_records.csv`. This log combines calls across runs and scripts. Set it to `False` to disable that diagnostic output.

## Files and responsibilities

| File | Responsibility |
| --- | --- |
| [archive/run.py](run.py) | Configure and orchestrate the complete experiment |
| [generators.py](../generators.py) | Sample initial ITM/ETM geometries using optimized LHS and validate bounds |
| [fabry_perot.py](../fabry_perot.py) | Coordinate sampling and write each nominal design followed by its four perturbations |
| [train_power_predictor.py](../train_power_predictor.py) | Load graph datasets, split complete initial design groups, and train the base GNN |
| [finetune_power_predictor.py](../finetune_power_predictor.py) | Load prior/new round data and fine-tune the previous checkpoint |
| [algorithm.py](../algorithm.py) | Implement `SteppablePSO` for the main optimization workflow |
| [PSOoptimizer.py](../PSOoptimizer.py) | Build GNN, MLP, or Finesse objective functions |
| [perturbation.py](../perturbation.py) | Calculate the four ROC perturbations and their step magnitudes |
| [utils/finesse_base.py](../utils/finesse_base.py) | Define the cavity, lock, detectors, and model templates |
| [oracles.py](../oracles.py) | Run Finesse and extract node powers and beam parameters |
| [utils/calc.py](../utils/calc.py) | Calculate objectives from nominal and perturbed powers |
| [utils/run_metadata.py](../utils/run_metadata.py) | Save startup settings, code revision, software versions, and artifact paths |
| [utils/power_results.py](../utils/power_results.py) | Capture winning evaluations and reconstruct their costs |
| [utils/training_groups.py](../utils/training_groups.py) | Read initial design group sizes and split complete groups without leakage |
| [archive/GNN/power_predictor.py](../archive/GNN/power_predictor.py) | Define `LinGNN` and the shared `build_power_predictor()` factory |
| [archive/GNN/GNN_run.py](../archive/GNN/GNN_run.py) | Load checkpoints and perform scalar or batched power prediction |
| [archive/GNN/GNN_utils.py](../archive/GNN/GNN_utils.py) | Construct modified cavity models, convert models to graphs, and append HDF5 data |

Start reading with `archive/run.py`, then follow the relevant module for sampling, training, or evaluation.

The shared model factory uses graph transformer layers followed by ordinary linear layers. Change `DEFAULT_MODEL_CONFIG` to keep all workflow stages consistent. Training and fine-tuning also accept `graph_layers` and `linear_layers` overrides; use the same overrides when loading those checkpoints with `GNNPowerPredictor`. The older `gat_layers` and `kan_layers` training keywords remain accepted as aliases. Existing `gat10_kan5` checkpoint filenames are retained for compatibility.

## Experiment outputs

For run N with G initial graphs:

```text
archive/GNN/data/runN/
    metadata.json
    README.md
    base_G.h5
    round1.h5 ... round40.h5
    final_result.pkl
archive/GNN/models/runN/
    base_G_gat10_kan5.pt
    base_G_gat10_kan5.txt
    power_predictor_ligoParams_finetuned_round1.pt
    power_predictor_ligoParams_finetuned_round1.txt
    ... matching checkpoint/log pairs through round40
```

The round count follows `archive/run.py`. HDF5 files store serialized NetworkX graphs under `sim_0`, `sim_1`, and subsequent keys. New initial datasets record `design_group_size=5` in their HDF5 attributes; older datasets without that attribute retain their two-sample grouping. `initial_samples.csv` labels the consecutive samples `design`, `ITM_plus`, `ITM_minus`, `ETM_plus`, and `ETM_minus`. MLP checkpoints also persist the initial group size for validation during fine-tuning. Model `.pt` files store weights, and matching `.txt` files contain training logs. Experiment data in `archive/GNN/data/`, model checkpoints, and `Figures/` are ignored by Git. Keep local copies or share these artifacts separately; existing historical commits may still contain data. Generated results in `analysis/results/` are also ignored by Git and kept locally.

Every new run writes `README.md` alongside `metadata.json` in `<SURROGATE_TYPE>/data/runN/`, before data generation. The README provides a readable snapshot of the run's purpose, settings, output paths, code revision, and software versions. Set the optional `RUN_NOTES` string in `archive/run.py` to describe what you are trying or what changed from an earlier run. These notes are saved in both files. Existing runs are not modified.

`metadata.json` is written once after the fresh-run check, before data generation. It records the UTC start time, run number, planned rounds, sampling bounds/count/seed, both ROC perturbation fractions (0.0033 means 0.33%), PSO settings, training parameters, fine-tuning weight setting, selected model architecture, detector and objective settings, Git commit and dirty flag, Python/package versions, and repository-relative artifact paths. A `null` fine-tuning weight with mode `automatic` means the weight will be calculated from actual graph counts during each round.

Under `settings.pso`, the constructor settings are accompanied by `seed`,
`round_seed_rule` (`"seed + round (1-based)"`), `round_seeds`, and `rng`
(`"numpy.random.RandomState (MT19937)"`). The saved list documents the planned
seed for every round, including rounds not reached if execution stops early.

The file stays available if the experiment stops early; its presence does not indicate completion. Existing metadata is never overwritten. Unavailable Git information or package versions are recorded as `null`. The dirty flag includes tracked edits and untracked files, excluding ignored outputs; it does not preserve the edits themselves. The PSO seed schedule makes search randomness repeatable, but this startup record does not capture every random state, enable resume, or guarantee identical results across software or hardware environments. It is ignored with the rest of `archive/GNN/data/`; copy it along with the experiment artifacts when sharing a run.

Both models now also save the model-neutral `costs_surrogate`, `powers_surrogate`,
and `evaluations_surrogate` lists. MLP uses `*_mlp` aliases; GNN retains `*_gnn`
aliases for existing analysis. Finesse entries retain their names. Startup metadata
records `surrogate_type` and the selected model's architecture and training settings.
The example tree above and older GNN-specific analysis scripts use GNN filenames.

The GNN `final_result.pkl` contains round-aligned lists:

- `data`: selected `(ITM_ROC, ETM_ROC)` geometries.
- `costs_gnn`, `costs_finesse`: predicted and simulated costs at those geometries.
- `powers_gnn`, `powers_finesse`: detector powers named `nominal`, `ITM_plus`, `ITM_minus`, `ETM_plus`, and `ETM_minus`. Unevaluated perturbations are `None` in nominal mode.
- `evaluations_gnn`, `evaluations_finesse`: powers together with geometry, cost, detector, checkpoint path, perturbation steps, modes, and weights.

For example, inspect a completed run in a notebook using the project interpreter:

```python
import pickle
from pathlib import Path
from utils.power_results import reconstruct_cost

result_path = Path("archive/GNN/data/run12/final_result.pkl")  # select your completed run
with result_path.open("rb") as stream:
    result = pickle.load(stream)

print(result["data"][-1])
print(result["powers_finesse"][-1])
print(reconstruct_cost(result["evaluations_finesse"][-1]))
```

Cost reconstruction uses saved numbers without rerunning inference or simulation. Older result files may contain only `data`, `costs_gnn`, and `costs_finesse`.

## Baselines and analysis

The `analysis/` folder contains baseline scripts, cost-map tools, and exploratory notebooks. Run its scripts as modules from the repository root. Baseline text results and the shared full-cost CSV live in `analysis/results/`. The baseline defaults to `analysis/results/Testing_Ground_results_perturbed.txt`.

[run_finesse_pso.py](../analysis/run_finesse_pso.py) runs a Finesse-only PSO baseline with a bounded worker pool. It evaluates the nominal design and all four perturbations using the objective selected in `utils/calc.py`:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.run_finesse_pso --help
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.run_finesse_pso --workers 8 --population 16 --iterations 20 --output analysis/results/baseline_results.txt
```

[perturbation_cost_map_finesse.py](../analysis/perturbation_cost_map_finesse.py) and [perturbation_cost_map_gnn.py](../analysis/perturbation_cost_map_gnn.py) compute resumable 50×50 cost maps. Both always evaluate all five geometries and follow `COST_MODE` and its weights. Their default detector is `p_ITM_p2_i`, shared with `archive/run.py` through `utils/detectors.py`. New Finesse/GNN map filenames include the detector name; older `p_ETM_p1_i` caches are preserved and must be recomputed for comparisons at the workflow detector.

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.perturbation_cost_map_finesse --help
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.perturbation_cost_map_gnn --help
```

Default script output and checkpoint paths are anchored to the repository location. Explicit `--output` paths are used as supplied (relative paths resolve from the working directory). Maps are saved under `archive/GNN/data/subspace/` by default. Rerunning resumes compatible output; `--overwrite` starts it again. For GNN maps, select the checkpoint with `--model-path`; the script currently defaults to run 11, round 40. Checkpoint and objective metadata are checked before resuming.

[perturbation_cost_map_mlp.py](../analysis/perturbation_cost_map_mlp.py) defaults to
run6's final checkpoint and saves under `MLP/data/subspace/`. Its default filename
includes the checkpoint directory, checkpoint name, and detector, keeping older
run1/run3 caches separate. The MLP cost-map cell in `subspace_plot.ipynb` uses the
selected `run_num` to locate the matching checkpoint-specific map and validates
its checkpoint hash and objective settings before plotting.

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.perturbation_cost_map_mlp --device cpu
```

Open notebooks with the `ligoopt` kernel and run their setup cells first. Their setup resolves the repository root for project imports and existing `GNN/` and `Figures/` paths. The runtime notebook already supplies this setup; the other three notebooks now include it. Scientific cells and saved outputs were preserved. `finesse_test.ipynb` still contains a legacy tuple argument to `finesse_sim()` that needs repair before running all its cells.

- [subspace_plot.ipynb](../analysis/subspace_plot.ipynb): cost maps, optimization trajectories, and GNN/Finesse comparisons. Select the intended run, checkpoints, detector, and map files before executing.
- [PSO_runtime_analysis.ipynb](../analysis/PSO_runtime_analysis.ipynb): profile the surrogate PSO workflow; review its run/checkpoint settings before executing.
- [Testing_Ground.ipynb](../analysis/Testing_Ground.ipynb) and [finesse_test.ipynb](../analysis/finesse_test.ipynb): exploratory simulation notebooks.

## Tests

Local regression tests live in `tests/`, which is ignored by Git and is not included in a fresh clone. When that folder is available, run the tests from the repository root:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m unittest discover -s tests -p 'test_*.py' -v
```

The current tests cover initial sampling and paired graph splits (`test_initial_data.py`), fine-tuning weights (`test_finetune_weight.py`), GNN model reuse and batching (`test_gnn_model_reuse.py`), and captured powers and result alignment (`test_power_results.py`). `test_analysis_paths.py` also checks default output locations and CSV append behavior. `test_workflow_cleanup.py` compares model predictions and training updates against the pre-cleanup implementation. These tests exercise focused behavior rather than launching a full optimization experiment.

The new MLP checks are tracked under `MLP/tests/` and run separately:

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m unittest discover -s MLP/tests -p 'test_*.py' -v
```

## Gaussian-process stencil experiment

The archived [GP stencil backend](../archive/GP/stencil/README.md) has its own data, checkpoints, and run numbering. Its first
run reuses stencil run4's 80 training and 15 validation designs, predicts the
five stencil quantities with uncertainty, and uses PSO to search expected
improvement before each Finesse feedback evaluation.

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m archive.GP.stencil.run
```

Use `--base-only` to inspect initial GP predictions without online simulations,
or `--resume` to continue a started experiment. The GPyTorch backend defaults to
CUDA when available; select a particular GPU with `--device cuda:3` (automatic
selection uses logical CUDA 0 and does not find an idle GPU). See the GP README for configuration,
output locations, and the separate acquisition/physical-cost records.

## Legacy files

The earlier locking-parameter template is preserved in [archive/locking_template/](../archive/locking_template/): `algorithm.py`, `generators.py`, `oracles.py`, and `test_locking.ipynb`. See the [archive notes](../archive/README.md) for their status. These files are outside the current `archive/run.py` workflow; mpBAX is not required by the current experiment.

[NN_Playground.ipynb](../archive/notebooks/NN_Playground.ipynb) is archived under `archive/notebooks/`. It references the removed `run_GNN` interface and old dataset/checkpoint paths, and needs repair before being used as a runnable example.
