"""Run a complete surrogate-assisted ITM/ETM ROC optimization experiment.

Choose SURROGATE_TYPE = "GNN" or "MLP", an MLP_VARIANT, and an unused RUN_NUMBER.
Both choices follow the same experiment:
  1. Generate or copy initial Finesse design graphs and perturbation partners.
  2. Train a base surrogate (MLP reads a numeric row from each saved graph).
  3. Search for mirror curvatures with PSO using predicted optical powers.
  4. Evaluate the selected design with Finesse and save its feedback graphs.
  5. Fine-tune the selected surrogate and repeat.

Stencil outputs live under MLP/stencil/{data,models}/runN; pointwise MLP and
GNN outputs live under MLP/{data,models}/runN and archive/GNN/{data,models}/runN respectively.
Startup rejects existing artifacts instead of overwriting an earlier experiment.
The final result uses costs_surrogate/powers_surrogate/evaluations_surrogate for
both networks, plus matching *_gnn or *_mlp aliases. Finesse keys are unchanged.
Power records come from original evaluations. Run8 minimizes a separate local
uncertainty-adjusted acquisition score while retaining physical cost records.

Usage:
    /home/xuesi.ma/.conda/envs/ligoopt/bin/python -m archive.run
"""


###############################
# Add additional note to README
###############################

RUN_NOTES = (
    "Stencil run8: initialize from run7 base weights and frozen preprocessing, "
    "two ROC inputs and 64-by-64 SiLU layers with dropout0.1. PSO minimizes "
    "dropout-off physical cost minus kappa times cost SD from64 shared fixed masks. "
    "Kappa repeats0,0,0,0.25; local halfwidths270/250m around best training/feedback "
    "Finesse reference design. Forty Finesse feedback rounds and20-epoch updates "
    "with newest weight100. Same80/15/5 run4 design roles. Physical cost unchanged. "
    "Run7 feedback, held-out truths and cached-grid truths never select candidates."
)

###############################
# END
###############################

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import csv
import hashlib
import math
import pickle
import shutil

import h5py
import numpy as np

import perturbation
import PSOoptimizer
from archive.GNN import power_predictor
from utils import calc
from utils.cavity_stability import (
    STABILITY_BOUNDARY_POLICY, STABILITY_CONVENTION, validate_stability_policy,
)
from utils.detectors import POWER_DETECTOR
from utils.run_metadata import write_run_metadata

from fabry_perot import generate_initial_data
from train_power_predictor import train_base_power_predictor
from utils.finesse_base import base_kat, gnn_base_kat
from utils.power_results import PowerEvaluationRecorder
from utils.progress import progress_bar as tqdm, write as progress_write
from utils.training_groups import INITIAL_GROUP_SIZE, INITIAL_SAMPLE_TYPES
from PSOoptimizer import main_wrapper_PSO
from algorithm import SteppablePSO
from finetune_power_predictor import run_finetune


# This is the model switch. MLP = a small fully connected neural network;
# GNN = the existing network that passes information along optical graph edges.
# See MLP/README.md for a walkthrough of the new model and its training process.
SURROGATE_TYPE = "MLP"  # Change to "MLP" to run the MLP workflow.
MLP_VARIANT = "stencil"  # "pointwise" selects the original four-input scalar MLP.

# Choose an unused ID within the selected variant's folder. Stencil run8 uses
# MLP/stencil/{data,models}/run8, separately from pointwise MLP and GNN runs.
RUN_NUMBER = 8

STENCIL_BEAM_ENABLED = (SURROGATE_TYPE == 'MLP' and MLP_VARIANT == 'stencil' and RUN_NUMBER == 5)
STENCIL_WIDTH_ENABLED = (SURROGATE_TYPE == 'MLP' and MLP_VARIANT == 'stencil' and RUN_NUMBER == 6)
STENCIL_DROPOUT_ENABLED = (SURROGATE_TYPE == 'MLP' and MLP_VARIANT == 'stencil' and RUN_NUMBER == 7)
STENCIL_ACQUISITION_ENABLED = (SURROGATE_TYPE == 'MLP' and MLP_VARIANT == 'stencil' and RUN_NUMBER == 8)
STENCIL_REUSED_LABELS_ENABLED = (STENCIL_BEAM_ENABLED or STENCIL_WIDTH_ENABLED
                               or STENCIL_DROPOUT_ENABLED or STENCIL_ACQUISITION_ENABLED)
STENCIL_ACQUISITION_SETTINGS = {
    'method': 'local_mc_dropout_uncertainty_bonus', 'cost_mode': 'full',
    'samples': 64, 'seed': 271828, 'seed_rule': 'seed + selection_round',
    'kappa_schedule': [0.0, 0.0, 0.0, 0.25],
    'local_half_width_m': [270.0, 250.0],
    'global_bounds_m': [[-4134.0, -1434.0], [1745.0, 4245.0]],
    'duplicate_tolerance_m': 0.1,
    'invalid_draw_policy': 'reject_candidate_if_any_cost_draw_invalid',
    'base_initialization': 'exact_run7_base_weights_and_frozen_preprocessing',
}
STENCIL_MC_SETTINGS = {
    'method': 'mc_dropout', 'online_samples': 64, 'diagnostic_samples': 256,
    'seed': 271828, 'online_seed_rule': 'seed + selection_round',
    'diagnostic_seed_rule': 'seed + 10000 + stage_index * 100 + cohort_index',
    'interval_quantile_levels': [0.025, 0.975],
    'pso_prediction_mode': 'deterministic_dropout_off',
    'std_definition': 'sample_standard_deviation_ddof_1_not_standard_error',
}

# This experiment adds labels only when run.py is launched. The checked-in
# manifest assigns training/evaluation roles before any new power is known.
STENCIL_REPLENISHMENT_ENABLED = (
    SURROGATE_TYPE == 'MLP' and MLP_VARIANT == 'stencil' and RUN_NUMBER == 4
)
STENCIL_REPLENISHMENT_MANIFEST = (
    Path(__file__).resolve().parents[1] / 'MLP/stencil/experiments/run4/manifest.json'
    if STENCIL_REPLENISHMENT_ENABLED or STENCIL_REUSED_LABELS_ENABLED else None
)


# Each optimized-LHS point produces five graphs: its self-consistent design and
# ITM +/-, ETM +/- perturbations with the design q held fixed, matching the cost.
INITIAL_DESIGN_POINTS = 100
INITIAL_GRAPH_COUNT = INITIAL_GROUP_SIZE * INITIAL_DESIGN_POINTS

ITM_ROC_NOMINAL = -1934
ETM_ROC_NOMINAL = 2245
ITM_ROC_BOUNDS = (ITM_ROC_NOMINAL - 2200, ITM_ROC_NOMINAL + 500)
ETM_ROC_BOUNDS = (ETM_ROC_NOMINAL - 500, ETM_ROC_NOMINAL + 2000)

# Experiment controls. Objective settings remain in utils/calc.py, and
# architectures live in archive/GNN/power_predictor.py, MLP/model.py, and MLP/stencil/model.py.
INITIAL_DATA_SEED = 9302
# Copy these trusted local simulation outputs only when this run starts. This
# holds the exact initial samples fixed while comparing surrogate variants.
# Set to None for fresh optimized-LHS data. GNN keeps its generation workflow.
INITIAL_DATA_REUSE_SOURCE = (
    'MLP/stencil/data/run4/base_500.h5' if STENCIL_REUSED_LABELS_ENABLED
    else 'MLP/stencil/data/run3/base_500.h5' if STENCIL_REPLENISHMENT_ENABLED
    else 'MLP/data/run4/base_500.h5' if SURROGATE_TYPE == 'MLP' else None
)
TOTAL_ROUNDS = 40
DETECTOR = POWER_DETECTOR  # Shared with analysis; configured in utils/detectors.py.
# Independent of the initial-data/training seed. Round N uses PSO_SEED + N;
# keep this value and TOTAL_ROUNDS fixed across matched experiments.
PSO_SEED = 1729
PSO_SETTINGS = {
    'pop': 20,
    'max_iter': 100,
    'w': 0.9,
    'c1': 2.0,
    'c2': 0.4,
    'verbose': True,
}
# These two dictionaries apply only when SURROGATE_TYPE = "GNN".
# For MLP runs, edit MLP_BASE_TRAINING_PARAMS and MLP_FINETUNE_PARAMS below.
GNN_BASE_TRAINING_PARAMS = {
    'batch_size': 100,
    'save_loss_interval': 5,
    'print_interval': 1,
    'n_epochs': 200,
    'learning_rate': 1e-5,
}
GNN_FINETUNE_PARAMS = {
    'batch_size': 100,
    'save_loss_interval': 5,
    'print_interval': 1,
    'n_epochs': 20,
    'learning_rate': 5e-7,
}
# Supervise nominal power and the signed power responses used by the objective.
# The existing center-focused criterion supplies the nominal power term.
# Set supervision to "row_power" for the previous all-row training loss.
MLP_LOSS_CONFIG = {
    'mode': 'center_focused',
    'supervision': 'nominal_delta',
    'delta_weight': 10.0,  # Lambda: shared by training and joint validation selection.
    'delta_scale_floor_w': 1.0,  # Fixed scale: max(floor, initial-training delta RMS).
    'center_power': 282.09,
    'center_width': 0.01,
    'center_error_scale': 0.001,
    'center_weight': 10.0,
}
MLP_BASE_TRAINING_PARAMS = {
    'loss': MLP_LOSS_CONFIG,
    'checkpoint_selection': 'nominal_delta_loss',
    'batch_size': 32,       # Number of examples used for one weight update.
    'n_epochs': 1000,       # One epoch visits every training example once.
    'learning_rate': 1e-3,  # Controls the size of each optimizer update.
    'weight_decay': 1e-4,   # Discourages unnecessarily large weights (overfitting).
    'save_loss_interval': 5,
    'print_interval': 10,
}
MLP_FINETUNE_PARAMS = {
    'loss': MLP_LOSS_CONFIG,
    'checkpoint_selection': 'nominal_delta_loss',
    'batch_size': 32,
    'n_epochs': 20,
    'learning_rate': 1e-4,  # Smaller updates when adapting an already trained MLP.
    'weight_decay': 1e-4,
    'save_loss_interval': 5,
    'print_interval': 5,
}
# Stencil batch_size remains a row-equivalent budget, not a count of designs.
# The grouped loader preserves whole designs and the corresponding number of
# optimizer updates. Keep separate dictionaries for explicit variant settings.
# This multiplier is stencil-only and applies after the reference scale floor:
# effective s = multiplier * max(floor, initial-training response RMS).
# Fine-tuning validates the multiplier and inherits the frozen effective scale.
STENCIL_BASE_TRAINING_PARAMS = {
    **MLP_BASE_TRAINING_PARAMS,
    'delta_scale_multiplier': 0.1,
    'stability_policy': 'all_five',
    'cavity_length_m': 3994.47,
    # Only preprocessing/split provenance is inherited; weights start fresh.
    'reference_checkpoint': str(
        Path(__file__).resolve().parents[1] / 'MLP/stencil/models/run2/base_500_stencil.pt'
    ),
    **({'supplemental_training_data': str(
        Path(__file__).resolve().parents[1] / f'MLP/stencil/data/run{RUN_NUMBER}/initial_extra_train_85.h5'
    )} if STENCIL_REPLENISHMENT_ENABLED or STENCIL_REUSED_LABELS_ENABLED else {}),
}
STENCIL_FINETUNE_PARAMS = {
    **MLP_FINETUNE_PARAMS,
    'delta_scale_multiplier': 0.1,
    'stability_policy': STENCIL_BASE_TRAINING_PARAMS['stability_policy'],
    'cavity_length_m': STENCIL_BASE_TRAINING_PARAMS['cavity_length_m'],
    'reference_checkpoint': STENCIL_BASE_TRAINING_PARAMS['reference_checkpoint'],
    **({'supplemental_training_data': STENCIL_BASE_TRAINING_PARAMS['supplemental_training_data']}
       if STENCIL_REPLENISHMENT_ENABLED or STENCIL_REUSED_LABELS_ENABLED else {}),
}
# Preserve weight 100 despite the larger initial fitting cohort.
FINETUNE_WEIGHT = 100 if STENCIL_REPLENISHMENT_ENABLED or STENCIL_REUSED_LABELS_ENABLED else None


def _active_training_settings():
    """Select settings without changing the established GNN defaults."""
    if SURROGATE_TYPE == "GNN":
        return GNN_BASE_TRAINING_PARAMS, GNN_FINETUNE_PARAMS, power_predictor.DEFAULT_MODEL_CONFIG
    if SURROGATE_TYPE == "MLP":
        if MLP_VARIANT == "stencil":
            from MLP.stencil.model import DEFAULT_MODEL_CONFIG
            if STENCIL_DROPOUT_ENABLED or STENCIL_ACQUISITION_ENABLED:
                return STENCIL_BASE_TRAINING_PARAMS, STENCIL_FINETUNE_PARAMS, {
                    **DEFAULT_MODEL_CONFIG, 'input_size': 2, 'hidden_sizes': [64, 64],
                    'feature_mode': 'rocs_v1', 'dropout_p': 0.1,
                }
            if STENCIL_WIDTH_ENABLED:
                return STENCIL_BASE_TRAINING_PARAMS, STENCIL_FINETUNE_PARAMS, {
                    **DEFAULT_MODEL_CONFIG, 'input_size': 2, 'hidden_sizes': [32, 32],
                    'feature_mode': 'rocs_v1',
                }
            return STENCIL_BASE_TRAINING_PARAMS, STENCIL_FINETUNE_PARAMS, (
                {**DEFAULT_MODEL_CONFIG, 'input_size': 4, 'feature_mode': 'rocs_log_beam_radii_v1'}
                if STENCIL_BEAM_ENABLED else DEFAULT_MODEL_CONFIG)
        if MLP_VARIANT == "pointwise":
            from MLP.model import DEFAULT_MODEL_CONFIG
            return MLP_BASE_TRAINING_PARAMS, MLP_FINETUNE_PARAMS, DEFAULT_MODEL_CONFIG
        raise ValueError(f'Unknown MLP_VARIANT {MLP_VARIANT!r}; choose "pointwise" or "stencil".')
    raise ValueError(f'Unknown SURROGATE_TYPE {SURROGATE_TYPE!r}; choose "GNN" or "MLP".')


# Derived paths are anchored to this repository, independently of the launch directory.
REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_NAME = f'run{RUN_NUMBER}'
SURROGATE_ROOT = REPO_ROOT / ("archive/GNN" if SURROGATE_TYPE == "GNN" else SURROGATE_TYPE)
if SURROGATE_TYPE == 'MLP' and MLP_VARIANT == 'stencil':
    SURROGATE_ROOT = SURROGATE_ROOT / 'stencil'
DATA_DIR = SURROGATE_ROOT / 'data' / RUN_NAME
MODEL_DIR = SURROGATE_ROOT / 'models' / RUN_NAME
FINETUNE_DATA_DIR = DATA_DIR
SUPPLEMENTAL_TRAINING_PATH = DATA_DIR / 'initial_extra_train_85.h5'
RESERVED_TEST_PATH = DATA_DIR / 'evaluation_25.h5'
RESERVED_EVALUATION_DIR = DATA_DIR / 'evaluation'
BASE_DATA_PATH = DATA_DIR / f'base_{INITIAL_GRAPH_COUNT}.h5'
# Preserve old GNN filenames; MLP checkpoints contain a different model and also
# store input scaling, detector name, and training/validation split information.
BASE_CHECKPOINT_PATH = MODEL_DIR / (
    f'base_{INITIAL_GRAPH_COUNT}_gat10_kan5.pt' if SURROGATE_TYPE == "GNN"
    else f'base_{INITIAL_GRAPH_COUNT}_stencil.pt' if MLP_VARIANT == 'stencil'
    else f'base_{INITIAL_GRAPH_COUNT}_mlp.pt'
)
CHECKPOINT_TEMPLATE = str(MODEL_DIR / (
    'stencil_predictor_finetuned_round{}'
    if SURROGATE_TYPE == 'MLP' and MLP_VARIANT == 'stencil'
    else 'power_predictor_ligoParams_finetuned_round{}'
))


def _pso_round_seeds():
    """Resolve the complete NumPy seed schedule before any run files are written."""
    if isinstance(PSO_SEED, bool) or not isinstance(PSO_SEED, int) or PSO_SEED < 0:
        raise ValueError('PSO_SEED must be a nonnegative integer.')
    if isinstance(TOTAL_ROUNDS, bool) or not isinstance(TOTAL_ROUNDS, int) or TOTAL_ROUNDS < 1:
        raise ValueError('TOTAL_ROUNDS must be a positive integer.')
    if PSO_SEED + TOTAL_ROUNDS > 2**32 - 1:
        raise ValueError('PSO_SEED + TOTAL_ROUNDS must fit NumPy\'s 32-bit seed range.')
    return [PSO_SEED + round_number for round_number in range(1, TOTAL_ROUNDS + 1)]


def _pso_metadata():
    """Keep constructor arguments separate from recorded randomness controls."""
    return {
        **PSO_SETTINGS,
        'seed': PSO_SEED,
        'round_seed_rule': 'seed + round (1-based)',
        'round_seeds': _pso_round_seeds(),
        'rng': 'numpy.random.RandomState (MT19937)',
    }


def _existing_run_artifacts(*run_dirs):
    """Return every existing artifact below the selected run directories."""
    artifacts = []
    for run_dir in run_dirs:
        if run_dir.exists() and not run_dir.is_dir():
            artifacts.append(run_dir)
        elif run_dir.is_dir():
            artifacts.extend(sorted(run_dir.rglob('*')))
    return artifacts


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _initial_data_reuse():
    """Validate an optional initial-data source before creating run outputs."""
    if SURROGATE_TYPE != 'MLP' or INITIAL_DATA_REUSE_SOURCE is None:
        return None
    source = Path(INITIAL_DATA_REUSE_SOURCE)
    source = (REPO_ROOT / source).resolve() if not source.is_absolute() else source.resolve()
    samples = source.with_name('initial_samples.csv')
    for path in (source, samples):
        if not path.is_file():
            raise FileNotFoundError(f'Initial-data reuse source is missing: {path}')

    with h5py.File(source, 'r') as handle:
        if handle.attrs.get('design_group_size') != INITIAL_GROUP_SIZE:
            raise ValueError(f'{source}: initial-data reuse requires groups of {INITIAL_GROUP_SIZE}.')
        expected_keys = {f'sim_{index}' for index in range(INITIAL_GRAPH_COUNT)}
        if set(handle) != expected_keys:
            raise ValueError(
                f'{source}: expected exactly {INITIAL_GRAPH_COUNT} consecutive sim_<number> graphs.'
            )
        if any(not isinstance(handle[key], h5py.Dataset) or handle[key].shape != ()
               for key in expected_keys):
            raise ValueError(f'{source}: expected scalar serialized graph datasets.')

    with samples.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        required = {'design_id', 'sample_type', 'h5_key', 'itm_roc_m', 'etm_roc_m'}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f'{samples}: incomplete initial-sample columns.')
        rows = list(reader)
    if len(rows) != INITIAL_GRAPH_COUNT:
        raise ValueError(f'{samples}: expected {INITIAL_GRAPH_COUNT} initial-sample rows.')
    for index, row in enumerate(rows):
        expected = (
            str(index // INITIAL_GROUP_SIZE),
            INITIAL_SAMPLE_TYPES[index % INITIAL_GROUP_SIZE], f'sim_{index}',
        )
        actual = row['design_id'], row['sample_type'], row['h5_key']
        try:
            valid_rocs = all(math.isfinite(float(row[name]))
                             for name in ('itm_roc_m', 'etm_roc_m'))
        except (TypeError, ValueError):
            valid_rocs = False
        if actual != expected or not valid_rocs:
            raise ValueError(f'{samples}: invalid five-sample design layout at row {index + 2}.')

    return source, samples, {
        'base_data_sha256': _sha256_file(source),
        'initial_samples_sha256': _sha256_file(samples),
    }


def _copy_initial_data(source, destination, expected_sha256):
    """Copy bytes into a fresh file, leaving the original experiment untouched."""
    with source.open('rb') as incoming, destination.open('xb') as outgoing:
        shutil.copyfileobj(incoming, outgoing)
    if _sha256_file(destination) != expected_sha256:
        raise RuntimeError(f'Initial-data source changed while copying: {source}')


def _stencil_search_policy():
    """Apply the prepared stencil domain to both NN and Finesse evaluations."""
    if SURROGATE_TYPE != 'MLP' or MLP_VARIANT != 'stencil':
        return {}
    params, _, _ = _active_training_settings()
    policy = validate_stability_policy(params.get('stability_policy', 'legacy'))
    if policy != 'all_five':
        return {}
    return {
        'stability_policy': params['stability_policy'],
        'cavity_length_m': params['cavity_length_m'],
    }


def _reserved_evaluation_models():
    """Name the fixed base/final comparison checkpoints before opening labels."""
    paths = {}
    numbers = ([1, 2, 3, 4, 6, 7, 8] if STENCIL_ACQUISITION_ENABLED else
               [1, 2, 3, 4, 6, 7] if STENCIL_DROPOUT_ENABLED else
               [1, 2, 3, 4, 6] if STENCIL_WIDTH_ENABLED else range(1, RUN_NUMBER + 1))
    for number in numbers:
        directory = REPO_ROOT / 'MLP/stencil/models' / f'run{number}'
        paths[f'stencil_run{number}_base'] = (
            BASE_CHECKPOINT_PATH if number == RUN_NUMBER else directory / 'base_500_stencil.pt'
        )
        paths[f'stencil_run{number}_final'] = (
            Path(CHECKPOINT_TEMPLATE.format(TOTAL_ROUNDS) + '.pt') if number == RUN_NUMBER
            else directory / 'stencil_predictor_finetuned_round40.pt'
        )
    return paths


def _replenishment_preflight(reused_data):
    """Validate planned role assignments and old comparison models before writes."""
    if STENCIL_ACQUISITION_ENABLED:
        from MLP.stencil.acquisition_run import validate_driver, validate_sources
        validate_driver(globals())
        return validate_sources(REPO_ROOT)
    if STENCIL_DROPOUT_ENABLED:
        from MLP.stencil.dropout_run import validate_driver, validate_sources
        validate_driver(globals())
        return validate_sources(REPO_ROOT)
    if STENCIL_WIDTH_ENABLED:
        from MLP.stencil.width_run import validate_driver, validate_sources
        validate_driver(globals())
        return validate_sources(REPO_ROOT)
    if STENCIL_BEAM_ENABLED:
        from MLP.stencil.beam_run import validate_sources
        return validate_sources(REPO_ROOT)
    if not STENCIL_REPLENISHMENT_ENABLED:
        return None
    from MLP.stencil.replenishment import validate_manifest

    manifest = validate_manifest(STENCIL_REPLENISHMENT_MANIFEST, verify_sources=True)
    if manifest['training_design_count'] != 17 or manifest['evaluation_design_count'] != 5:
        raise ValueError('Run4 requires exactly 17 supplemental training and five reserved evaluation designs.')
    if reused_data is None or Path(manifest['base_data_path']).resolve() != reused_data[0]:
        raise ValueError('Run4 must copy the exact original base data recorded in its manifest.')
    if FINETUNE_WEIGHT != 100:
        raise ValueError('Run4 must retain explicit newest-feedback weight 100.')
    for label, path in _reserved_evaluation_models().items():
        if not label.startswith('stencil_run4_') and not path.is_file():
            raise FileNotFoundError(f'Reserved-test comparison checkpoint is missing: {path}')
    return {
        'manifest': str(STENCIL_REPLENISHMENT_MANIFEST),
        'manifest_sha256': _sha256_file(STENCIL_REPLENISHMENT_MANIFEST),
        'sampling_seed': manifest['sampling_seed'],
        'supplemental_training_design_count': 17,
        'supplemental_training_power_labels': 85,
        'reserved_evaluation_design_count': 5,
        'reserved_evaluation_power_labels': 25,
        'test_label_generation': 'after_all_training_and_checkpoint_selection',
        'test_label_use': 'evaluation_only_never_training_replay_or_checkpoint_selection',
        'comparison_checkpoint_sha256': {
            label: _sha256_file(path) for label, path in _reserved_evaluation_models().items()
            if not label.startswith('stencil_run4_')
        },
    }


def _stencil_training_preflight(reused_data, base_params, model_config, *, include_supplemental=False):
    """Check the copied source and preprocessing reference before making outputs."""
    if not _stencil_search_policy():
        return None
    _, finetune_params, _ = _active_training_settings()
    for key in ('stability_policy', 'cavity_length_m', 'reference_checkpoint',
                'delta_scale_multiplier', 'checkpoint_selection', 'loss', 'supplemental_training_data'):
        if finetune_params.get(key) != base_params.get(key):
            raise ValueError(
                f'The prepared stencil experiment requires matching base and '
                f'fine-tuning {key} settings.'
            )
    if reused_data is None:
        raise ValueError(
            'The all-five-stable prepared experiment requires an initial-data '
            'reuse source so its split and preprocessing can be checked before startup.'
        )
    from MLP.stencil.training import preflight_stencil_training
    if STENCIL_REUSED_LABELS_ENABLED:
        base_params = {**base_params, 'supplemental_training_data': str(REPO_ROOT / 'MLP/stencil/data/run4/initial_extra_train_85.h5')}
    params = ({**base_params, 'supplemental_training_data': None}
              if STENCIL_REPLENISHMENT_ENABLED and not include_supplemental else base_params)
    preflight = preflight_stencil_training(
        dataset_path=reused_data[0], hyperparams=params,
        detector=DETECTOR, model_config=model_config, seed=INITIAL_DATA_SEED,
    )
    if STENCIL_REPLENISHMENT_ENABLED or STENCIL_REUSED_LABELS_ENABLED:
        expected_train = 80 if include_supplemental or STENCIL_REUSED_LABELS_ENABLED else 63
        if (preflight['training_group_count'] != expected_train
                or preflight['validation_group_count'] != 15
                or preflight['optimizer_updates_per_epoch'] != 13):
            raise ValueError('Stencil data preflight must preserve the planned training/validation groups and update budget.')
    return preflight


def _prepare_new_run():
    """Validate a fresh ID, prepare initial data, then train its surrogate."""
    base_params, finetune_params, model_config = _active_training_settings()
    if not isinstance(RUN_NUMBER, int) or isinstance(RUN_NUMBER, bool) or RUN_NUMBER < 1:
        raise ValueError(f'RUN_NUMBER must be a positive integer; got {RUN_NUMBER!r}.')

    conflicts = _existing_run_artifacts(DATA_DIR, MODEL_DIR)
    if conflicts:
        formatted = '\n'.join(f'  - {path.resolve()}' for path in conflicts)
        raise FileExistsError(
            f'{RUN_NAME} conflicts with an existing experiment. Choose a new '
            f'RUN_NUMBER; existing artifacts:\n{formatted}'
        )

    pso_metadata = _pso_metadata()
    reused_data = _initial_data_reuse()
    replenishment_preflight = _replenishment_preflight(reused_data)
    stencil_preflight = _stencil_training_preflight(reused_data, base_params, model_config)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if reused_data:
        source, samples, hashes = reused_data
        progress_write(f'[{RUN_NAME}] Copying {INITIAL_GRAPH_COUNT} initial graphs from {source}...')
        _copy_initial_data(source, BASE_DATA_PATH, hashes['base_data_sha256'])
        _copy_initial_data(
            samples, BASE_DATA_PATH.with_name('initial_samples.csv'),
            hashes['initial_samples_sha256'],
        )
    else:
        progress_write(
            f'[{RUN_NAME}] Generating {INITIAL_DESIGN_POINTS} optimized-LHS '
            f'designs with four perturbations each ({INITIAL_GRAPH_COUNT} graphs)...'
        )
        generate_initial_data(
            BASE_DATA_PATH,
            num_design_points=INITIAL_DESIGN_POINTS,
            itm_bounds=ITM_ROC_BOUNDS,
            etm_bounds=ETM_ROC_BOUNDS,
            seed=INITIAL_DATA_SEED,
        )
    if STENCIL_REPLENISHMENT_ENABLED:
        from MLP.stencil.replenishment import simulate_training_extension

        progress_write(f'[{RUN_NAME}] Generating 17 supplemental stable training designs (85 power labels)...')
        simulate_training_extension(STENCIL_REPLENISHMENT_MANIFEST, SUPPLEMENTAL_TRAINING_PATH)
        stencil_preflight = _stencil_training_preflight(
            reused_data, base_params, model_config, include_supplemental=True,
        )
        replenishment_preflight['supplemental_training_sha256'] = _sha256_file(SUPPLEMENTAL_TRAINING_PATH)

    if STENCIL_REUSED_LABELS_ENABLED:
        import json
        for name in ('initial_extra_train_85.h5', 'initial_extra_train_85_samples.csv'):
            source = REPO_ROOT / 'MLP/stencil/data/run4' / name
            _copy_initial_data(source, DATA_DIR / name, replenishment_preflight['source_files'][str(source)])
        with (DATA_DIR / 'experiment_manifest.json').open('x') as stream:
            json.dump(replenishment_preflight, stream, indent=2)

    write_run_metadata(
        DATA_DIR / 'metadata.json',
        repo_root=REPO_ROOT,
        settings={
            'experiment': {
                'run_number': RUN_NUMBER, 'planned_rounds': TOTAL_ROUNDS,
                'notes': RUN_NOTES,
            },
            'sampling': {
                'method': 'optimized_lhs',
                'itm_roc_bounds_m': ITM_ROC_BOUNDS,
                'etm_roc_bounds_m': ETM_ROC_BOUNDS,
                'design_points': INITIAL_DESIGN_POINTS,
                'initial_graph_count': INITIAL_GRAPH_COUNT,
                'design_group_size': INITIAL_GROUP_SIZE,
                'sample_types': INITIAL_SAMPLE_TYPES,
                'seed': INITIAL_DATA_SEED,
                'roc_perturbation_fraction': perturbation.roc_perturbation_percent,
                'initial_data_mode': 'copied' if reused_data else 'generated',
                'initial_data_reuse': reused_data[2] if reused_data else None,
            },
            'pso': pso_metadata,
            'training': {
                'base': base_params,
                'finetune': finetune_params,
                'finetune_weight': FINETUNE_WEIGHT,
                'finetune_weight_mode': 'automatic' if FINETUNE_WEIGHT is None else 'explicit',
            },
            'surrogate_type': SURROGATE_TYPE,
            'surrogate_variant': MLP_VARIANT if SURROGATE_TYPE == 'MLP' else 'graph',
            SURROGATE_TYPE.lower(): model_config,
            **({'stencil': {
                'model_config': model_config,
                'input_names': (['ITM_Rc', 'ETM_Rc', 'log_w_ITM_over_1m', 'log_w_ETM_over_1m']
                                if STENCIL_BEAM_ENABLED else ['ITM_Rc', 'ETM_Rc']),
                'output_names': ['nominal_log1p_power', 'ITM_odd_w', 'ITM_even_w',
                                 'ETM_odd_w', 'ETM_even_w'],
                'response_units': 'W',
                'dtype': 'float64',
                'beam_policy': 'nominal cavity q held fixed for all four partners',
                'batch_size_unit': 'simulation rows (whole-design batches)',
                'stability_policy': base_params.get('stability_policy', 'legacy'),
                'cavity_length_m': base_params.get('cavity_length_m', 3994.47),
                'stability_convention': STABILITY_CONVENTION,
                'stability_boundary_policy': STABILITY_BOUNDARY_POLICY,
                'eligibility_preflight': stencil_preflight,
                **({'feature_cache_directory': str(DATA_DIR / 'features'),
                    'feature_cache_provenance': 'Immutable NPZ/JSON hashes are recorded in each checkpoint training_metadata.feature_cache_records.'}
                   if STENCIL_BEAM_ENABLED else {}),
                **({'replenishment': replenishment_preflight} if replenishment_preflight else {}),
                **({'uncertainty': STENCIL_MC_SETTINGS} if STENCIL_DROPOUT_ENABLED else {}),
                **({'acquisition': STENCIL_ACQUISITION_SETTINGS} if STENCIL_ACQUISITION_ENABLED else {}),
            }} if SURROGATE_TYPE == 'MLP' and MLP_VARIANT == 'stencil' else {}),
            'objective': {
                'detector': DETECTOR,
                'evaluation_mode': PSOoptimizer.EVALUATION_MODE,
                'cost_mode': calc.COST_MODE,
                'power_weight': calc.FULL_POWER_WEIGHT,
                'perturbation_weight': calc.FULL_PERTURBATION_WEIGHT,
                'roc_perturbation_fraction': perturbation.roc_perturbation_percent,
                **_stencil_search_policy(),
            },
        },
        paths={
            'data_directory': DATA_DIR,
            'model_directory': MODEL_DIR,
            'base_data': BASE_DATA_PATH,
            'initial_samples': BASE_DATA_PATH.with_name('initial_samples.csv'),
            'base_checkpoint': BASE_CHECKPOINT_PATH,
            'round_data_template': FINETUNE_DATA_DIR / 'round{}.h5',
            'finetune_checkpoint_template': CHECKPOINT_TEMPLATE + '.pt',
            'final_result': DATA_DIR / 'final_result.pkl',
            **({'online_uncertainty_directory': DATA_DIR / 'uncertainty',
                'uncertainty_diagnostics_directory': DATA_DIR / 'uncertainty_diagnostics'}
               if STENCIL_DROPOUT_ENABLED else {}),
            **({'acquisition_directory': DATA_DIR / 'acquisition',
                'acquisition_state': DATA_DIR / 'acquisition_state.json'}
               if STENCIL_ACQUISITION_ENABLED else {}),
            **({
                'replenishment_manifest': STENCIL_REPLENISHMENT_MANIFEST,
                'supplemental_training_data': SUPPLEMENTAL_TRAINING_PATH,
                'reserved_evaluation_data': RESERVED_TEST_PATH,
                'reserved_evaluation_directory': RESERVED_EVALUATION_DIR,
            } if STENCIL_REPLENISHMENT_ENABLED or STENCIL_REUSED_LABELS_ENABLED else {}),
            **({
                'initial_data_source': reused_data[0],
                'initial_samples_source': reused_data[1],
            } if reused_data else {}),
        },
    )

    if STENCIL_ACQUISITION_ENABLED:
        from MLP.stencil.acquisition_run import prepare_base_checkpoint
        progress_write(f'[{RUN_NAME}] Initializing exact run7 base weights and frozen preprocessing...')
        prepare_base_checkpoint(
            REPO_ROOT / 'MLP/stencil/models/run7/base_500_stencil.pt',
            BASE_CHECKPOINT_PATH, DATA_DIR,
        )
        return
    label = f'{SURROGATE_TYPE}/{MLP_VARIANT}' if SURROGATE_TYPE == 'MLP' else SURROGATE_TYPE
    progress_write(f'[{RUN_NAME}] Training base {label} checkpoint...')
    if SURROGATE_TYPE == "MLP":
        if MLP_VARIANT == 'stencil':
            from MLP.stencil.training import train_base_power_predictor as train_base_mlp
        else:
            from MLP.training import train_base_power_predictor as train_base_mlp
        train_base_mlp(
            dataset_path=BASE_DATA_PATH,
            checkpoint_path=BASE_CHECKPOINT_PATH,
            hyperparams=base_params,
            detector=DETECTOR,
            model_config=model_config,
            seed=INITIAL_DATA_SEED,
        )
    else:
        train_base_power_predictor(
            dataset_path=BASE_DATA_PATH,
            checkpoint_path=BASE_CHECKPOINT_PATH,
            hyperparams=base_params,
        )


def _full_acquisition_loop(loop_num, port, model_path, finetune_data_path, search_state):
    """Select by acquisition, then obtain exactly one Finesse reference design."""
    import torch
    from MLP.stencil.acquisition import StencilAcquisition
    from MLP.stencil.acquisition_run import kappa_for_round
    from MLP.stencil.predictor import StencilPowerPredictor
    from MLP.stencil.uncertainty import json_value

    if search_state is None:
        raise ValueError('Run8 requires its persisted training/feedback search state.')
    if not isinstance(loop_num, int) or isinstance(loop_num, bool) or not 1 <= loop_num <= TOTAL_ROUNDS:
        raise ValueError('PSO round must be an integer between 1 and TOTAL_ROUNDS.')
    if (DATA_DIR / 'acquisition' / f'round{loop_num}.json').exists():
        raise FileExistsError(f'Run8 acquisition round {loop_num} already exists.')
    checkpoint_hash = _sha256_file(model_path)
    with torch.random.fork_rng(devices=[]):
        predictor = StencilPowerPredictor(model_path, device='cpu')
        payload = torch.load(model_path, map_location='cpu', weights_only=True)
    if payload['training_metadata']['current_round'] != loop_num - 1:
        raise ValueError('Run8 acquisition must use the preceding round checkpoint.')
    if predictor.detector != port:
        raise ValueError('Run8 checkpoint detector differs from the requested objective.')
    lower, upper = search_state.bounds()
    incumbent_before = search_state.incumbent
    objective = StencilAcquisition(
        predictor, gnn_base_kat, kappa=kappa_for_round(loop_num),
        lower=lower, upper=upper, seed=STENCIL_ACQUISITION_SETTINGS['seed'] + loop_num,
        n_samples=STENCIL_ACQUISITION_SETTINGS['samples'], is_duplicate=search_state.is_duplicate,
    )
    seed = _pso_round_seeds()[loop_num - 1]
    previous_rng_state, prior_threads = np.random.get_state(), torch.get_num_threads()
    try:
        torch.set_num_threads(min(prior_threads, 4))
        np.random.seed(seed)
        progress_write(f'[{RUN_NAME}] Acquisition round {loop_num}: kappa={objective.kappa:g}, PSO seed {seed}')
        pso = SteppablePSO(func=objective, n_dim=2, lb=lower, ub=upper, **PSO_SETTINGS)
        pso.update_pbest()
        pso.update_gbest()
        with tqdm(range(PSO_SETTINGS['max_iter']), desc=f'Acquisition round {loop_num}',
                  position=1, leave=False) as iterations:
            for _ in iterations:
                pso.step()
    finally:
        np.random.set_state(previous_rng_state)
        torch.set_num_threads(prior_threads)
    score = float(np.asarray(pso.gbest_y).item())
    if not np.isfinite(score):
        raise RuntimeError('Run8 found no finite acquisition candidate; no Finesse feedback was started.')
    captured = objective.verified_record(pso.gbest_x, score)
    if _sha256_file(model_path) != checkpoint_hash:
        raise RuntimeError('Run8 checkpoint changed during acquisition search; Finesse was not started.')
    reference = objective.save_selected(
        DATA_DIR / 'acquisition' / f'round{loop_num}_selected', pso.gbest_x, score,
        metadata={'selection_round': loop_num, 'checkpoint_round': loop_num - 1,
                  'checkpoint': str(model_path), 'checkpoint_sha256': checkpoint_hash,
                  'local_bounds': {'lower': lower, 'upper': upper},
                  'incumbent_before': incumbent_before, 'pso_seed': seed},
    )
    finesse_recorder = PowerEvaluationRecorder()
    finesse_objective = main_wrapper_PSO(
        base_kat, port, model_path=None, finetune_data_path=finetune_data_path,
        evaluation_recorder=finesse_recorder, **_stencil_search_policy(),
    )
    finesse_cost = finesse_objective(pso.gbest_x)
    finesse_record = finesse_recorder.verified_record(pso.gbest_x, finesse_cost)
    search_state.update_finesse(pso.gbest_x, float(finesse_cost), round_number=loop_num)
    details = {key: value for key, value in captured.items() if key not in ('samples', 'power_record')}
    details.update({
        'round': loop_num, 'checkpoint_round': loop_num - 1,
        'checkpoint': str(model_path), 'checkpoint_sha256': checkpoint_hash,
        'local_bounds': {'lower': lower, 'upper': upper}, 'pso_seed': seed,
        'incumbent_before': incumbent_before, 'incumbent_after': search_state.incumbent,
        'finesse_reference_cost': float(finesse_cost),
        'best_finesse_reference_cost': search_state.incumbent['finesse_reference_cost'],
        'selected_uncertainty': reference,
        'powers_finesse': finesse_record['powers'],
    })
    surrogate_record = {**captured['power_record'], 'uncertainty': reference,
                        'acquisition': json_value(details)}
    progress_write(f'[{RUN_NAME}] NN physical cost={captured["nn_predicted_cost"]:.8g}, '
                   f'acquisition={score:.8g}, Finesse reference cost={finesse_cost:.8g}')
    return pso.gbest_x, captured['nn_predicted_cost'], finesse_cost, surrogate_record, finesse_record


def _full_gnn_loop(
    loop_num, port, start_ITM_Roc, end_ITM_Roc, start_ETM_Roc, end_ETM_Roc,
    model_path=None, finetune_data_path=None, search_state=None,
):
    """Run one search/feedback round with either model (legacy function name)."""
    if STENCIL_ACQUISITION_ENABLED:
        return _full_acquisition_loop(loop_num, port, model_path, finetune_data_path, search_state)
    round_seeds = _pso_round_seeds()
    if isinstance(loop_num, bool) or not isinstance(loop_num, int) or not 1 <= loop_num <= TOTAL_ROUNDS:
        raise ValueError('PSO round must be an integer between 1 and TOTAL_ROUNDS.')
    round_seed = round_seeds[loop_num - 1]
    finesse_recorder = PowerEvaluationRecorder()
    surrogate_recorder = PowerEvaluationRecorder()
    cost_fn_finesse = main_wrapper_PSO(
        base_kat, port, model_path=None, finetune_data_path=finetune_data_path,
        evaluation_recorder=finesse_recorder,
        **_stencil_search_policy(),
    )
    cost_fn_surrogate = main_wrapper_PSO(
        gnn_base_kat, port, model_path=model_path, evaluation_recorder=surrogate_recorder,
        surrogate_type=SURROGATE_TYPE,
        **({'surrogate_variant': 'stencil'}
           if SURROGATE_TYPE == 'MLP' and MLP_VARIANT == 'stencil' else {}),
        **_stencil_search_policy(),
    )

    progress_write(f'[{RUN_NAME}] PSO round {loop_num}: NumPy seed {round_seed}')
    # scikit-opt draws initial positions, velocities, and per-step coefficients
    # from NumPy's global RNG. Isolate this entire search from unrelated draws;
    # changing the surrogate can change paths while keeping the draws matched.
    previous_rng_state = np.random.get_state()
    try:
        np.random.seed(round_seed)
        pso = SteppablePSO(
            func=cost_fn_surrogate,
            n_dim=2,
            lb=[start_ITM_Roc, start_ETM_Roc],
            ub=[end_ITM_Roc, end_ETM_Roc],
            **PSO_SETTINGS,
        )

        # sko.PSO evaluates its initial swarm in __init__, but does not copy those
        # results into pbest/gbest. Preserve good initial candidates before moving
        # the particles on the first explicit step.
        pso.update_pbest()
        pso.update_gbest()

        with tqdm(
            range(PSO_SETTINGS['max_iter']), desc=f'PSO round {loop_num}',
            position=1, leave=False,
        ) as iterations:
            for _ in iterations:
                pso.step()
    finally:
        np.random.set_state(previous_rng_state)

    if not np.isfinite(float(np.asarray(pso.gbest_y).item())):
        raise RuntimeError(
            f'PSO round {loop_num} found no finite-cost candidate; no Finesse '
            'feedback evaluation was started. Check the stability domain and predictions.'
        )
    progress_write(f'Best parameters found: {pso.gbest_x}')

    # Fail before running Finesse if no valid surrogate optimum was found. Verification
    # uses only captured numbers, never a second prediction at the winning point.
    surrogate_record = surrogate_recorder.verified_record(pso.gbest_x, pso.gbest_y)
    if STENCIL_DROPOUT_ENABLED:
        from MLP.stencil.dropout_run import record_selected_uncertainty
        uncertainty_record = record_selected_uncertainty(
            model_path, pso.gbest_x, surrogate_record, DATA_DIR / 'uncertainty', loop_num,
        )
        surrogate_record = {**surrogate_record, 'uncertainty': uncertainty_record}
    finesse_cost = cost_fn_finesse(pso.gbest_x)
    finesse_record = finesse_recorder.verified_record(pso.gbest_x, finesse_cost)

    return pso.gbest_x, pso.gbest_y, finesse_cost, surrogate_record, finesse_record


def main():
    _prepare_new_run()
    search_state = None
    if STENCIL_ACQUISITION_ENABLED:
        from MLP.stencil.acquisition_run import LocalSearchState
        search_state = LocalSearchState.from_initial_data(DATA_DIR, BASE_CHECKPOINT_PATH)
        search_state.save(DATA_DIR / 'acquisition' / 'initial_state.json')
    _, finetune_params, _ = _active_training_settings()
    if SURROGATE_TYPE == "MLP":
        if MLP_VARIANT == 'stencil':
            from MLP.stencil.finetune import run_finetune as finetune_surrogate
        else:
            from MLP.finetune import run_finetune as finetune_surrogate
    else:
        finetune_surrogate = run_finetune

    start_ITM_Roc, end_ITM_Roc = ITM_ROC_BOUNDS
    start_ETM_Roc, end_ETM_Roc = ETM_ROC_BOUNDS

    port = DETECTOR

    data = []
    costs_surrogate = []
    costs_finesse = []
    evaluations_surrogate = []
    evaluations_finesse = []

    # Round 1 has no prior fine-tuned checkpoint yet, so start from the same base
    # checkpoint run_finetune itself would fall back to for round 1.
    model_path = BASE_CHECKPOINT_PATH

    with tqdm(
        range(1, TOTAL_ROUNDS + 1), desc=f'{RUN_NAME} feedback rounds',
        position=0, leave=True,
    ) as rounds:
        for loop_num in rounds:
            finetune_data_path = FINETUNE_DATA_DIR / f"round{loop_num}.h5"
            datum, cost_surrogate, cost_finesse, surrogate_record, finesse_record = _full_gnn_loop(
                loop_num, port, start_ITM_Roc, end_ITM_Roc, start_ETM_Roc, end_ETM_Roc,
                model_path=model_path, finetune_data_path=finetune_data_path,
                **({'search_state': search_state} if STENCIL_ACQUISITION_ENABLED else {}),
            )
            save_path = finetune_surrogate(
                data_dir=DATA_DIR,
                base_checkpoint_path=BASE_CHECKPOINT_PATH,
                checkpoint_template=CHECKPOINT_TEMPLATE, current_round=loop_num,
                finetune_weight=FINETUNE_WEIGHT, hyperparams=finetune_params,
            )
            # Next iteration's PSO search uses the checkpoint just produced by fine-tuning,
            # so the model actually improves across loop iterations instead of every
            # iteration searching against the same static starting model.
            model_path = Path(save_path + '.pt')
            if not model_path.is_file():
                raise RuntimeError(f'Fine-tuning did not produce checkpoint: {model_path.resolve()}')
            if STENCIL_ACQUISITION_ENABLED:
                import json
                acquisition = {**surrogate_record['acquisition'],
                    'finetuned_checkpoint': str(model_path),
                    'finetuned_checkpoint_sha256': _sha256_file(model_path)}
                surrogate_record['acquisition'] = acquisition
                with (DATA_DIR / 'acquisition' / f'round{loop_num}.json').open('x') as stream:
                    json.dump(acquisition, stream, indent=2, allow_nan=False)
                    stream.write('\n')
                search_state.save(DATA_DIR / 'acquisition' / f'state_round{loop_num}.json')
            data.append(datum)
            costs_surrogate.append(cost_surrogate)
            costs_finesse.append(cost_finesse)
            evaluations_surrogate.append(surrogate_record)
            evaluations_finesse.append(finesse_record)

    # All lists are aligned by round. Named power entries avoid ambiguous column
    # ordering; full records retain checkpoint and settings for cost reconstruction.
    result = {
        'data': data,
        'costs_surrogate': costs_surrogate,
        'costs_finesse': costs_finesse,
        'powers_surrogate': [record['powers'] for record in evaluations_surrogate],
        'powers_finesse': [record['powers'] for record in evaluations_finesse],
        'evaluations_surrogate': evaluations_surrogate,
        'evaluations_finesse': evaluations_finesse,
    }
    if STENCIL_ACQUISITION_ENABLED:
        result['acquisitions'] = [record['acquisition'] for record in evaluations_surrogate]
        result['best_finesse_reference_design'] = search_state.incumbent
        search_state.save(DATA_DIR / 'acquisition_state.json')
    if SURROGATE_TYPE == 'MLP' and MLP_VARIANT == 'stencil':
        result.update(surrogate_type='MLP', surrogate_variant='stencil')

    # Generic keys make comparisons easy; model-specific aliases preserve existing
    # GNN notebooks and label MLP predictions honestly when that model is selected.
    suffix = SURROGATE_TYPE.lower()
    for field in ('costs', 'powers', 'evaluations'):
        result[f'{field}_{suffix}'] = result[f'{field}_surrogate']
        if SURROGATE_TYPE == 'MLP' and MLP_VARIANT == 'stencil':
            result[f'{field}_stencil'] = result[f'{field}_surrogate']
    return result


def _finish_reserved_evaluation():
    """Open reserved labels only after saving the completed optimization run."""
    if not (STENCIL_REPLENISHMENT_ENABLED or STENCIL_REUSED_LABELS_ENABLED):
        return None
    import json
    from MLP.stencil.replenishment import simulate_reserved_test, validate_manifest
    from MLP.stencil.evaluation import evaluate_reserved_test

    if not (DATA_DIR / 'final_result.pkl').is_file():
        raise RuntimeError('Save the completed final_result.pkl before opening reserved evaluation labels.')
    validate_manifest(STENCIL_REPLENISHMENT_MANIFEST, verify_sources=True)
    paths = _reserved_evaluation_models()
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f'Reserved evaluation requires all selected comparison checkpoints: {path}')
    snapshot = json.loads((DATA_DIR / 'metadata.json').read_text())
    expected = snapshot['settings']['stencil']['replenishment']['comparison_checkpoint_sha256']
    if any(_sha256_file(paths[label]) != digest for label, digest in expected.items()):
        raise RuntimeError('A historical comparison checkpoint changed during the run; reserved labels remain unopened.')
    action = 'Reusing run4\'s five evaluation designs' if STENCIL_REUSED_LABELS_ENABLED else 'Generating five reserved evaluation designs'
    progress_write(f'[{RUN_NAME}] Training finished. {action} (25 power labels)...')
    if STENCIL_REUSED_LABELS_ENABLED:
        if STENCIL_ACQUISITION_ENABLED:
            from MLP.stencil.acquisition_run import validate_sources
        elif STENCIL_DROPOUT_ENABLED:
            from MLP.stencil.dropout_run import validate_sources
        elif STENCIL_WIDTH_ENABLED:
            from MLP.stencil.width_run import validate_sources
        else:
            from MLP.stencil.beam_run import validate_sources
        source_plan = validate_sources(REPO_ROOT)
        for name in ('evaluation_25.h5', 'evaluation_25_samples.csv'):
            source = REPO_ROOT / 'MLP/stencil/data/run4' / name
            _copy_initial_data(source, DATA_DIR / name, source_plan['source_files'][str(source)])
    else:
        simulate_reserved_test(STENCIL_REPLENISHMENT_MANIFEST, RESERVED_TEST_PATH)
    return evaluate_reserved_test(
        RESERVED_TEST_PATH, paths, RESERVED_EVALUATION_DIR,
        manifest_path=STENCIL_REPLENISHMENT_MANIFEST,
    )


def _finish_uncertainty_diagnostics():
    if STENCIL_ACQUISITION_ENABLED:
        from analysis.surrogate_diagnostics.build_stencil_run8_report import run_report
        return run_report(DATA_DIR)
    if STENCIL_DROPOUT_ENABLED:
        from MLP.stencil.dropout_diagnostics import run_diagnostics
        return run_diagnostics(DATA_DIR)
    return None


if __name__ == '__main__':
    result = main()
    with open(DATA_DIR / 'final_result.pkl', 'xb') as f:
        pickle.dump(result, f)
    _finish_reserved_evaluation()
    _finish_uncertainty_diagnostics()
