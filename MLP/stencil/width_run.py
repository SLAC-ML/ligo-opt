"""Frozen two-ROC, 32-by-32 experiment controls and completed-label reuse."""

import json
from pathlib import Path

from .beam_run import validate_label_sources
from .features import ROC_MODE, sha256
from .model import DEFAULT_MODEL_CONFIG


MODEL_CONFIG = {**DEFAULT_MODEL_CONFIG, 'input_size': 2,
                'hidden_sizes': [32, 32], 'feature_mode': ROC_MODE}
LOSS_CONFIG = {
    'mode': 'center_focused', 'supervision': 'nominal_delta',
    'delta_weight': 10.0, 'delta_scale_floor_w': 1.0,
    'center_power': 282.09, 'center_width': 0.01,
    'center_error_scale': 0.001, 'center_weight': 10.0,
}
COMMON_TRAINING = {
    'loss': LOSS_CONFIG, 'checkpoint_selection': 'nominal_delta_loss',
    'batch_size': 32, 'weight_decay': 1e-4, 'save_loss_interval': 5,
    'delta_scale_multiplier': 0.1, 'stability_policy': 'all_five',
    'cavity_length_m': 3994.47,
}
BASE_TRAINING = {**COMMON_TRAINING, 'n_epochs': 1000,
                 'learning_rate': 1e-3, 'print_interval': 10}
FINETUNE_TRAINING = {**COMMON_TRAINING, 'n_epochs': 20,
                     'learning_rate': 1e-4, 'print_interval': 5}
RUN_CONTROLS = {
    'INITIAL_DATA_SEED': 9302, 'PSO_SEED': 1729, 'TOTAL_ROUNDS': 40,
    'INITIAL_DESIGN_POINTS': 100, 'FINETUNE_WEIGHT': 100,
    'ITM_ROC_BOUNDS': (-4134, -1434), 'ETM_ROC_BOUNDS': (1745, 4245),
    'DETECTOR': 'p_ITM_p2_i',
    'PSO_SETTINGS': {'pop': 20, 'max_iter': 100, 'w': 0.9,
                     'c1': 2.0, 'c2': 0.4, 'verbose': True},
}


def build_plan(repo_root):
    """Resolve provenance for preparation; validation never rewrites the plan."""
    root = Path(repo_root)
    provenance = validate_label_sources(root)
    reference = root / 'MLP/stencil/models/run2/base_500_stencil.pt'
    provenance['source_files'][str(reference.resolve())] = sha256(reference)
    return {
        'schema_version': 1, 'experiment': 'stencil_run6_two_rocs_width32',
        'primary_baseline': 'stencil_run4', 'feature_mode': ROC_MODE,
        'model_config': MODEL_CONFIG, 'trainable_parameters': 1317,
        'base_training': BASE_TRAINING, 'finetune_training': FINETUNE_TRAINING,
        'run_controls': {key: list(value) if isinstance(value, tuple) else value
                         for key, value in RUN_CONTROLS.items()},
        'reference_checkpoint': str(reference.resolve()),
        'effective_delta_scale_w': 0.892519708813148,
        'planned_total_optimizer_updates': 25940,
        **provenance,
    }


def validate_sources(repo_root):
    root = Path(repo_root)
    path = root / 'MLP/stencil/experiments/run6/manifest.json'
    prepared = json.loads(path.read_text())
    actual = build_plan(root)
    if prepared != actual:
        raise ValueError('Run6 sources or controls differ from the prepared manifest.')
    return prepared


def validate_driver(driver, *, run_number=6, model_config=None):
    """Reject accidental changes before creating any production output."""
    label = f'Run{run_number}'
    if (driver['SURROGATE_TYPE'], driver['MLP_VARIANT'], driver['RUN_NUMBER']) != ('MLP', 'stencil', run_number):
        raise ValueError(f'Driver must select the prepared stencil run{run_number}.')
    enabled = driver['STENCIL_WIDTH_ENABLED'] if run_number == 6 else driver['STENCIL_DROPOUT_ENABLED']
    if (not enabled or driver['STENCIL_BEAM_ENABLED']
            or driver['STENCIL_REPLENISHMENT_ENABLED']):
        raise ValueError(f'{label} must use the two-ROC reuse workflow.')
    base, finetune, config = driver['_active_training_settings']()
    if config != (MODEL_CONFIG if model_config is None else model_config):
        raise ValueError(f'{label} requires the prepared two-input model configuration.')
    root = Path(driver['REPO_ROOT'])
    extra = str(driver['SUPPLEMENTAL_TRAINING_PATH'])
    reference = str(root / 'MLP/stencil/models/run2/base_500_stencil.pt')
    for name, actual, expected in [('base', base, BASE_TRAINING),
                                    ('finetune', finetune, FINETUNE_TRAINING)]:
        expected = {**expected, 'reference_checkpoint': reference,
                    'supplemental_training_data': extra}
        if actual != expected:
            raise ValueError(f'{label} {name} training controls differ from the prepared plan.')
    for key, expected in RUN_CONTROLS.items():
        if driver[key] != expected:
            raise ValueError(f'{label} control changed: {key}.')
    if driver['INITIAL_DATA_REUSE_SOURCE'] != 'MLP/stencil/data/run4/base_500.h5':
        raise ValueError(f'{label} must reuse the exact run4 base dataset.')
    if driver['STENCIL_REPLENISHMENT_MANIFEST'] != root / 'MLP/stencil/experiments/run4/manifest.json':
        raise ValueError(f'{label} must retain run4 supplemental design roles.')
    if driver['perturbation'].roc_perturbation_percent != 0.0033:
        raise ValueError(f'{label} perturbation fraction changed.')
    if driver['PSOoptimizer'].EVALUATION_MODE != 'perturbed':
        raise ValueError(f'{label} must retain perturbed evaluation mode.')
    if (driver['calc'].COST_MODE != 'full'
            or driver['calc'].FULL_POWER_WEIGHT != 0.5
            or driver['calc'].FULL_PERTURBATION_WEIGHT != 0.5):
        raise ValueError(f'{label} must retain the full objective with equal weights.')
