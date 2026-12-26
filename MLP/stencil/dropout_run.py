"""Run7 contracts and original-online MC dropout uncertainty records."""

import json
from pathlib import Path

import numpy as np
import torch

from .beam_run import validate_label_sources
from .evaluation import objective_costs
from .features import ROC_MODE, sha256
from .model import DEFAULT_MODEL_CONFIG
from .uncertainty import save_uncertainty
from .width_run import BASE_TRAINING, FINETUNE_TRAINING, RUN_CONTROLS
from .width_run import validate_driver as validate_reuse_driver


MODEL_CONFIG = {**DEFAULT_MODEL_CONFIG, 'input_size': 2, 'hidden_sizes': [64, 64],
                'feature_mode': ROC_MODE, 'dropout_p': 0.1}
MC_SETTINGS = {
    'method': 'mc_dropout', 'online_samples': 64, 'diagnostic_samples': 256,
    'seed': 271828, 'online_seed_rule': 'seed + selection_round',
    'diagnostic_seed_rule': 'seed + 10000 + stage_index * 100 + cohort_index',
    'interval_quantile_levels': [0.025, 0.975],
    'pso_prediction_mode': 'deterministic_dropout_off',
    'std_definition': 'sample_standard_deviation_ddof_1_not_standard_error',
}


def build_plan(repo_root):
    root = Path(repo_root)
    provenance = validate_label_sources(root)
    reference = root / 'MLP/stencil/models/run2/base_500_stencil.pt'
    provenance['source_files'][str(reference.resolve())] = sha256(reference)
    for stage, name in [('base', 'base_500_stencil.pt'), ('final', 'stencil_predictor_finetuned_round40.pt')]:
        provenance['comparison_checkpoint_sha256'][f'stencil_run6_{stage}'] = sha256(root / 'MLP/stencil/models/run6' / name)
    grid = root / 'archive/GNN/data/subspace/full_cost_map_finesse_p_ITM_p2_i_50x50.npz'
    return {
        'schema_version': 1, 'experiment': 'stencil_run7_mc_dropout',
        'primary_baseline': 'stencil_run4', 'feature_mode': ROC_MODE,
        'model_config': MODEL_CONFIG, 'trainable_parameters': 4677,
        'base_training': BASE_TRAINING, 'finetune_training': FINETUNE_TRAINING,
        'run_controls': {key: list(value) if isinstance(value, tuple) else value for key, value in RUN_CONTROLS.items()},
        'uncertainty': MC_SETTINGS, 'reference_checkpoint': str(reference.resolve()),
        'effective_delta_scale_w': 0.892519708813148, 'planned_total_optimizer_updates': 25940,
        'diagnostic_grid': {'path': str(grid.resolve()), 'sha256': sha256(grid), 'true_labels': 'total_cost_only'},
        **provenance,
    }


def validate_sources(repo_root):
    root = Path(repo_root)
    prepared = json.loads((root / 'MLP/stencil/experiments/run7/manifest.json').read_text())
    if prepared != build_plan(root):
        raise ValueError('Run7 sources or controls differ from the prepared manifest.')
    return prepared


def validate_driver(driver):
    validate_reuse_driver(driver, run_number=7, model_config=MODEL_CONFIG)
    if driver['STENCIL_WIDTH_ENABLED'] or driver['STENCIL_MC_SETTINGS'] != MC_SETTINGS:
        raise ValueError('Run7 uncertainty settings differ from the prepared plan.')


def record_selected_uncertainty(model_path, params, original_record, output, selection_round):
    """Capture uncertainty before Finesse labels or a new weight update exist."""
    from .predictor import StencilPowerPredictor
    from utils.finesse_base import gnn_base_kat

    if isinstance(selection_round, bool) or not isinstance(selection_round, int) or not 1 <= selection_round <= 40:
        raise ValueError('selection_round must be an integer in [1,40].')
    model_path = Path(model_path)
    # Constructing a checkpoint model also draws initialization values. Isolate
    # that load as well as MC inference from all subsequent training randomness.
    with torch.random.fork_rng(devices=[]):
        predictor = StencilPowerPredictor(model_path, device='cpu')
        if predictor.model.config.get('dropout_p') != 0.1 or predictor.model.config['hidden_sizes'] != [64, 64]:
            raise ValueError('Run7 online uncertainty requires its trained 64-by-64 dropout checkpoint.')
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
        checkpoint_round = checkpoint['training_metadata']['current_round']
        if checkpoint_round != selection_round - 1:
            raise ValueError('Online uncertainty must use the checkpoint that selected this design.')
        result = predictor.predict_stencil_uncertainty_batch(
            np.asarray(params).reshape(1, 2), gnn_base_kat,
            n_samples=MC_SETTINGS['online_samples'], seed=MC_SETTINGS['seed'] + selection_round,
        )
    expected = np.asarray([original_record['powers'][name] for name in
                           ('nominal', 'ITM_plus', 'ITM_minus', 'ETM_plus', 'ETM_minus')])
    if not np.allclose(result.deterministic_powers[0], expected, rtol=1e-10, atol=1e-9):
        raise ValueError('Uncertainty checkpoint does not reconstruct the recorded deterministic PSO powers.')
    cost = objective_costs(result.deterministic_powers, abs(result.nominal_rocs) * predictor.perturbation_fraction)[0]
    if not np.isclose(cost, original_record['cost'], rtol=1e-10, atol=1e-12):
        raise ValueError('Uncertainty checkpoint does not reconstruct the recorded PSO cost.')
    return save_uncertainty(Path(output) / f'round{selection_round}', result, metadata={
        'evaluation_role': 'original_online_before_finesse_and_feedback_update',
        'selection_round': selection_round, 'checkpoint_round': checkpoint_round,
        'checkpoint': str(model_path.resolve()), 'checkpoint_sha256': sha256(model_path),
        'model_config': predictor.model.config, 'sampling_device': 'cpu',
        'deterministic_pso_cost': float(original_record['cost']),
        'deterministic_powers_reconstruct_original_record': True,
    })
