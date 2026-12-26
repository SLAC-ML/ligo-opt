"""Check the real run6 launch with temporary copies and mocked fitting.

Never starts experiment training, PSO, or Finesse power simulations.
"""

import argparse
import json
from pathlib import Path
import runpy
import tempfile
from unittest.mock import patch

import torch

from .features import ROC_MODE, sha256
from .model import build_stencil_predictor
from .width_run import validate_driver, validate_sources


def run_preflight(*, run_number=6, inspect_extra=None):
    if run_number == 7:
        from .dropout_run import validate_driver, validate_sources
    else:
        from .width_run import validate_driver, validate_sources
    root = Path(__file__).resolve().parents[2]
    loaded = runpy.run_path(str(root / 'archive/run.py'), run_name='width_preflight_only')
    driver = loaded['_prepare_new_run'].__globals__
    validate_driver(driver)
    production = (driver['DATA_DIR'], driver['MODEL_DIR'])
    if any(path.exists() for path in production):
        raise FileExistsError(f'Run{run_number} production output locations must be unused before launch.')
    plan = validate_sources(root)
    tracked = dict(plan['source_files'])
    for label, path in driver['_reserved_evaluation_models']().items():
        if not label.startswith(f'stencil_run{run_number}_'):
            tracked[str(path)] = sha256(path)
    captured = {}
    base, finetune, config = driver['_active_training_settings']()
    parameter_count = 4677 if run_number == 7 else 1317
    baseline = torch.load(root / 'MLP/stencil/models/run4/base_500_stencil.pt',
                          map_location='cpu', weights_only=True)['training_metadata']

    def inspect_fit(model, train, weights, validation, checkpoint, detector, settings, metadata, **kwargs):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9302)
            fresh = build_stencil_predictor(config)
        for name, value in fresh.state_dict().items():
            if name not in ('input_mean', 'input_scale'):
                torch.testing.assert_close(model.state_dict()[name].cpu(), value, rtol=0, atol=0)
        if model.feature_mode != ROC_MODE or train['x'].shape != (80, 2) or validation['x'].shape != (15, 2):
            raise ValueError('Run6 must fit 80 two-ROC designs and select on 15 designs.')
        if sum(p.numel() for p in model.parameters()) != parameter_count:
            raise ValueError('Prepared parameter count changed.')
        if any(p.dtype != torch.float64 for p in model.parameters()):
            raise ValueError('Run6 must retain float64 arithmetic.')
        torch.testing.assert_close(weights, torch.ones(80, dtype=torch.float64), rtol=0, atol=0)
        reference = torch.load(settings['reference_checkpoint'], map_location='cpu', weights_only=True)
        for name in ('input_mean', 'input_scale'):
            torch.testing.assert_close(model.state_dict()[name].cpu(), reference['state_dict'][name], rtol=0, atol=0)
        for name in ('train_indices', 'validation_indices', 'eligible_train_group_indices',
                     'eligible_validation_group_indices',
                     'supplemental_training_nominal_rocs', 'base_data_sha256',
                     'supplemental_training_sha256', 'supplemental_manifest_sha256'):
            if metadata[name] != baseline[name]:
                raise ValueError(f'Run6 cohort/provenance differs from run4: {name}.')
        # Dataset IDs include their copied file path; design order is invariant.
        current_ids = [value.rsplit(':', 1)[1] for value in metadata['supplemental_training_group_ids']]
        baseline_ids = [value.rsplit(':', 1)[1] for value in baseline['supplemental_training_group_ids']]
        if current_ids != baseline_ids:
            raise ValueError('Run6 supplemental design order differs from run4.')
        if kwargs['delta_scale_w'] != plan['effective_delta_scale_w'] or kwargs['reference_row_count'] != 400:
            raise ValueError('Run6 frozen response scale or update budget changed.')
        captured.update(
            fresh_seeded_weights_verified=True, exact_run4_split_and_roles_verified=True,
            train_shape=list(train['x'].shape), validation_shape=list(validation['x'].shape),
            trainable_parameters=parameter_count, input_mean=model.input_mean.tolist(),
            input_scale=model.input_scale.tolist(), delta_scale_w=kwargs['delta_scale_w'],
        )
        if inspect_extra is not None:
            captured.update(inspect_extra(model, train, validation, checkpoint, settings, metadata))
        return Path(checkpoint)

    forbidden = AssertionError('Training, searching, and new power simulations are forbidden in preparation.')

    def forbid_call(*args, **kwargs):
        raise forbidden

    with tempfile.TemporaryDirectory(prefix=f'stencil_run{run_number}_preflight_') as directory:
        temporary = Path(directory)
        data, models = temporary / 'data', temporary / 'models'
        extra = str(data / 'initial_extra_train_85.h5')
        overrides = {
            'DATA_DIR': data, 'MODEL_DIR': models, 'FINETUNE_DATA_DIR': data,
            'BASE_DATA_PATH': data / 'base_500.h5', 'SUPPLEMENTAL_TRAINING_PATH': Path(extra),
            'RESERVED_TEST_PATH': data / 'evaluation_25.h5',
            'RESERVED_EVALUATION_DIR': data / 'evaluation',
            'BASE_CHECKPOINT_PATH': models / 'base_500_stencil.pt',
            'CHECKPOINT_TEMPLATE': str(models / 'stencil_predictor_finetuned_round{}'),
            'STENCIL_BASE_TRAINING_PARAMS': {**base, 'supplemental_training_data': extra},
            'STENCIL_FINETUNE_PARAMS': {**finetune, 'supplemental_training_data': extra},
        }
        with patch.dict(driver, overrides), \
             patch('MLP.stencil.training._fit_model', side_effect=inspect_fit) as fit, \
             patch.object(torch.cuda, 'is_available', return_value=False), \
             patch('finesse.Model.run', side_effect=forbidden), \
             patch.dict(driver, {'generate_initial_data': forbid_call, 'SteppablePSO': forbid_call}), \
             patch('MLP.stencil.replenishment.simulate_training_extension', side_effect=forbidden), \
             patch('MLP.stencil.replenishment.simulate_reserved_test', side_effect=forbidden), \
             patch('MLP.stencil.features.build_feature_batch', side_effect=AssertionError('Beam features forbidden')):
            driver['_prepare_new_run']()
            fit.assert_called_once()
            if list(models.iterdir()) or (data / 'features').exists() or (data / 'evaluation_25.h5').exists():
                raise RuntimeError('Preparation wrote a checkpoint, beam cache, or early evaluation labels.')
            snapshot = json.loads((data / 'metadata.json').read_text())
            if snapshot['settings']['stencil']['input_names'] != ['ITM_Rc', 'ETM_Rc']:
                raise ValueError('Run6 metadata input names changed.')
            try:
                driver['_prepare_new_run']()
            except FileExistsError:
                captured['overwrite_refusal_verified'] = True
            else:
                raise RuntimeError('A repeated launch must reject existing artifacts.')
    if any(sha256(path) != digest for path, digest in tracked.items()):
        raise RuntimeError('Preparation changed a historical source or checkpoint.')
    if any(path.exists() for path in production):
        raise RuntimeError('Preparation created a production output location.')
    return {
        **captured, 'model_config': config, 'feature_mode': ROC_MODE,
        'training_designs': 80, 'validation_designs': 15, 'examined_evaluation_designs': 5,
        'optimizer_updates_per_base_epoch': 13, 'planned_total_optimizer_updates': 25940,
        'new_initial_power_simulations': 0, 'experiment_training_started': False,
        'pso_started': False, 'production_run_directories_created': False,
        'historical_sources_unchanged': True, 'source_sha256': tracked,
        'prepared_data_directory': str(production[0]), 'prepared_model_directory': str(production[1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = run_preflight()
    text = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            stream.write(text)
    print(text)


if __name__ == '__main__':
    main()
