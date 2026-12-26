"""Read-only run5 launch checks, with real labels and a mocked fitting step.

All temporary data/caches are removed. Never starts training or PSO.
"""
import argparse
import json
from pathlib import Path
import runpy
import shutil
import tempfile
from unittest.mock import patch

import numpy as np
import torch

from .beam_run import validate_sources
from .features import BEAM_MODE, build_feature_batch, config_hash, sha256
from .model import build_stencil_predictor
from .training import train_base_power_predictor


def run_preflight():
    root = Path(__file__).resolve().parents[2]
    driver = runpy.run_path(str(root/'archive/run.py'), run_name='beam_preflight_only')
    if not driver['STENCIL_BEAM_ENABLED'] or driver['RUN_NUMBER'] != 5:
        raise ValueError('Driver must select the prepared stencil run5.')
    for directory in (driver['DATA_DIR'], driver['MODEL_DIR']):
        if directory.exists():
            raise FileExistsError(f'Run5 output location is already present: {directory}')
    plan = validate_sources(root)
    paths = list(plan['source_files'])
    before = {p: sha256(p) for p in paths}
    params, _, model_config = driver['_active_training_settings']()
    reuse = driver['_initial_data_reuse']()
    eligibility = driver['_stencil_training_preflight'](reuse, params, model_config)
    captured = {}

    def inspect_fit(model, train, weights, validation, checkpoint, detector, settings, metadata, **kwargs):
        torch.manual_seed(9302)
        fresh = build_stencil_predictor(model_config)
        for key, value in fresh.state_dict().items():
            if key not in ('input_mean', 'input_scale'):
                if not torch.equal(value, model.state_dict()[key].cpu()):
                    raise ValueError(f'Weights were not freshly initialized: {key}')
        if train['x'].shape != (80, 4) or validation['x'].shape != (15, 4):
            raise ValueError('Incorrect fitting/selection tensor membership.')
        if not torch.equal(weights, torch.ones(80, dtype=torch.float64)):
            raise ValueError('Initial design weights changed.')
        all_rocs = np.concatenate((train['x'][:, :2].numpy(), validation['x'][:, :2].numpy()))
        independent = build_feature_batch(all_rocs, feature_config=metadata['feature_config'])
        np.testing.assert_allclose(independent.inputs, torch.cat((train['x'],validation['x'])).numpy(), rtol=1e-10, atol=1e-12)
        beam = torch.tensor(independent.inputs[:80, 2:], dtype=torch.float64)
        torch.testing.assert_close(model.input_mean[2:].cpu(), beam.mean(0), rtol=0, atol=0)
        torch.testing.assert_close(model.input_scale[2:].cpu(), beam.std(0,unbiased=False), rtol=0, atol=0)
        reference = torch.load(settings['reference_checkpoint'], map_location='cpu', weights_only=True)
        for name in ('input_mean', 'input_scale'):
            torch.testing.assert_close(model.state_dict()[name][:2].cpu(), reference['state_dict'][name], rtol=0, atol=0)
        if kwargs['delta_scale_w'] != reference['training_metadata']['delta_scale_w']:
            raise ValueError('Frozen response scale changed.')
        if kwargs['reference_row_count'] != 400:
            raise ValueError('Reference update budget changed.')
        captured.update(fresh_seeded_weights_verified=True, train_shape=list(train['x'].shape),
            validation_shape=list(validation['x'].shape),
            feature_config_sha256=config_hash(metadata['feature_config']),
            input_mean=model.input_mean.tolist(), input_scale=model.input_scale.tolist(),
            delta_scale_w=kwargs['delta_scale_w'], initial_cache_created_and_verified=True)
        return 'mocked_fit_only'

    with tempfile.TemporaryDirectory(prefix='stencil_run5_preflight_') as directory:
        temporary = Path(directory)
        for name in ('base_500.h5', 'initial_extra_train_85.h5'):
            shutil.copyfile(root/'MLP/stencil/data/run4'/name, temporary/name)
        settings = {**params, 'supplemental_training_data': str(temporary/'initial_extra_train_85.h5')}
        with patch('MLP.stencil.training._fit_model', side_effect=inspect_fit), \
             patch.object(torch.cuda, 'is_available', return_value=False), \
             patch('finesse.Model.run', side_effect=AssertionError('Power solve forbidden in preflight')):
            train_base_power_predictor(temporary/'base_500.h5', temporary/'base.pt',
                                      settings, model_config=model_config, seed=9302)
        if (temporary/'base.pt').exists():
            raise RuntimeError('Mocked preflight unexpectedly saved a model.')
    if before != {p: sha256(p) for p in paths}:
        raise RuntimeError('A source changed during preflight.')
    if driver['DATA_DIR'].exists() or driver['MODEL_DIR'].exists():
        raise RuntimeError('Preflight created a production run directory.')
    return {**captured, 'feature_mode': BEAM_MODE, 'training_designs':80, 'validation_designs':15,
        'examined_evaluation_designs':5, 'source_sha256':before, 'source_hashes_unchanged':True,
        'optimizer_updates_per_base_epoch': eligibility['optimizer_updates_per_epoch'],
        'planned_total_optimizer_updates':25940, 'new_initial_power_simulations':0,
        'full_run_started':False, 'production_run_directories_created':False,
        'prepared_data_directory':str(driver['DATA_DIR']), 'prepared_model_directory':str(driver['MODEL_DIR'])}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args=parser.parse_args()
    result=run_preflight()
    text=json.dumps(result, indent=2, allow_nan=False)+'\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            stream.write(text)
    print(text)


if __name__=='__main__':
    main()
