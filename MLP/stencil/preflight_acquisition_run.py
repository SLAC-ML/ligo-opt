"""Validate run8 launch, base cloning, and fixed-mask scoring without a run.

All prepared files and the one recycled training-label fine-tuning probe live
in a temporary directory. Finesse power solves, PSO, and numerical fitting are
forbidden. No run7 feedback labels enter this check or run8's initial cohort.
"""

import argparse
import json
from pathlib import Path
import runpy
import tempfile
from unittest.mock import patch

import h5py
import numpy as np
import torch

from .acquisition import StencilAcquisition
from .acquisition_run import (
    ACQUISITION_SETTINGS, LocalSearchState, kappa_for_round, validate_driver, validate_sources,
)
from .data import StencilDataset
from .evaluation import objective_costs
from .features import sha256
from .finetune import run_finetune
from .predictor import StencilPowerPredictor


def _copy_training_probe(source, destination, group_index):
    """Recycle one known training stencil only to inspect scratch replay setup."""
    with h5py.File(source, 'r') as original, h5py.File(destination, 'x') as copied:
        for name, value in original.attrs.items():
            copied.attrs[name] = value
        copied.attrs['design_group_size'] = 5
        for offset in range(5):
            original.copy(f'sim_{group_index * 5 + offset}', copied, name=f'sim_{offset}')


def run_preflight():
    root = Path(__file__).resolve().parents[2]
    loaded = runpy.run_path(str(root / 'archive/run.py'), run_name='acquisition_preflight_only')
    driver = loaded['_prepare_new_run'].__globals__
    validate_driver(driver)
    production = (Path(driver['DATA_DIR']), Path(driver['MODEL_DIR']))
    if any(path.exists() for path in production):
        raise FileExistsError('Run8 production output locations must be unused before launch.')
    plan = validate_sources(root)
    tracked = dict(plan['source_files'])
    for label, path in driver['_reserved_evaluation_models']().items():
        if not label.startswith('stencil_run8_'):
            tracked[str(path)] = sha256(path)
    source_checkpoint = root / 'MLP/stencil/models/run7/base_500_stencil.pt'
    source = torch.load(source_checkpoint, map_location='cpu', weights_only=True)
    source_metadata = source['training_metadata']
    base_settings, finetune_settings, config = driver['_active_training_settings']()
    captured = {}
    forbidden = AssertionError('Preflight forbids fitting, PSO, and Finesse power simulations.')

    def forbid_call(*args, **kwargs):
        raise forbidden

    threads_before = torch.get_num_threads()
    try:
        torch.set_num_threads(min(threads_before, 4))
        with torch.random.fork_rng(devices=[]), \
             tempfile.TemporaryDirectory(prefix='stencil_run8_preflight_') as directory:
            scratch = Path(directory)
            data, models = scratch / 'data', scratch / 'models'
            extra = str(data / 'initial_extra_train_85.h5')
            overrides = {
                'DATA_DIR': data, 'MODEL_DIR': models, 'FINETUNE_DATA_DIR': data,
                'BASE_DATA_PATH': data / 'base_500.h5',
                'SUPPLEMENTAL_TRAINING_PATH': Path(extra),
                'RESERVED_TEST_PATH': data / 'evaluation_25.h5',
                'RESERVED_EVALUATION_DIR': data / 'evaluation',
                'BASE_CHECKPOINT_PATH': models / 'base_500_stencil.pt',
                'CHECKPOINT_TEMPLATE': str(models / 'stencil_predictor_finetuned_round{}'),
                'STENCIL_BASE_TRAINING_PARAMS': {**base_settings, 'supplemental_training_data': extra},
                'STENCIL_FINETUNE_PARAMS': {**finetune_settings, 'supplemental_training_data': extra},
                'generate_initial_data': forbid_call, 'SteppablePSO': forbid_call,
            }
            with patch.dict(driver, overrides), \
                 patch.object(torch.cuda, 'is_available', return_value=False), \
                 patch('finesse.Model.run', side_effect=forbidden), \
                 patch('MLP.stencil.training.train_base_power_predictor', side_effect=forbidden), \
                 patch('MLP.stencil.training._fit_model', side_effect=forbidden), \
                 patch('MLP.stencil.replenishment.simulate_training_extension', side_effect=forbidden), \
                 patch('MLP.stencil.replenishment.simulate_reserved_test', side_effect=forbidden):
                driver['_prepare_new_run']()
                cloned_checkpoint = driver['BASE_CHECKPOINT_PATH']
                clone = torch.load(cloned_checkpoint, map_location='cpu', weights_only=True)
                if clone['model_config'] != source['model_config']:
                    raise ValueError('Base clone changed the model configuration.')
                if set(clone['state_dict']) != set(source['state_dict']):
                    raise ValueError('Base clone changed state-dictionary keys.')
                for name, tensor in source['state_dict'].items():
                    torch.testing.assert_close(clone['state_dict'][name], tensor, rtol=0, atol=0)
                metadata = clone['training_metadata']
                if (metadata['current_round'] != 0 or metadata.get('round_data_sha256')
                        or metadata['supplemental_training_data'] != extra
                        or metadata['hyperparams']['supplemental_training_data'] != extra):
                    raise ValueError('Base clone feedback or run-local data provenance is incorrect.')
                for key in ('train_indices', 'validation_indices', 'eligible_train_group_indices',
                            'eligible_validation_group_indices', 'base_data_sha256',
                            'supplemental_training_sha256', 'delta_scale_w',
                            'reference_checkpoint', 'reference_checkpoint_sha256'):
                    if metadata[key] != source_metadata[key]:
                        raise ValueError(f'Base clone changed frozen provenance: {key}.')
                if any(not group.startswith(str(data)) for group in
                       metadata['eligible_train_group_ids'] + metadata['eligible_validation_group_ids']
                       + metadata['supplemental_training_group_ids']):
                    raise ValueError('Base clone group IDs were not relocated into scratch data.')
                if ((data / 'features').exists() or (data / 'evaluation_25.h5').exists()
                        or any(models.glob('*round*.pt'))):
                    raise ValueError('Preparation wrote early evaluation labels, feature cache, or feedback checkpoints.')
                snapshot = json.loads((data / 'metadata.json').read_text())
                if snapshot['settings']['stencil']['acquisition'] != ACQUISITION_SETTINGS:
                    raise ValueError('Saved acquisition controls changed.')
                state = LocalSearchState.from_initial_data(data, cloned_checkpoint)
                initial = StencilDataset(data / 'base_500.h5', detector=driver['DETECTOR'])
                supplemental = StencilDataset(extra, detector=driver['DETECTOR'])
                train_indices = metadata['eligible_train_group_indices']
                validation_indices = metadata['eligible_validation_group_indices']
                if len(train_indices) != 63 or len(validation_indices) != 15 or len(supplemental) != 17:
                    raise ValueError('Prepared cohorts must remain 63+17 training designs and 15 validation designs.')
                training_rocs = np.concatenate([initial.x[train_indices].numpy(), supplemental.x.numpy()])
                training_powers = np.concatenate([
                    torch.stack([initial.row_powers[i] for i in train_indices]).numpy(),
                    torch.stack(supplemental.row_powers).numpy(),
                ])
                training_steps = np.concatenate([initial.step_sizes[train_indices].numpy(),
                                                 supplemental.step_sizes.numpy()])
                np.testing.assert_array_equal(state.evaluated_params, training_rocs)
                costs = objective_costs(training_powers, training_steps)
                bounds = np.asarray(ACQUISITION_SETTINGS['global_bounds_m'])
                eligible = (np.isfinite(costs) & (training_rocs >= bounds[:, 0]).all(1)
                            & (training_rocs <= bounds[:, 1]).all(1))
                best = int(np.argmin(np.where(eligible, costs, np.inf)))
                np.testing.assert_array_equal(state.params, training_rocs[best])
                if state.finesse_reference_cost != float(costs[best]):
                    raise ValueError('Initial incumbent was not selected exclusively by training Finesse costs.')
                local_lower, local_upper = state.bounds()
                np.testing.assert_array_equal(local_lower, np.maximum(bounds[:, 0], state.params - [270., 250.]))
                np.testing.assert_array_equal(local_upper, np.minimum(bounds[:, 1], state.params + [270., 250.]))
                if [kappa_for_round(i) for i in range(1, 41)] != [0., 0., 0., .25] * 10:
                    raise ValueError('Exploration schedule changed.')

                predictor = StencilPowerPredictor(cloned_checkpoint, device='cpu')
                from utils.finesse_base import gnn_base_kat

                # Central probes test native cavity guards and NN inference, not
                # the report's cached grid or any new Finesse power labels.
                probes = np.asarray([[-2784., 2995.], [-2777., 3001.], [-2791., 2989.]])
                seed = ACQUISITION_SETTINGS['seed'] + 4
                acquisition = StencilAcquisition(
                    predictor, gnn_base_kat, kappa=kappa_for_round(4),
                    lower=bounds[:, 0], upper=bounds[:, 1], seed=seed,
                    n_samples=64, is_duplicate=state.is_duplicate,
                )
                rng_before = torch.get_rng_state().clone()
                scores = acquisition(probes)
                if not np.isfinite(scores).all():
                    raise ValueError('Central real-model acquisition probes must all have finite valid scores.')
                repeated = acquisition(probes)
                reordered = acquisition(probes[::-1])[::-1]
                chunked = np.concatenate([acquisition(probes[:1]), acquisition(probes[1:])])
                for comparison in (repeated, reordered, chunked):
                    np.testing.assert_allclose(scores, comparison, rtol=1e-12, atol=1e-12)
                result = acquisition.sampler.sample(probes, gnn_base_kat)
                std = np.std(result.cost_samples, axis=0, ddof=1)
                predicted = np.asarray([acquisition._power_record(p, powers)['cost']
                                        for p, powers in zip(probes, result.deterministic_powers)])
                np.testing.assert_allclose(scores, predicted - .25 * std, rtol=1e-12, atol=1e-12)
                if not (std > 0).all():
                    raise ValueError('Fixed dropout produced no central cost variation.')
                torch.testing.assert_close(torch.get_rng_state(), rng_before, rtol=0, atol=0)
                if np.isfinite(acquisition(state.params[None])).any():
                    raise ValueError('Previously evaluated incumbent was not rejected.')
                selected = acquisition.best
                artifacts = acquisition.save_selected(
                    data / 'acquisition' / 'round4_selected', selected['params'],
                    selected['acquisition_score'], metadata={'round': 4, 'preflight_only': True},
                )
                with np.load(artifacts['samples_path'], allow_pickle=False) as raw:
                    if raw['cost_samples'].shape != (64, 1) or raw['power_samples'].shape != (64, 1, 5):
                        raise ValueError('Selected acquisition samples have incorrect shape.')

                _copy_training_probe(data / 'base_500.h5', data / 'round1.h5', train_indices[0])

                def inspect_fit(model, train, weights, validation, checkpoint, detector, params, fit_metadata, **kwargs):
                    if train['x'].shape != (81, 2) or validation['x'].shape != (15, 2):
                        raise ValueError('Scratch fine-tuning mixed training and held-out cohorts.')
                    if params['n_epochs'] != 20 or fit_metadata['newest_round_weight'] != 100:
                        raise ValueError('Fine-tuning epochs or newest-label weighting changed.')
                    torch.testing.assert_close(weights[:80], torch.ones(80, dtype=torch.float64), rtol=0, atol=0)
                    torch.testing.assert_close(weights[80:], torch.full((1,), 100., dtype=torch.float64), rtol=0, atol=0)
                    for name, value in source['state_dict'].items():
                        torch.testing.assert_close(model.state_dict()[name].cpu(), value, rtol=0, atol=0)
                    if (params['supplemental_training_data'] != extra
                            or fit_metadata['current_round'] != 1
                            or kwargs['delta_scale_w'] != source_metadata['delta_scale_w']):
                        raise ValueError('Fine-tuning did not retain relocated data and frozen response scale.')
                    return Path(checkpoint)

                with patch('MLP.stencil.finetune._fit_model', side_effect=inspect_fit) as fit:
                    run_finetune(
                        data, cloned_checkpoint, driver['CHECKPOINT_TEMPLATE'], current_round=1,
                        finetune_weight=100, hyperparams=driver['STENCIL_FINETUNE_PARAMS'],
                    )
                    fit.assert_called_once()
                if any(models.glob('*round*.pt')):
                    raise ValueError('Mocked fine-tuning unexpectedly wrote a feedback checkpoint.')
                try:
                    driver['_prepare_new_run']()
                except FileExistsError:
                    captured['overwrite_refusal_verified'] = True
                else:
                    raise ValueError('Repeated launch did not reject existing artifacts.')
                captured.update({
                    'exact_run7_base_tensors_and_normalization_verified': True,
                    'base_provenance_relocation_verified': True,
                    'initial_incumbent_training_only_verified': True,
                    'initial_finesse_incumbent': state.incumbent,
                    'training_designs': 80, 'validation_designs': 15,
                    'examined_evaluation_designs': 5, 'new_base_optimizer_updates': 0,
                    'central_probe_rocs': probes.tolist(), 'central_probe_scores': scores.tolist(),
                    'central_probe_mc_cost_std': std.tolist(),
                    'fixed_mask_repeat_order_and_batch_invariance_verified': True,
                    'score_formula_verified': True, 'duplicate_rejection_verified': True,
                    'sampling_preserves_cpu_rng_verified': True,
                    'selected_original_draw_artifacts_verified': True,
                    'finetune_assembly_with_recycled_training_labels_only_verified': True,
                    'finetune_epochs': 20, 'newest_feedback_weight': 100,
                    'finetune_train_shape': [81, 2], 'finetune_validation_shape': [15, 2],
                })
    finally:
        torch.set_num_threads(threads_before)
    if any(sha256(path) != digest for path, digest in tracked.items()):
        raise RuntimeError('Preflight changed a historical source or checkpoint.')
    if any(path.exists() for path in production):
        raise RuntimeError('Preflight created a production run8 output location.')
    return {
        **captured, 'model_config': config, 'acquisition': ACQUISITION_SETTINGS,
        'new_finesse_power_simulations': 0, 'experiment_training_started': False,
        'pso_started': False, 'production_run_directories_created': False,
        'historical_sources_unchanged': True, 'source_sha256': tracked,
        'prepared_data_directory': str(production[0]), 'prepared_model_directory': str(production[1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    result = run_preflight()
    text = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            stream.write(text)
    print(text)


if __name__ == '__main__':
    main()
