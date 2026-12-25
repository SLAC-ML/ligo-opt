"""Fine-tune stencil models with frozen normalization and fixed base holdout."""

import math
from pathlib import Path

import torch

from MLP.finetune import discover_rounds, resolve_finetune_weight, _checkpoint_path, _restore_base_split
from utils.progress import write as progress_write

from .checkpoint import load_checkpoint
from .data import StencilDataset
from .training import (
    DEFAULT_TRAINING_PARAMS, _check_output_paths, _file_sha256, _training_params,
    _group_indices_from_rows, _dataset_tensors, _concatenate, _fit_model,
    _eligible_groups, _eligibility_metadata,
    _supplemental_training, _reference_contract_matches, _network_inputs,
)
from .features import BEAM_MODE, cohort_features


DEFAULT_FINETUNE_PARAMS = {**DEFAULT_TRAINING_PARAMS, 'n_epochs': 20, 'learning_rate': 1e-4}


def run_finetune(data_dir, base_checkpoint_path, checkpoint_template, current_round=None,
                 finetune_weight=None, hyperparams=None):
    """Replay base training groups and past rounds, weighting only newest data.

    Checkpoint names, input data hashes, and round chronology are checked before
    fitting. Original held-out designs never enter replay. Neither input
    normalization nor the initial response scale is refitted on feedback.
    """
    data_dir, base_checkpoint_path = Path(data_dir), Path(base_checkpoint_path)
    if not base_checkpoint_path.is_file():
        raise FileNotFoundError(f'Stencil base checkpoint does not exist: {base_checkpoint_path}')
    rounds = discover_rounds(data_dir)
    if not rounds:
        raise FileNotFoundError(f'No round*.h5 files found in {data_dir}')
    if current_round is None:
        current_round = max(rounds)
    if isinstance(current_round, bool) or not isinstance(current_round, int) or current_round < 1:
        raise ValueError('current_round must be a positive integer.')
    missing = [number for number in range(1, current_round + 1) if number not in rounds]
    if missing:
        raise FileNotFoundError(f'Missing round data: {missing}; rounds must be contiguous.')
    checkpoint_path = _check_output_paths(_checkpoint_path(checkpoint_template, current_round))
    previous = base_checkpoint_path if current_round == 1 else _checkpoint_path(checkpoint_template, current_round - 1)
    if not previous.is_file():
        raise FileNotFoundError(f'Stencil previous-round checkpoint does not exist: {previous}')
    model, payload = load_checkpoint(previous, device='cuda' if torch.cuda.is_available() else 'cpu')
    metadata = dict(payload.get('training_metadata', {}))
    if metadata.get('current_round') != current_round - 1:
        raise ValueError(f'Round {current_round} must resume from round {current_round - 1}.')
    base_hash = _file_sha256(base_checkpoint_path)
    if current_round > 1 and metadata.get('base_checkpoint_sha256') != base_hash:
        raise ValueError('Previous-round checkpoint belongs to a different or modified base checkpoint.')
    inherited_loss = metadata.get('loss_config')
    if not isinstance(inherited_loss, dict):
        raise ValueError('Stencil checkpoint lacks its loss configuration; retrain the base model.')
    # Older checkpoints predate the multiplier and therefore used alpha = 1.
    multiplier = metadata.get('delta_scale_multiplier', 1.0)
    policy = metadata.get('stability_policy', 'legacy')
    length = metadata.get('cavity_length_m', DEFAULT_TRAINING_PARAMS['cavity_length_m'])
    reference = metadata.get('reference_checkpoint')
    supplemental_path = metadata.get('supplemental_training_data')
    params = _training_params(hyperparams, defaults={
        **DEFAULT_FINETUNE_PARAMS, 'loss': inherited_loss,
        'delta_scale_multiplier': multiplier,
        'stability_policy': policy, 'cavity_length_m': length, 'reference_checkpoint': reference,
        'supplemental_training_data': supplemental_path,
    })
    if params['delta_scale_multiplier'] != multiplier:
        raise ValueError('Fine-tuning delta_scale_multiplier must match the checkpoint; '
                         'train a new base model to change its fixed response scale.')
    for key, saved_value in (('stability_policy', policy), ('cavity_length_m', length),
                             ('reference_checkpoint', reference),
                             ('supplemental_training_data', supplemental_path)):
        if params[key] != saved_value:
            raise ValueError(f'Fine-tuning {key} must match the frozen checkpoint policy.')
    if policy == 'all_five' and params['loss'] != inherited_loss:
        raise ValueError('Fine-tuning must retain the checkpoint loss configuration for all_five training.')
    scale = metadata.get('delta_scale_w')
    if scale is None:
        raise ValueError('Stencil checkpoint is missing its fixed delta_scale_w.')
    if (isinstance(scale, bool) or not isinstance(scale, (int, float))
            or not math.isfinite(scale) or scale <= 0):
        raise ValueError('Checkpoint delta_scale_w must be finite and positive.')
    reference_scale = metadata.get('delta_scale_reference_w', scale / multiplier)
    if (isinstance(reference_scale, bool) or not isinstance(reference_scale, (int, float))
            or not math.isfinite(reference_scale) or reference_scale <= 0
            or not math.isclose(scale, reference_scale * multiplier, rel_tol=1e-12)):
        raise ValueError('Checkpoint delta scale reference and multiplier disagree with delta_scale_w.')
    metadata.update({
        'delta_scale_reference_w': float(reference_scale),
        'delta_scale_multiplier': float(multiplier),
    })
    expected_name = metadata.get('base_data_filename')
    if not isinstance(expected_name, str) or Path(expected_name).name != expected_name:
        raise ValueError('Checkpoint lacks a valid base_data_filename.')
    base_files = sorted(path for path in data_dir.glob('base*.h5') if path.is_file())
    expected_base = data_dir / expected_name
    if len(base_files) > 1 or (base_files and base_files[0] != expected_base):
        raise ValueError(f'Ambiguous base data; expected only {expected_name}.')
    if not expected_base.is_file():
        raise FileNotFoundError(f'Original stencil base data is missing: {expected_base}')
    if _file_sha256(expected_base) != metadata.get('base_data_sha256'):
        raise ValueError('Original base dataset changed after training.')
    detector = payload['detector']
    fraction = payload['perturbation_fraction']
    if metadata.get('perturbation_fraction') != fraction or metadata.get('base_group_size') != 5:
        raise ValueError('Stencil checkpoint data contract disagrees with its model configuration.')
    base = StencilDataset([expected_base], detector=detector, perturbation_fraction=fraction)
    if base.raw_row_count != metadata.get('base_data_count') or not torch.all(base.group_sizes == 5):
        raise ValueError('Original base dataset size/grouping disagrees with checkpoint metadata.')
    train_rows, validation_rows = _restore_base_split(metadata, base.raw_row_count)
    train_groups = _group_indices_from_rows(base, train_rows)
    validation_groups = _group_indices_from_rows(base, validation_rows)
    if (metadata.get('train_group_indices') != train_groups
            or metadata.get('validation_group_indices') != validation_groups):
        raise ValueError('Checkpoint group split disagrees with its original row split.')
    eligible_train, eligible_validation, eligibility = _eligibility_metadata(
        base, train_groups, validation_groups, policy, length,
    )
    if policy == 'all_five':
        for key in ('base_stability_mask', 'eligible_train_group_indices',
                    'eligible_validation_group_indices', 'excluded_train_group_indices',
                    'excluded_validation_group_indices'):
            if metadata.get(key) != eligibility[key]:
                raise ValueError(f'Checkpoint stability eligibility changed: {key}.')
    if reference is not None:
        reference_path = Path(reference)
        if not reference_path.is_file() or _file_sha256(reference_path) != metadata.get('reference_checkpoint_sha256'):
            raise ValueError('Reference preprocessing checkpoint is missing or changed after training.')
        with torch.random.fork_rng(devices=[]):
            reference_model, reference_payload = load_checkpoint(reference_path, device='cpu')
        source = reference_payload['training_metadata']
        expected = {
            'base_data_sha256': metadata['base_data_sha256'], 'train_indices': train_rows,
            'validation_indices': validation_rows, 'split_seed': metadata.get('split_seed'),
            'delta_scale_w': scale, 'delta_scale_reference_w': reference_scale,
            'delta_scale_multiplier': multiplier,
        }
        if not _reference_contract_matches(model, reference_payload) or reference_payload['detector'] != detector:
            raise ValueError('Reference checkpoint model/detector contract changed.')
        for key, value in expected.items():
            if source.get(key) != value:
                raise ValueError(f'Reference preprocessing provenance disagrees with checkpoint: {key}.')
        for name in ('input_mean', 'input_scale'):
            target = getattr(model, name).cpu()
            if model.feature_mode == BEAM_MODE:
                target = target[:2]
            if not torch.equal(target, getattr(reference_model, name)):
                raise ValueError('Fine-tuning normalization differs from the frozen reference checkpoint.')
    metadata.update(eligibility)
    supplemental, supplemental_metadata = _supplemental_training(
        expected_base, base, params, detector, expected=metadata,
    )
    metadata.update(supplemental_metadata)
    newest = StencilDataset([rounds[current_round]], detector=detector, perturbation_fraction=fraction)
    newest_weight = resolve_finetune_weight(base.raw_row_count, newest.raw_row_count, finetune_weight)
    parts = [_dataset_tensors(base, eligible_train)]
    weights = [torch.ones(len(eligible_train), dtype=torch.float64)]
    if supplemental is not None:
        parts.append(_dataset_tensors(supplemental))
        weights.append(torch.ones(len(supplemental), dtype=torch.float64))
    validation_data = _dataset_tensors(base, eligible_validation)
    if model.feature_mode == BEAM_MODE:
        initial_data, validation_data = _network_inputs(
            model, _concatenate(parts), validation_data, metadata, cache_dir=data_dir / 'features',
        )
        parts = [initial_data]
    counts = {}
    eligible_counts, eligible_group_counts, round_eligibility = {}, {}, {}
    hashes = {}
    previous_hashes = metadata.get('round_data_sha256', {})
    for number in range(1, current_round + 1):
        digest = _file_sha256(rounds[number])
        if number < current_round and previous_hashes.get(str(number)) != digest:
            raise ValueError(f'Historical feedback round {number} changed after training.')
        hashes[str(number)] = digest
        dataset = newest if number == current_round else StencilDataset(
            [rounds[number]], detector=detector, perturbation_fraction=fraction,
        )
        if not len(dataset):
            raise ValueError(f'Round {number} contains no design groups.')
        selected, mask = _eligible_groups(dataset, list(range(len(dataset))), policy, length)
        round_eligibility[str(number)] = {
            'stability_mask': mask.tolist(), 'eligible_group_indices': selected,
            'excluded_group_indices': [index for index in range(len(dataset)) if not bool(mask[index])],
            'eligible_group_ids': [dataset.group_ids[index] for index in selected],
            'excluded_group_ids': [dataset.group_ids[index] for index in range(len(dataset)) if not bool(mask[index])],
        }
        if number < current_round and policy == 'all_five':
            recorded = metadata.get('round_stability_eligibility', {}).get(str(number), {})
            if any(recorded.get(key) != round_eligibility[str(number)][key]
                   for key in ('stability_mask', 'eligible_group_indices', 'excluded_group_indices')):
                raise ValueError(f'Historical feedback round {number} eligibility changed.')
        tensors = _dataset_tensors(dataset, selected)
        if model.feature_mode == BEAM_MODE:
            values, record = cohort_features(
                tensors['x'].numpy(), [dataset.group_ids[i] for i in selected], ['feedback']*len(selected),
                metadata['feature_config'], path=data_dir / 'features' / f'round{number}_features.npz',
                source_hashes={'feedback': digest},
            )
            previous_cache = metadata.get('feature_cache_records', {}).get(f'round{number}')
            if number < current_round and previous_cache != record:
                raise ValueError('Historical feedback feature cache changed.')
            metadata.setdefault('feature_cache_records', {})[f'round{number}'] = record
            tensors['x'] = torch.tensor(values, dtype=torch.float64)
        parts.append(tensors)
        weights.append(torch.full((len(selected),), newest_weight if number == current_round else 1., dtype=torch.float64))
        counts[str(number)] = dataset.raw_row_count
        eligible_counts[str(number)] = int(dataset.group_sizes[selected].sum())
        eligible_group_counts[str(number)] = len(selected)
    seed = metadata.get('split_seed')
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError('Checkpoint lacks a valid split_seed.')
    metadata.update({
        'current_round': current_round, 'base_checkpoint_sha256': base_hash,
        'previous_checkpoint_filename': previous.name, 'replay_rounds': list(range(1, current_round)),
        'round_data_counts': counts, 'newest_round_count': newest.raw_row_count,
        'round_data_sha256': hashes,
        'newest_round_group_count': len(newest), 'newest_round_weight': newest_weight,
        'round_eligible_data_counts': eligible_counts,
        'round_eligible_group_counts': eligible_group_counts,
        'round_stability_eligibility': round_eligibility,
        'newest_round_eligible_count': eligible_counts[str(current_round)],
        'newest_round_eligible_group_count': eligible_group_counts[str(current_round)],
        'reference_training_row_count': len(train_rows) + sum(counts.values()),
    })
    torch.manual_seed(seed + current_round)
    progress_write(f'Stencil round {current_round}: resume {previous.name}; '
                   f'{newest.raw_row_count} new rows with weight {newest_weight:g}.')
    _fit_model(model, _concatenate(parts), torch.cat(weights), validation_data,
               checkpoint_path, detector, params, metadata, seed=seed + current_round, delta_scale_w=scale,
               reference_row_count=metadata['reference_training_row_count'])
    return str(checkpoint_path.with_suffix(''))
