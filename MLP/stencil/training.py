"""Train a grouped, nominal-policy stencil surrogate without changing scalar MLPs.

One item is a complete design. ``batch_size`` remains a *row-equivalent*
budget: 400 original rows produce ceil(400 / 32) optimizer updates per epoch,
although nominal and partner labels now travel through one forward evaluation.
"""

import hashlib
import math
from pathlib import Path

import h5py
import torch

from MLP.data import DEFAULT_DETECTOR
from MLP.losses import PowerPredictionLoss
from utils.progress import write as progress_write
from utils.training_groups import split_design_indices
from utils.cavity_stability import DEFAULT_CAVITY_LENGTH_M, stable_stencil_mask, validate_stability_policy

from .checkpoint import load_checkpoint, save_checkpoint
from .data import StencilDataset, initial_delta_scale
from .losses import GroupedStencilLoss, resolve_loss_config
from .model import build_stencil_predictor, decode_outputs
from .features import ROC_MODE, BEAM_MODE, make_feature_config, config_hash, cohort_features


DEFAULT_TRAINING_PARAMS = {
    'batch_size': 32, 'n_epochs': 200, 'learning_rate': 1e-3,
    'weight_decay': 1e-4, 'save_loss_interval': 5, 'print_interval': 10,
    'loss': resolve_loss_config(), 'checkpoint_selection': 'nominal_delta_loss',
    'delta_scale_multiplier': 1.0,
    'stability_policy': 'legacy', 'cavity_length_m': DEFAULT_CAVITY_LENGTH_M,
    'reference_checkpoint': None,
    'supplemental_training_data': None,
}


def _training_params(overrides=None, defaults=None):
    params = dict(DEFAULT_TRAINING_PARAMS if defaults is None else defaults)
    params.setdefault('delta_scale_multiplier', 1.0)
    params.setdefault('stability_policy', 'legacy')
    params.setdefault('cavity_length_m', DEFAULT_CAVITY_LENGTH_M)
    params.setdefault('reference_checkpoint', None)
    params.setdefault('supplemental_training_data', None)
    inherited_loss = resolve_loss_config(params['loss'])
    if overrides is not None:
        unknown = set(overrides) - set(params)
        if unknown:
            raise ValueError(f'Unknown stencil training settings: {sorted(unknown)}')
        params.update(overrides)
    for name in ('batch_size', 'n_epochs', 'save_loss_interval', 'print_interval'):
        if isinstance(params[name], bool) or not isinstance(params[name], int) or params[name] < 1:
            raise ValueError(f'{name} must be a positive integer.')
    if params['batch_size'] < 5:
        raise ValueError('Stencil batch_size is a row-equivalent budget and must be at least 5.')
    for name in ('learning_rate', 'weight_decay'):
        value = params[name]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0
                or (name == 'learning_rate' and value == 0)):
            raise ValueError(f'{name} must be finite and nonnegative (learning_rate positive).')
    multiplier = params['delta_scale_multiplier']
    if (isinstance(multiplier, bool) or not isinstance(multiplier, (int, float))
            or not math.isfinite(multiplier) or multiplier <= 0):
        raise ValueError('delta_scale_multiplier must be a finite positive real number.')
    if not isinstance(params['loss'], dict):
        raise ValueError('Stencil loss settings must be a dictionary.')
    params['loss'] = resolve_loss_config({**inherited_loss, **params['loss']})
    if params['checkpoint_selection'] != 'nominal_delta_loss':
        raise ValueError('Stencil checkpoint selection must use nominal_delta_loss.')
    params['stability_policy'] = validate_stability_policy(params['stability_policy'])
    length = params['cavity_length_m']
    if (isinstance(length, bool) or not isinstance(length, (int, float))
            or not math.isfinite(length) or length <= 0):
        raise ValueError('cavity_length_m must be finite and positive.')
    reference = params['reference_checkpoint']
    if reference is not None:
        if not isinstance(reference, (str, Path)) or not str(reference):
            raise ValueError('reference_checkpoint must be a checkpoint path or None.')
        params['reference_checkpoint'] = str(Path(reference).resolve())
    supplemental = params['supplemental_training_data']
    if supplemental is not None:
        if not isinstance(supplemental, (str, Path)) or not str(supplemental):
            raise ValueError('supplemental_training_data must be a dataset path or None.')
        if params['stability_policy'] != 'all_five':
            raise ValueError('Supplemental training data requires the all_five stability policy.')
        params['supplemental_training_data'] = str(Path(supplemental).resolve())
    return params


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _check_output_paths(path):
    path = Path(path)
    if path.suffix != '.pt':
        raise ValueError('Stencil checkpoints must end in .pt.')
    for candidate in (path, path.with_suffix('.txt')):
        if candidate.exists():
            raise FileExistsError(f'Stencil training output already exists: {candidate}')
    return path


def _group_indices_from_rows(dataset, row_indices):
    """Restore complete grouped items in exactly the persisted split order."""
    selected = set(row_indices)
    group_by_row = {row: group for group, rows in enumerate(dataset.row_indices) for row in rows}
    result, seen = [], set()
    for row in row_indices:
        group = group_by_row[row]
        if not set(dataset.row_indices[group]) <= selected:
            raise ValueError('The original validation split separates a stencil group.')
        if group not in seen:
            result.append(group)
            seen.add(group)
    return result


def _dataset_tensors(dataset, indices=None):
    if indices is None:
        indices = list(range(len(dataset)))
    return {
        'x': dataset.x[indices], 'y': dataset.y[indices],
        'deltas': dataset.deltas[indices], 'mask': dataset.delta_mask[indices],
        'steps': dataset.step_sizes[indices], 'sizes': dataset.group_sizes[indices],
        'nominal_q_valid': dataset.nominal_q_valid[indices],
        'fixed_q_valid': dataset.fixed_q_valid[indices],
    }


def _concatenate(parts):
    return {key: torch.cat([part[key] for part in parts]) for key in parts[0]}


def _reference_contract_matches(model, payload):
    """Compare preprocessing semantics; fresh models may change hidden widths."""
    expected = dict(model.config)
    if model.feature_mode == BEAM_MODE:
        expected.pop('feature_mode')
        expected['input_size'] = 2
    reference = dict(payload['model_config'])
    # The ROC-only mode was implicit in earlier checkpoints.
    if expected.get('feature_mode') == ROC_MODE:
        expected.pop('feature_mode')
    if reference.get('feature_mode') == ROC_MODE:
        reference.pop('feature_mode')
    expected.pop('hidden_sizes', None)
    reference.pop('hidden_sizes', None)
    # Dropout changes fitting, not the frozen geometry preprocessing contract.
    expected.pop('dropout_p', None)
    reference.pop('dropout_p', None)
    return reference == expected


def _network_inputs(model, train, validation, metadata, *, cache_dir=None, initialize=False):
    """Geometry stays in datasets; only selected fitting tensors gain features."""
    if model.feature_mode != BEAM_MODE:
        return train, validation
    if metadata.get('stability_policy') != 'all_five':
        raise ValueError('Beam features require all-five eligibility.')
    config = make_feature_config()
    if not initialize and (metadata.get('feature_config') != config
                          or metadata.get('feature_config_sha256') != config_hash(config)):
        raise ValueError('Frozen beam feature configuration changed.')
    ids = metadata['eligible_train_group_ids'] + metadata['supplemental_training_group_ids']
    val_ids = metadata['eligible_validation_group_ids']
    rocs = torch.cat((train['x'], validation['x'])).numpy()
    source_hashes = {'base': metadata['base_data_sha256'], 'supplemental': metadata.get('supplemental_training_sha256')}
    initial_path = None if cache_dir is None else Path(cache_dir) / 'initial_features.npz'
    values, record = cohort_features(rocs, ids+val_ids, ['training']*len(ids)+['validation']*len(val_ids),
                                    config, path=initial_path, source_hashes=source_hashes)
    train, validation = dict(train), dict(validation)
    train['x'] = torch.tensor(values[:len(ids)], dtype=torch.float64)
    validation['x'] = torch.tensor(values[len(ids):], dtype=torch.float64)
    if initialize:
        beam = train['x'][:, 2:]
        model.input_mean[2:].copy_(beam.mean(0))
        std = beam.std(0, unbiased=False)
        model.input_scale[2:].copy_(torch.where(std > 0, std, torch.ones_like(std)))
        metadata.update(feature_config=config, feature_config_sha256=config_hash(config),
                        beam_normalization_training_group_ids=ids,
                        beam_normalization_zero_std_columns=(std == 0).tolist(),
                        frozen_input_mean=model.input_mean.tolist(), frozen_input_scale=model.input_scale.tolist())
    elif (model.input_mean.cpu().tolist() != metadata.get('frozen_input_mean')
          or model.input_scale.cpu().tolist() != metadata.get('frozen_input_scale')):
        raise ValueError('Frozen four-input normalization changed.')
    if record is not None:
        old = metadata.get('feature_cache_records', {}).get('initial')
        if not initialize and old != record:
            raise ValueError('Initial beam feature cache changed.')
        metadata.setdefault('feature_cache_records', {})['initial'] = record
    return train, validation


def _supplemental_training(base_path, base, params, detector, *, expected=None):
    """Read only the preassigned training extension, never reserved test labels.

    The immutable manifest defines the role before labels are calculated. Its
    evaluation coordinates are checked without opening an evaluation HDF5 file.
    Original base statistics, row splits, and update budgets remain separate.
    """
    path_value = params['supplemental_training_data']
    fields = {
        'supplemental_training_data': path_value,
        'supplemental_training_sha256': None,
        'supplemental_training_group_count': 0,
        'supplemental_training_row_count': 0,
        'supplemental_training_group_ids': [],
        'supplemental_training_nominal_rocs': [],
        'supplemental_manifest_path': None,
        'supplemental_manifest_sha256': None,
    }
    dataset = None
    if path_value is not None:
        from .replenishment import validate_manifest

        path = Path(path_value)
        if not path.is_file():
            raise FileNotFoundError(f'Supplemental initial training dataset is missing: {path}')
        data_hash = _file_sha256(path)
        with h5py.File(path, 'r') as handle:
            if handle.attrs.get('supplementation_role') != 'training':
                raise ValueError('Supplemental data must have the training role; evaluation labels cannot enter fitting.')
            manifest_value = handle.attrs.get('replenishment_manifest_path')
            manifest_hash = handle.attrs.get('replenishment_manifest_sha256')
            if not isinstance(manifest_value, str) or not manifest_value:
                raise ValueError('Supplemental data lacks its preassigned replenishment manifest.')
            manifest_path = Path(manifest_value).resolve()
            if not manifest_path.is_file() or _file_sha256(manifest_path) != manifest_hash:
                raise ValueError('Supplemental replenishment manifest is missing or changed.')
            if handle.attrs.get('original_base_data_sha256') != _file_sha256(base_path):
                raise ValueError('Supplemental data belongs to a different original base dataset.')
        manifest = validate_manifest(manifest_path, verify_sources=True)
        training_designs = [row for row in manifest['designs'] if row['role'] == 'training']
        evaluation_designs = [row for row in manifest['designs'] if row['role'] == 'evaluation']
        dataset = StencilDataset([path], detector=detector,
                                 perturbation_fraction=base.perturbation_fraction)
        if not len(dataset) or not torch.all(dataset.group_sizes == 5):
            raise ValueError('Supplemental initial training requires complete five-row design groups.')
        planned = torch.tensor([[row['itm_roc_m'], row['etm_roc_m']] for row in training_designs],
                               dtype=torch.float64)
        if (dataset.x.shape != planned.shape
                or not torch.allclose(dataset.x, planned, rtol=0, atol=1e-9)):
            raise ValueError('Supplemental training geometries disagree with the preassigned manifest roles/order.')
        eligible, _ = _eligible_groups(dataset, list(range(len(dataset))),
                                       'all_five', params['cavity_length_m'])
        if len(eligible) != len(dataset):
            raise ValueError('Every supplemental training stencil must satisfy all-five geometric stability.')
        protected = base.x
        if evaluation_designs:
            protected = torch.cat((protected, torch.tensor([
                [row['itm_roc_m'], row['etm_roc_m']] for row in evaluation_designs
            ], dtype=torch.float64)))
        if torch.isclose(dataset.x[:, None, :], protected[None, :, :], rtol=0, atol=1e-9).all(2).any():
            raise ValueError('Supplemental training overlaps original data or reserved evaluation geometries.')
        duplicates = torch.isclose(dataset.x[:, None, :], dataset.x[None, :, :],
                                   rtol=0, atol=1e-9).all(2)
        duplicates.fill_diagonal_(False)
        if duplicates.any():
            raise ValueError('Supplemental training geometries must be distinct.')
        if _file_sha256(path) != data_hash or _file_sha256(manifest_path) != manifest_hash:
            raise ValueError('Supplemental training data or manifest changed while being read.')
        fields.update({
            'supplemental_training_sha256': data_hash,
            'supplemental_training_group_count': len(dataset),
            'supplemental_training_row_count': dataset.raw_row_count,
            'supplemental_training_group_ids': list(dataset.group_ids),
            'supplemental_training_nominal_rocs': dataset.x.tolist(),
            'supplemental_manifest_path': str(manifest_path),
            'supplemental_manifest_sha256': manifest_hash,
        })
    if expected is not None:
        for key, value in fields.items():
            previous = expected.get(key, fields[key] if path_value is None else None)
            if previous != value:
                raise ValueError(f'Supplemental training provenance changed after base fitting: {key}.')
    return dataset, fields


def grouped_batches(group_sizes, row_batch_size, generator, reference_row_count=None):
    """Shuffle groups once, retaining the scalar pipeline's update count."""
    count = len(group_sizes)
    rows = int(group_sizes.sum().item()) if reference_row_count is None else reference_row_count
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
        raise ValueError('The reference row count must be a positive integer.')
    updates = math.ceil(rows / row_batch_size)
    if count < 1 or updates > count:
        raise ValueError('Too few eligible stencil groups to preserve the requested optimizer-update budget; '
                         'increase batch_size or provide more eligible groups.')
    order = torch.randperm(count, generator=generator)
    return torch.tensor_split(order, updates)


@torch.no_grad()
def _validation_metrics(outputs, data, criterion):
    """Report physical errors without imposing perturbed absolute-power loss."""
    nominal_log, deltas = decode_outputs(outputs)
    nominal = nominal_log.expm1()
    true_nominal = data['y'].expm1()
    mask = data['mask']
    errors = (deltas - data['deltas']).abs()
    reconstructed = torch.cat((nominal, nominal + deltas), dim=1)
    targets = torch.cat((true_nominal, true_nominal + data['deltas']), dim=1)
    row_mask = torch.cat((torch.ones_like(nominal, dtype=torch.bool), mask), dim=1)
    powers, true_powers = reconstructed[row_mask], targets[row_mask]
    if not torch.isfinite(powers).all():
        raise FloatingPointError('Stencil validation reconstructed non-finite powers.')
    power_error = (powers - true_powers).abs()
    center = (true_powers - criterion.config['center_power']).abs() <= criterion.config['center_width']
    power_criterion = PowerPredictionLoss(criterion.config)
    # Diagnostic only: log1p is undefined for negative decoded powers. Retain
    # their raw watt errors and report their count, while using zero for this
    # historical log-power diagnostic. Selection always uses the joint loss.
    power_loss = power_criterion(
        powers.clamp_min(0).log1p().reshape(-1, 1), true_powers.log1p().reshape(-1, 1),
    ).mean().item()
    count = int(mask.sum().item())
    fixed_mask = mask & data['fixed_q_valid']
    metrics = {
        'power_mae': power_error.mean().item(),
        'center_power_mae': power_error[center].mean().item() if center.any() else None,
        'center_sample_count': int(center.sum().item()),
        'nominal_power_mae': (nominal - true_nominal).abs().mean().item(),
        'delta_mae': errors[mask].mean().item() if count else None,
        'delta_zero_baseline_mae': data['deltas'][mask].abs().mean().item() if count else None,
        'delta_sample_count': count,
        'fixed_q_delta_mae': errors[fixed_mask].mean().item() if fixed_mask.any() else None,
        'fixed_q_zero_baseline_mae': data['deltas'][fixed_mask].abs().mean().item() if fixed_mask.any() else None,
        'nominal_q_valid_group_count': int(data['nominal_q_valid'].sum().item()),
        'reconstructed_negative_power_count': int((powers < 0).sum().item()),
        'validation_power_loss': power_loss,
    }
    for index, name in enumerate(('ITM_plus', 'ITM_minus', 'ETM_plus', 'ETM_minus')):
        selected = mask[:, index]
        metrics[f'delta_mae_{name}'] = errors[selected, index].mean().item() if selected.any() else None
    for threshold, suffix in ((0.1, ''), (1e-4, '_1e4')):
        selected = mask & (data['deltas'].abs() > threshold)
        sign_count = int(selected.sum().item())
        metrics[f'delta_sign_count{suffix}'] = sign_count
        metrics[f'delta_sign_accuracy{suffix}'] = (
            (deltas[selected].sign() == data['deltas'][selected].sign()).double().mean().item()
            if sign_count else None
        )
    for start, name in ((0, 'ITM'), (2, 'ETM')):
        selected = mask[:, start:start + 2].all(dim=1)
        true_negative = (data['deltas'][:, start:start + 2] < 0).all(dim=1)
        predicted_negative = (deltas[:, start:start + 2] < 0).all(dim=1)
        metrics[f'both_negative_{name}_count'] = int((true_negative & selected).sum().item())
        metrics[f'predicted_both_negative_{name}_count'] = int((predicted_negative & selected).sum().item())
        metrics[f'both_negative_{name}_accuracy'] = (
            (true_negative[selected] == predicted_negative[selected]).double().mean().item()
            if selected.any() else None
        )
    complete = mask.all(dim=1) & (data['steps'] > 0).all(dim=1)
    if complete.any():
        steps = data['steps'][complete].repeat_interleave(2, dim=1)
        # Preserve the scalar diagnostic's unweighted sensitivity sum. The
        # actual PSO objective separately applies its coefficient of 0.5.
        true_cost = (data['deltas'][complete].abs() / steps).sum(dim=1)
        pred_cost = (deltas[complete].abs() / steps).sum(dim=1)
        metrics['perturbation_cost_mae'] = (pred_cost - true_cost).abs().mean().item()
    else:
        metrics['perturbation_cost_mae'] = None
    # This explicitly reports the production run's [0.5, 0.5] objective
    # coefficients. It is a diagnostic, not the checkpoint-selection rule.
    eligible = complete & data['nominal_q_valid'] & (true_nominal[:, 0] > 0)
    valid_prediction = ((reconstructed >= 0).all(dim=1)
                        & torch.isfinite(reconstructed).all(dim=1) & (nominal[:, 0] > 0))
    selected = eligible & valid_prediction
    metrics['full_cost_weights'] = [0.5, 0.5]
    metrics['full_cost_true_valid_group_count'] = int(eligible.sum().item())
    metrics['full_cost_sample_count'] = int(selected.sum().item())
    metrics['full_cost_invalid_prediction_count'] = int((eligible & ~valid_prediction).sum().item())
    if selected.any():
        steps = data['steps'][selected].repeat_interleave(2, dim=1)
        true_cost = (0.5 / true_nominal[selected, 0]
                     + 0.5 * (data['deltas'][selected].abs() / steps).sum(dim=1))
        predicted_cost = (0.5 / nominal[selected, 0]
                          + 0.5 * (deltas[selected].abs() / steps).sum(dim=1))
        if not torch.isfinite(predicted_cost).all():
            raise FloatingPointError('Stencil full-cost diagnostic became non-finite.')
        metrics['full_cost_mae'] = (predicted_cost - true_cost).abs().mean().item()
    else:
        metrics['full_cost_mae'] = None
    return metrics


def _fit_model(model, train, train_weights, validation, checkpoint_path, detector,
               params, metadata, *, seed, delta_scale_w, reference_row_count=None):
    checkpoint_path = _check_output_paths(checkpoint_path)
    if not len(train['x']) or not len(validation['x']):
        raise ValueError('Stencil training and monitoring groups must be non-empty.')
    if len(train_weights) != len(train['x']) or not torch.isfinite(train_weights).all() or (train_weights <= 0).any():
        raise ValueError('Each stencil training group needs a finite positive weight.')
    criterion = GroupedStencilLoss(params['loss'], delta_scale_w=delta_scale_w)
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=params['learning_rate'], weight_decay=params['weight_decay'])
    generator = torch.Generator().manual_seed(seed)
    train_rows = int(train['sizes'].sum().item())
    validation_rows = int(validation['sizes'].sum().item())
    best_score, best_state, best_epoch = math.inf, None, None
    best_metrics, best_scores, history = None, None, []
    minima = {}
    total_updates = 0
    reference_row_count = train_rows if reference_row_count is None else reference_row_count
    # Validate the partition before any optimizer update or output write.
    grouped_batches(train['sizes'], params['batch_size'], torch.Generator(), reference_row_count)
    updates_per_epoch = math.ceil(reference_row_count / params['batch_size'])
    average_rows_per_group = train_rows / len(train['x'])
    for epoch in range(1, params['n_epochs'] + 1):
        model.train()
        totals = {name: 0.0 for name in ('nominal_loss', 'delta_loss', 'total_loss')}
        for indices in grouped_batches(train['sizes'], params['batch_size'], generator, reference_row_count):
            inputs = train['x'][indices].to(device)
            optimizer.zero_grad()
            components = criterion.components(
                model(inputs), train['y'][indices].to(device), train['deltas'][indices].to(device),
                train['mask'][indices].to(device),
            )
            row_sizes = train['sizes'][indices].to(device=device, dtype=torch.float64)
            weighted_rows = row_sizes * train_weights[indices].to(device)
            # Sampling is uniform over groups, while the reference objective
            # is a row mean. Use the fixed population mean group size so a
            # nominal-only singleton cannot gain influence just by sharing a
            # minibatch with fewer rows. For all five-row data this reduces
            # exactly to the usual weighted group mean.
            loss = ((components['total_loss'] * weighted_rows).sum()
                    / (len(indices) * average_rows_per_group))
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Stencil training loss became non-finite at epoch {epoch}.')
            loss.backward()
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                   for parameter in model.parameters()):
                raise FloatingPointError(f'Stencil training gradients became non-finite at epoch {epoch}.')
            optimizer.step()
            total_updates += 1
            for name in totals:
                totals[name] += (components[name].detach() * weighted_rows).sum().item()
        if epoch != 1 and epoch % params['save_loss_interval'] and epoch != params['n_epochs']:
            continue
        model.eval()
        with torch.no_grad():
            outputs = model(validation['x'].to(device)).cpu()
            components = criterion.components(outputs, validation['y'], validation['deltas'], validation['mask'])
            sizes = validation['sizes'].double()
            nominal_score = (components['nominal_loss'] * sizes).sum().item() / validation_rows
            delta_score = (components['delta_loss'] * sizes).sum().item() / validation_rows
            score = nominal_score + criterion.config['delta_weight'] * delta_score
            metrics = _validation_metrics(outputs, validation, criterion)
        if not math.isfinite(score):
            raise FloatingPointError('Stencil validation score became non-finite.')
        power_loss = metrics.pop('validation_power_loss')
        scores = {
            'validation_power_loss': power_loss, 'validation_nominal_loss': nominal_score,
            'validation_delta_loss': delta_score, 'validation_nominal_delta_loss': score,
        }
        history.append({
            'epoch': epoch, 'training_loss': totals['total_loss'] / train_rows,
            'training_nominal_loss': totals['nominal_loss'] / train_rows,
            'training_delta_loss': totals['delta_loss'] / train_rows,
            'validation_loss': power_loss, 'selection_score': score,
            'optimizer_updates': total_updates, 'optimizer_updates_per_epoch': updates_per_epoch,
            'training_group_count': len(train['x']), **scores, **metrics,
        })
        for rule, candidate in (('nominal_delta_loss', score), ('all_row_power_loss', power_loss)):
            if rule not in minima or candidate < minima[rule]['score']:
                minima[rule] = {'epoch': epoch, 'score': candidate}
        if score < best_score:
            best_score, best_epoch = score, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            best_metrics, best_scores = dict(metrics), dict(scores)
        if epoch == 1 or epoch % params['print_interval'] == 0 or epoch == params['n_epochs']:
            progress_write(
                f'Stencil epoch {epoch}/{params["n_epochs"]}: training loss {history[-1]["training_loss"]:.4e}; '
                f'validation nominal_delta_loss {score:.4e}; nominal MAE {metrics["nominal_power_mae"]:.4e}; '
                f'delta MAE {metrics["delta_mae"]}; zero-delta MAE {metrics["delta_zero_baseline_mae"]}'
            )
    model.load_state_dict(best_state)
    model.eval()
    saved = {
        **metadata, 'hyperparams': params, 'loss_config': dict(criterion.config),
        'delta_scale_w': float(delta_scale_w), 'checkpoint_selection': 'nominal_delta_loss',
        'best_epoch': best_epoch, 'best_selection_score': best_score,
        'best_validation_loss': best_scores['validation_power_loss'],
        'best_validation_scores': best_scores, 'best_power_metrics': best_metrics,
        'selection_rule_minima': minima, 'history': history,
        'training_row_count': train_rows, 'validation_row_count': validation_rows,
        'training_group_count': len(train['x']), 'validation_group_count': len(validation['x']),
        'reference_training_row_count': reference_row_count,
        'optimizer_updates_per_epoch': updates_per_epoch, 'optimizer_update_count': total_updates,
        'batch_size_semantics': 'row_equivalent_whole_group_partitions',
        'validation_power_loss_policy': 'diagnostic_nonnegative_reconstruction_only; negative_count_and_raw_watt_errors_retained',
    }
    save_checkpoint(checkpoint_path, model, detector, training_metadata=saved)
    with checkpoint_path.with_suffix('.txt').open('x', encoding='utf-8') as log:
        log.write(f'Stencil loss: {criterion.config}; fixed delta scale: {delta_scale_w:.12g} W.\n')
        log.write(f'Delta scale reference: {metadata["delta_scale_reference_w"]:.12g} W; '
                  f'multiplier: {metadata["delta_scale_multiplier"]:.12g}; '
                  'effective scale stays fixed during fine-tuning.\n')
        columns = tuple(history[0])
        log.write('\t'.join(columns) + '\n')
        for row in history:
            log.write('\t'.join(str(row[name]) for name in columns) + '\n')
        log.write(f'Best epoch: {best_epoch}; best nominal_delta_loss score: {best_score:.8e}\n')
    return checkpoint_path


def _eligible_groups(dataset, groups, policy, length_m):
    """Filter whole designs by geometry alone; zero-power labels are retained."""
    mask = (torch.as_tensor(stable_stencil_mask(
        dataset.x, perturbation_fraction=dataset.perturbation_fraction, length_m=length_m,
    ), dtype=torch.bool) if policy == 'all_five' else torch.ones(len(dataset), dtype=torch.bool))
    return [index for index in groups if bool(mask[index])], mask


def _eligibility_metadata(dataset, train_groups, validation_groups, policy, length_m):
    train, mask = _eligible_groups(dataset, train_groups, policy, length_m)
    validation = [index for index in validation_groups if bool(mask[index])]
    if not train or not validation:
        raise ValueError('Stability filtering leaves no eligible training or validation stencils.')
    excluded_train = [index for index in train_groups if not bool(mask[index])]
    excluded_validation = [index for index in validation_groups if not bool(mask[index])]
    fields = {
        'stability_policy': policy, 'cavity_length_m': float(length_m),
        'base_stability_mask': mask.tolist(),
        'eligible_train_group_indices': train, 'eligible_validation_group_indices': validation,
        'excluded_train_group_indices': excluded_train,
        'excluded_validation_group_indices': excluded_validation,
        'eligible_train_group_ids': [dataset.group_ids[index] for index in train],
        'eligible_validation_group_ids': [dataset.group_ids[index] for index in validation],
        'excluded_train_group_ids': [dataset.group_ids[index] for index in excluded_train],
        'excluded_validation_group_ids': [dataset.group_ids[index] for index in excluded_validation],
        'eligible_base_train_group_count': len(train),
        'eligible_base_validation_group_count': len(validation),
        'excluded_base_train_group_count': len(excluded_train),
        'excluded_base_validation_group_count': len(excluded_validation),
        'validation_eligibility_policy': 'whole_stencil_geometry_before_prediction',
    }
    return train, validation, fields


def _prepare_base_data(dataset_path, params, model, detector, seed):
    """Resolve the original split, frozen preprocessing, and eligible domain."""
    dataset_path = Path(dataset_path)
    dataset = StencilDataset([dataset_path], detector=detector,
                             perturbation_fraction=model.config['perturbation_fraction'])
    if not torch.all(dataset.group_sizes == 5):
        raise ValueError('Initial stencil training requires complete five-row design groups.')
    train_rows, validation_rows = split_design_indices(dataset.raw_row_count, seed=seed, group_size=5)
    original_train = _group_indices_from_rows(dataset, train_rows)
    original_validation = _group_indices_from_rows(dataset, validation_rows)
    train = _dataset_tensors(dataset, original_train)
    reference_scale = initial_delta_scale(
        train['deltas'], train['mask'], floor_w=params['loss']['delta_scale_floor_w'],
    )
    # Apply once, after the floor. Fine-tuning restores this effective scale.
    scale = reference_scale * params['delta_scale_multiplier']
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Effective delta scale must be finite and positive.')
    if model.feature_mode == BEAM_MODE:
        model.input_mean[:2].copy_(train['x'].mean(0))
        std = train['x'].std(0, unbiased=False)
        model.input_scale[:2].copy_(torch.where(std > 0, std, torch.ones_like(std)))
    else:
        model.set_normalization(train['x'])
    metadata = {
        'base_data_filename': dataset_path.name, 'base_data_count': dataset.raw_row_count,
        'base_group_size': 5, 'base_group_count': len(dataset), 'base_data_sha256': _file_sha256(dataset_path),
        'split_seed': seed, 'train_indices': train_rows, 'validation_indices': validation_rows,
        'train_group_indices': original_train, 'validation_group_indices': original_validation,
        'validation_mode': 'training_monitor_only' if len(dataset) == 1 else 'held_out_designs',
        'current_round': 0,
        'delta_scale_reference_w': reference_scale,
        'delta_scale_multiplier': float(params['delta_scale_multiplier']),
        'perturbation_fraction': model.config['perturbation_fraction'],
        'reference_checkpoint': params['reference_checkpoint'],
        'reference_checkpoint_sha256': None,
        'normalization_policy': 'frozen_original_unfiltered_training_split',
        'reference_training_row_count': len(train_rows),
        'reference_validation_row_count': len(validation_rows),
    }
    if params['reference_checkpoint'] is not None:
        reference_path = Path(params['reference_checkpoint'])
        if not reference_path.is_file():
            raise FileNotFoundError(f'Reference preprocessing checkpoint is missing: {reference_path}')
        # Loading constructs a temporary network. Restore its RNG consumption
        # so fresh run3 weights still match the original seeded initialization.
        with torch.random.fork_rng(devices=[]):
            reference_model, payload = load_checkpoint(reference_path, device='cpu')
        source = payload['training_metadata']
        if not _reference_contract_matches(model, payload) or payload['detector'] != detector:
            raise ValueError('Reference checkpoint model/detector contract does not match this experiment.')
        expected = {
            'base_data_sha256': metadata['base_data_sha256'], 'base_data_count': dataset.raw_row_count,
            'base_group_size': 5, 'split_seed': seed, 'train_indices': train_rows,
            'validation_indices': validation_rows, 'train_group_indices': original_train,
            'validation_group_indices': original_validation,
            'loss_config': params['loss'], 'perturbation_fraction': model.config['perturbation_fraction'],
        }
        if source.get('current_round') != 0:
            raise ValueError('Reference preprocessing must come from a base checkpoint, not fine-tuned weights.')
        for key, value in expected.items():
            if source.get(key) != value:
                raise ValueError(f'Reference checkpoint disagrees with original data/split/settings: {key}.')
        if source.get('delta_scale_multiplier', 1.0) != params['delta_scale_multiplier']:
            raise ValueError('Reference checkpoint delta_scale_multiplier disagrees with the requested scale.')
        for key, expected_scale in (('delta_scale_reference_w', reference_scale), ('delta_scale_w', scale)):
            value = source.get(key)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not math.isclose(value, expected_scale, rel_tol=1e-12)):
                raise ValueError(f'Reference checkpoint has inconsistent {key}.')
        for name in ('input_mean', 'input_scale'):
            target = getattr(model, name)[:2] if model.feature_mode == BEAM_MODE else getattr(model, name)
            if not torch.equal(getattr(reference_model, name), target):
                raise ValueError('Reference checkpoint normalization does not match the original training split.')
            target.copy_(getattr(reference_model, name))
        # Preserve the exact stored values, not a refit on the filtered domain.
        reference_scale, scale = source['delta_scale_reference_w'], source['delta_scale_w']
        metadata.update({
            'reference_checkpoint_sha256': _file_sha256(reference_path),
            'delta_scale_reference_w': reference_scale,
            'normalization_policy': 'frozen_reference_checkpoint_original_unfiltered_training_split',
        })
    eligible_train, eligible_validation, eligibility = _eligibility_metadata(
        dataset, original_train, original_validation, params['stability_policy'], params['cavity_length_m'],
    )
    metadata.update(eligibility)
    eligible_rows = dataset.group_sizes[eligible_train]
    if params['supplemental_training_data'] is None:
        grouped_batches(eligible_rows, params['batch_size'], torch.Generator(), len(train_rows))
    return dataset, eligible_train, eligible_validation, metadata, scale


def preflight_stencil_training(dataset_path, hyperparams=None, *, detector=DEFAULT_DETECTOR,
                               model_config=None, seed=9302):
    """Read-only preparation checks; no model fitting, checkpoint, or output writes."""
    params = _training_params(hyperparams)
    with torch.random.fork_rng(devices=[]):
        model = build_stencil_predictor(model_config)
        dataset, training, validation, metadata, scale = _prepare_base_data(
            dataset_path, params, model, detector, seed,
        )
        supplemental, supplemental_metadata = _supplemental_training(
            dataset_path, dataset, params, detector,
        )
        metadata.update(supplemental_metadata)
        supplemental_groups = 0 if supplemental is None else len(supplemental)
        supplemental_rows = 0 if supplemental is None else supplemental.raw_row_count
        sizes = dataset.group_sizes[training]
        if supplemental is not None:
            sizes = torch.cat((sizes, supplemental.group_sizes))
        train_data = _dataset_tensors(dataset, training)
        if supplemental is not None:
            train_data = _concatenate([train_data, _dataset_tensors(supplemental)])
        _network_inputs(model, train_data, _dataset_tensors(dataset, validation), metadata, initialize=True)
        grouped_batches(sizes, params['batch_size'], torch.Generator(),
                        metadata['reference_training_row_count'])
    return {
        **metadata, 'delta_scale_w': scale,
        'training_group_count': len(training) + supplemental_groups,
        'validation_group_count': len(validation),
        'training_row_count': int(dataset.group_sizes[training].sum()) + supplemental_rows,
        'validation_row_count': int(dataset.group_sizes[validation].sum()),
        'input_mean': model.input_mean.tolist(), 'input_scale': model.input_scale.tolist(),
        'optimizer_updates_per_epoch': math.ceil(metadata['reference_training_row_count'] / params['batch_size']),
        'optimizer_update_count': math.ceil(metadata['reference_training_row_count'] / params['batch_size']) * params['n_epochs'],
    }


def train_base_power_predictor(dataset_path, checkpoint_path, hyperparams=None, *,
                               detector=DEFAULT_DETECTOR, model_config=None, seed=9302):
    """Train fresh weights on eligible groups, retaining the original split/budgets."""
    params = _training_params(hyperparams)
    checkpoint_path = _check_output_paths(checkpoint_path)
    torch.manual_seed(seed)
    model = build_stencil_predictor(model_config)
    dataset, train_groups, validation_groups, metadata, scale = _prepare_base_data(
        dataset_path, params, model, detector, seed,
    )
    train, validation = _dataset_tensors(dataset, train_groups), _dataset_tensors(dataset, validation_groups)
    supplemental, supplemental_metadata = _supplemental_training(
        dataset_path, dataset, params, detector,
    )
    metadata.update(supplemental_metadata)
    if supplemental is not None:
        train = _concatenate([train, _dataset_tensors(supplemental)])
    train, validation = _network_inputs(model, train, validation, metadata,
                                       cache_dir=Path(dataset_path).parent / 'features', initialize=True)
    model = model.to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    progress_write(f'Stencil base data: {len(train["x"])} eligible training groups / '
                   f'{int(train["sizes"].sum())} rows; {len(validation_groups)} eligible monitoring groups / '
                   f'{int(validation["sizes"].sum())} rows; policy {params["stability_policy"]}.')
    return _fit_model(model, train, torch.ones(len(train['x']), dtype=torch.float64), validation,
                      checkpoint_path, detector, params, metadata, seed=seed, delta_scale_w=scale,
                      reference_row_count=metadata['reference_training_row_count'])
