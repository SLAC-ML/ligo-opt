"""Evaluate frozen stencil checkpoints on separately reserved Finesse labels.

This module performs beam traces and NN inference only. It never fits weights,
selects checkpoints, solves optical powers, or calls production cost logging.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .checkpoint import load_checkpoint
from .data import DIRECTION_NAMES, StencilDataset
from .predictor import StencilPowerPredictor


DIRECTIONS = ('nominal', *DIRECTION_NAMES)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def objective_costs(powers, steps, *, power_weight=.5, perturbation_weight=.5):
    """Pure arithmetic for the existing five-point full objective.

    Invalid power predictions receive infinity. Signed differences retain their
    physical watt units; no clipping or fabricated finite cost is introduced.
    """
    powers, steps = np.asarray(powers, dtype=float), np.asarray(steps, dtype=float)
    if powers.ndim != 2 or powers.shape[1] != 5 or steps.shape != (len(powers), 2):
        raise ValueError('Expected powers[N,5] and steps[N,2].')
    if not all(np.isfinite(value) and value >= 0 for value in (power_weight, perturbation_weight)):
        raise ValueError('Objective weights must be finite and nonnegative.')
    valid = (np.isfinite(powers).all(axis=1) & (powers >= 0).all(axis=1)
             & (powers[:, 0] > 0) & np.isfinite(steps).all(axis=1) & (steps > 0).all(axis=1))
    costs = np.full(len(powers), np.inf)
    delta = powers[valid, 1:] - powers[valid, :1]
    costs[valid] = (power_weight / powers[valid, 0]
                    + perturbation_weight * (np.abs(delta) / np.repeat(steps[valid], 2, axis=1)).sum(axis=1))
    return costs


def summarize_predictions(truth, predicted, steps, native_valid, *, power_weight=.5,
                          perturbation_weight=.5, sign_threshold_w=1e-4):
    """Keep native rejections and invalid network outputs explicit."""
    truth, predicted = np.asarray(truth, dtype=float), np.asarray(predicted, dtype=float)
    native_valid = np.asarray(native_valid, dtype=bool)
    if truth.shape != predicted.shape or truth.ndim != 2 or truth.shape[1] != 5:
        raise ValueError('True and predicted powers must have matching [N,5] shapes.')
    if native_valid.shape != (len(truth),):
        raise ValueError('Native validity must have one entry per design.')
    accepted = native_valid & np.isfinite(predicted).all(axis=1)
    delta_true = truth[:, 1:] - truth[:, :1]
    delta_predicted = predicted[:, 1:] - predicted[:, :1]
    true_cost = objective_costs(truth, steps, power_weight=power_weight, perturbation_weight=perturbation_weight)
    predicted_cost = objective_costs(predicted, steps, power_weight=power_weight, perturbation_weight=perturbation_weight)
    predicted_cost[~native_valid] = np.inf
    jointly_finite = np.isfinite(true_cost) & np.isfinite(predicted_cost)
    significant = accepted[:, None] & (np.abs(delta_true) > sign_threshold_w)

    def avg(values):
        return float(np.mean(values)) if np.asarray(values).size else None

    delta_mae = avg(np.abs(delta_predicted[accepted] - delta_true[accepted]))
    zero_mae = avg(np.abs(delta_true[accepted]))
    summary = {
        'requested_design_count': len(truth), 'requested_power_label_count': int(truth.size),
        'native_trace_rejected_design_count': int((~native_valid).sum()),
        'nonfinite_network_design_count': int((native_valid & ~np.isfinite(predicted).all(axis=1)).sum()),
        'power_metric_design_count': int(accepted.sum()),
        'power_mae_w': avg(np.abs(predicted[accepted] - truth[accepted])),
        'nominal_power_mae_w': avg(np.abs(predicted[accepted, 0] - truth[accepted, 0])),
        'delta_mae_w': delta_mae, 'zero_response_delta_mae_w': zero_mae,
        'delta_to_zero_response_ratio': delta_mae / zero_mae if zero_mae else None,
        'sign_threshold_w': sign_threshold_w, 'significant_response_count': int(significant.sum()),
        'correct_response_sign_count': int((np.sign(delta_predicted[significant]) == np.sign(delta_true[significant])).sum()),
        'response_sign_accuracy': avg(np.sign(delta_predicted[significant]) == np.sign(delta_true[significant])),
        'true_finite_cost_design_count': int(np.isfinite(true_cost).sum()),
        'predicted_invalid_cost_on_true_finite_count': int((np.isfinite(true_cost) & ~np.isfinite(predicted_cost)).sum()),
        'false_feasible_cost_count': int((~np.isfinite(true_cost) & np.isfinite(predicted_cost)).sum()),
        'jointly_finite_cost_design_count': int(jointly_finite.sum()),
        'full_cost_mae': avg(np.abs(predicted_cost[jointly_finite] - true_cost[jointly_finite])),
        'full_cost_bias': avg(predicted_cost[jointly_finite] - true_cost[jointly_finite]),
        'negative_reconstructed_power_count': int((predicted[native_valid] < 0).sum()),
        'zero_power_label_count': int((truth == 0).sum()),
    }
    return summary, true_cost, predicted_cost


def _assert_unseen(test_rocs, paths, detector, fraction):
    """Reject exact/roundoff-level nominal reuse in fitting or validation data."""
    test_rocs = np.asarray(test_rocs)
    checked = []
    for path in dict.fromkeys(Path(path).resolve() for path in paths):
        if not path.is_file():
            raise FileNotFoundError(f'Cannot verify test exposure: missing {path}')
        data = StencilDataset([path], detector=detector, perturbation_fraction=fraction)
        overlaps = np.isclose(test_rocs[:, None, :], data.x.numpy()[None, :, :], rtol=0, atol=1e-8).all(axis=2)
        if overlaps.any():
            raise ValueError(f'Reserved evaluation design overlaps training/selection/feedback data: {path}')
        checked.append(path)
    return checked


def _checkpoint_data_paths(checkpoint_path, metadata):
    """Restore the independently named data directory for standard run artifacts."""
    checkpoint_path = Path(checkpoint_path).resolve()
    if checkpoint_path.parent.parent.name != 'models':
        raise ValueError('Evaluation checkpoints must live in stencil/models/runN directories.')
    root = checkpoint_path.parent.parent.parent / 'data' / checkpoint_path.parent.name
    paths = [root / metadata['base_data_filename']]
    supplement = metadata.get('supplemental_training_data')
    if supplement:
        paths.append(Path(supplement))
    paths.extend(root / f'round{number}.h5' for number in range(1, metadata['current_round'] + 1))
    expected = {root / metadata['base_data_filename']: metadata.get('base_data_sha256')}
    if supplement:
        expected[Path(supplement)] = metadata.get('supplemental_training_sha256')
    expected.update({root / f'round{number}.h5': digest
                     for number, digest in metadata.get('round_data_sha256', {}).items()})
    for path, digest in expected.items():
        if digest is not None and (not path.is_file() or _sha256(path) != digest):
            raise ValueError(f'Frozen checkpoint data provenance changed: {path}')
    return paths


def evaluate_reserved_test(test_path, model_paths, output_dir, *, manifest_path):
    """Compare frozen base/final checkpoints on the same five reserved designs.

    Labels are supplied separately: newly generated after run4 training or
    reused from run4 for run5. The driver calls this after saving the final
    run result. Output is separate from model
    selection and has no route back into fitting or PSO.
    """
    from .replenishment import validate_generated_dataset, validate_manifest
    from utils.finesse_base import gnn_base_kat

    test_path, manifest_path, output_dir = Path(test_path).resolve(), Path(manifest_path).resolve(), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f'Reserved evaluation output already exists: {output_dir}')
    if not isinstance(model_paths, dict) or not model_paths:
        raise ValueError('Supply a nonempty mapping of model labels to frozen checkpoints.')
    validate_manifest(manifest_path)
    validation = validate_generated_dataset(test_path, manifest_path, 'evaluation')
    first_path = next(iter(model_paths.values()))
    _, first_payload = load_checkpoint(first_path, device='cpu')
    detector, fraction = first_payload['detector'], first_payload['perturbation_fraction']
    data = StencilDataset([test_path], detector=detector, perturbation_fraction=fraction)
    truth, steps, rocs = np.stack([p.numpy() for p in data.row_powers]), data.step_sizes.numpy(), data.x.numpy()
    source_hashes = {str(path): _sha256(path) for path in (test_path, manifest_path)}
    summaries, power_rows, cost_rows, exposure = [], [], [], {}
    feature_caches = {}
    for label, path in model_paths.items():
        path = Path(path).resolve()
        if not isinstance(label, str) or not label:
            raise ValueError('Model labels must be nonempty strings.')
        source_hashes[str(path)] = _sha256(path)
        predictor = StencilPowerPredictor(path, device='cpu')
        _, payload = load_checkpoint(path, device='cpu')
        if predictor.detector != detector or predictor.perturbation_fraction != fraction:
            raise ValueError('Evaluation checkpoints must share detector and perturbation fraction.')
        if payload['schema_version'] == 2:
            from .features import cohort_features
            _, record = cohort_features(rocs, data.group_ids, ['evaluation']*len(data),
                payload['feature_config'], path=test_path.parent / 'features/evaluation_features.npz',
                source_hashes={'evaluation': _sha256(test_path)})
            feature_caches[label] = record
        fit_paths = _checkpoint_data_paths(path, payload['training_metadata'])
        for fit_path in fit_paths:
            name, digest = str(Path(fit_path).resolve()), _sha256(fit_path)
            if name in source_hashes and source_hashes[name] != digest:
                raise RuntimeError(f'An evaluation source changed between model comparisons: {name}')
            source_hashes[name] = digest
        checked = _assert_unseen(rocs, fit_paths, detector, fraction)
        predictions = predictor.predict_stencil_batch(rocs, gnn_base_kat)
        predicted = np.asarray([prediction.powers for prediction in predictions])
        native_valid = np.asarray([all(prediction.valid_flags) for prediction in predictions])
        metrics, true_cost, predicted_cost = summarize_predictions(truth, predicted, steps, native_valid)
        summaries.append({'model_label': label, 'checkpoint': str(path), 'checkpoint_sha256': source_hashes[str(path)], **metrics})
        exposure[label] = {'no_exact_nominal_overlap_with_fitting_or_selection_data': True,
                           'checked_data_files': [str(p) for p in checked]}
        for index in range(len(data)):
            for column, direction in enumerate(DIRECTIONS):
                power_rows.append({'model_label': label, 'design_index': index, 'direction': direction,
                    'itm_roc_m': float(rocs[index, 0]), 'etm_roc_m': float(rocs[index, 1]),
                    'true_power_w': float(truth[index, column]),
                    'predicted_power_w': float(predicted[index, column]) if native_valid[index] and np.isfinite(predicted[index, column]) else None,
                    'true_delta_w': float(truth[index, column] - truth[index, 0]),
                    'predicted_delta_w': float(predicted[index, column] - predicted[index, 0]) if native_valid[index] and np.isfinite(predicted[index, [0, column]]).all() else None,
                    'native_all_five_valid': bool(native_valid[index])})
            cost_rows.append({'model_label': label, 'design_index': index,
                'true_full_cost': float(true_cost[index]) if np.isfinite(true_cost[index]) else None,
                'predicted_full_cost': float(predicted_cost[index]) if np.isfinite(predicted_cost[index]) else None,
                'true_cost_finite': bool(np.isfinite(true_cost[index])),
                'predicted_cost_finite': bool(np.isfinite(predicted_cost[index]))})
    if any(_sha256(path) != expected for path, expected in source_hashes.items()):
        raise RuntimeError('An evaluation source changed during inference.')
    summary = {
        'purpose': ('Previously examined common development evaluation; never used for fitting, checkpoint selection, or PSO.'
                    if feature_caches else 'Reserved evaluation only; never used for fitting, checkpoint selection, or PSO.'),
        'design_count': len(data), 'power_label_count': data.raw_row_count,
        'detector': detector, 'perturbation_fraction': fraction,
        'objective': {'cost_mode': 'full', 'power_weight': .5, 'perturbation_weight': .5},
        'manifest': str(manifest_path), 'generated_dataset_validation': validation,
        'metrics': summaries, 'exposure_checks': exposure, 'feature_cache_records': feature_caches,
        'fixed_nominal_q_label_design_count': int(data.fixed_q_valid.all(dim=1).sum()),
        'source_sha256': source_hashes, 'source_artifacts_unchanged': True,
        'limitations': [('Five previously examined designs; this is a small development comparison, not a fresh final test.'
                         if feature_caches else 'Only five new designs; this is a small common test cohort.'),
                       'Validation used for selection remains separate from these labels.',
                       'Failed native traces are excluded from power metrics and counted explicitly; invalid predicted objectives are counted separately.'],
    }
    output_dir.mkdir(parents=True)
    for name, rows in (('metrics', summaries), ('powers', power_rows), ('costs', cost_rows)):
        with (output_dir / f'{name}.csv').open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with (output_dir / 'summary.json').open('x') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return output_dir / 'summary.json'
