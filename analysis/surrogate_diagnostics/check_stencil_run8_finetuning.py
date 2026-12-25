"""Repeat run8 round 1 with observation only; preserve production artifacts.

Uses the production data assembly and training function without changing their
settings or checkpoint-selection schedule. A temporary optimizer-step observer
records dropout-off predictions at epoch 0 and after every complete epoch.
The cached Finesse grid is development evidence, never a training target.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
import torch

from MLP.stencil import finetune, training
from MLP.stencil.checkpoint import load_checkpoint
from MLP.stencil.evaluation import objective_costs
from MLP.stencil.losses import GroupedStencilLoss
from MLP.stencil.model import decode_outputs
from utils.cavity_stability import stable_stencil_mask


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / 'analysis/surrogate_diagnostics/outputs/stencil_run8_finetune_check'
DEFAULT_REPORT = ROOT / 'analysis/surrogate_diagnostics/STENCIL_RUN8_FINETUNE_CHECK.html'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes():
    paths = set()
    for directory in (ROOT / 'MLP/stencil/data/run8', ROOT / 'MLP/stencil/models/run8'):
        paths.update(path.resolve() for path in directory.rglob('*') if path.is_file())
    for name in ('training.py', 'finetune.py', 'data.py', 'losses.py', 'model.py', 'checkpoint.py'):
        paths.add(ROOT / 'MLP/stencil' / name)
    paths.add(Path(__file__).resolve())
    return {str(path): sha256(path) for path in sorted(paths)}


def cost_parts(nominal, deltas, steps):
    nominal = np.asarray(nominal, dtype=float).reshape(-1)
    deltas = np.asarray(deltas, dtype=float)
    steps = np.asarray(steps, dtype=float)
    powers = np.column_stack((nominal, nominal[:, None] + deltas))
    costs = objective_costs(powers, steps)
    return .5 / nominal, .5 * (np.abs(deltas) / np.repeat(steps, 2, axis=1)).sum(axis=1), costs


def point_truth(data, index):
    nominal = data['y'][index].expm1().item()
    deltas = data['deltas'][index].numpy()
    steps = data['steps'][index].numpy()
    power, response, cost = cost_parts([nominal], deltas[None], steps[None])
    return {'params': data['x'][index].tolist(), 'nominal_power': nominal,
            'deltas': deltas.tolist(), 'power_cost': float(power[0]),
            'response_cost': float(response[0]), 'cost': float(cost[0])}


def predict(model, data, criterion):
    device = next(model.parameters()).device
    outputs = model(data['x'].to(device)).cpu()
    log_power, deltas = decode_outputs(outputs)
    nominal, delta = log_power.expm1().numpy()[:, 0], deltas.numpy()
    components = criterion.components(outputs, data['y'], data['deltas'], data['mask'])
    power_cost, response_cost, cost = cost_parts(nominal, delta, data['steps'].numpy())
    return {'nominal': nominal, 'deltas': delta, 'power_cost': power_cost,
            'response_cost': response_cost, 'cost': cost,
            'losses': components['total_loss'].numpy()}


def local_grid(record, sources):
    manifest = json.loads((ROOT / 'MLP/stencil/data/run8/experiment_manifest.json').read_text())
    path = Path(manifest['diagnostic_grid']['path'])
    sources[str(path)] = sha256(path)
    if sources[str(path)] != manifest['diagnostic_grid']['sha256']:
        raise ValueError('Cached Finesse map differs from the run8 manifest.')
    with np.load(path, allow_pickle=False) as cache:
        itm, etm = cache['ITM_ROC_List'], cache['ETM_ROC_List']
        costs, completed = cache['cost_grid'], cache['completed_grid']
        settings = json.loads(str(cache['cost_settings']))
        if settings != {'cost_mode': 'full', 'full_perturbation_weight': .5,
                        'full_power_weight': .5, 'roc_perturbation_percent': .0033}:
            raise ValueError('Cached-map objective differs from run8.')
        lower, upper = np.array(record['local_bounds']['lower']), np.array(record['local_bounds']['upper'])
        i = np.flatnonzero((itm >= lower[0]) & (itm <= upper[0]))
        e = np.flatnonzero((etm >= lower[1]) & (etm <= upper[1]))
        a, b = np.meshgrid(itm[i], etm[e], indexing='ij')
        coords = np.column_stack((a.ravel(), b.ravel()))
        truth = costs[np.ix_(i, e)].copy()
        valid = (completed[np.ix_(i, e)] & np.isfinite(truth)
                 & stable_stencil_mask(coords).reshape(truth.shape))
        truth[~valid] = np.nan
        return itm[i].copy(), etm[e].copy(), coords, truth


def same_numpy_state(left, right):
    return left[0] == right[0] and np.array_equal(left[1], right[1]) and left[2:] == right[2:]


def run_check(output_dir=DEFAULT_OUTPUT, report_path=DEFAULT_REPORT):
    output_dir, report_path = Path(output_dir).resolve(), Path(report_path).resolve()
    if output_dir.exists() or report_path.exists():
        raise FileExistsError('Choose new output and report paths; existing files are preserved.')
    production = ROOT / 'MLP/stencil'
    if output_dir.is_relative_to(production) or report_path.is_relative_to(production):
        raise ValueError('Diagnostic outputs must be outside production model/data directories.')
    data_dir, models_dir = production / 'data/run8', production / 'models/run8'
    sources = source_hashes()
    record = json.loads((data_dir / 'acquisition/round1.json').read_text())
    saved_path = models_dir / 'stencil_predictor_finetuned_round1.pt'
    saved_model, saved = load_checkpoint(saved_path, device='cpu')
    settings = saved['training_metadata']['hyperparams']
    itm, etm, grid_coords, grid_truth = local_grid(record, sources)
    for path in (Path(settings['reference_checkpoint']), Path(settings['supplemental_training_data'])):
        sources[str(path)] = sha256(path)
    output_dir.mkdir(parents=True)
    snapshots_dir = output_dir / 'epoch_models'
    snapshots_dir.mkdir()
    evidence = {'round': 1, 'training_settings': settings,
                'production_eligible_epochs': [1, 5, 10, 15, 20],
                'sources': sources, 'epochs': [], 'truth': {},
                'new_finesse_evaluations': 0, 'new_pso_searches': 0,
                'grid_use': 'previously examined development evidence; no fitting or selection',
                'selection_unchanged': True, 'observer_preserved_rng_and_model_modes': True}
    grid_predictions = []
    original_fit = training._fit_model

    def observed_fit(model, train, weights, validation, checkpoint_path, detector, params,
                     metadata, *, seed, delta_scale_w, reference_row_count=None):
        if len(train['x']) != 81 or len(validation['x']) != 15:
            raise AssertionError('Unexpected round-1 data assembly.')
        indices = {}
        for name, coords in (('incumbent', record['incumbent_before']['params']),
                             ('candidate', record['params'])):
            matches = torch.isclose(train['x'], torch.tensor(coords, dtype=torch.float64),
                                    rtol=0, atol=1e-8).all(dim=1).nonzero().flatten()
            if len(matches) != 1:
                raise AssertionError(f'Expected exactly one {name} design in training.')
            indices[name] = int(matches.item())
            evidence['truth'][name] = point_truth(train, indices[name])
        candidate_index = indices['candidate']
        if candidate_index != 80 or weights[candidate_index] != 100 or not (weights[:80] == 1).all():
            raise AssertionError('Feedback weighting or ordering differs from run8.')
        np.testing.assert_allclose(evidence['truth']['candidate']['cost'], record['finesse_reference_cost'],
                                   rtol=0, atol=1e-14)
        np.testing.assert_allclose(evidence['truth']['incumbent']['cost'],
                                   record['incumbent_before']['finesse_reference_cost'], rtol=0, atol=1e-14)
        criterion = GroupedStencilLoss(params['loss'], delta_scale_w=delta_scale_w)
        device = next(model.parameters()).device
        evidence['device'] = str(device)
        evidence['torch_version'] = str(torch.__version__)
        evidence['cuda_device'] = torch.cuda.get_device_name(device) if device.type == 'cuda' else None
        evidence['cohort_counts'] = {'training_designs': len(train['x']),
                                     'validation_designs': len(validation['x']), 'newest_designs': 1}
        evidence['seed'] = seed
        updates_per_epoch = math.ceil(reference_row_count / params['batch_size'])
        evidence['optimizer_steps_per_epoch'] = updates_per_epoch
        if updates_per_epoch != 13:
            raise AssertionError('Round 1 must retain 13 optimizer steps per epoch.')
        grid_tensor = torch.tensor(grid_coords, dtype=torch.float64, device=device)

        def observe(epoch):
            modes = [(module, module.training) for module in model.modules()]
            rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                   torch.cuda.get_rng_state_all() if device.type == 'cuda' else [])
            model.eval()
            try:
                with torch.inference_mode():
                    predicted = predict(model, train, criterion)
                    validated = predict(model, validation, criterion)
                    sizes = train['sizes'].numpy()
                    validation_sizes = validation['sizes'].numpy()
                    row = {'epoch': epoch,
                           'production_eligible': epoch in evidence['production_eligible_epochs'],
                           'validation_score': float(np.average(validated['losses'], weights=validation_sizes)),
                           'training_score': float((predicted['losses'] * sizes * weights.numpy()).sum() / sizes.sum()),
                           'newest_loss': float(predicted['losses'][candidate_index]),
                           'incumbent_loss': float(predicted['losses'][indices['incumbent']]), 'points': {}}
                    for name, index in indices.items():
                        truth = evidence['truth'][name]
                        row['points'][name] = {
                            'nominal_power': float(predicted['nominal'][index]),
                            'deltas': predicted['deltas'][index].tolist(),
                            'power_cost': float(predicted['power_cost'][index]),
                            'response_cost': float(predicted['response_cost'][index]),
                            'cost': float(predicted['cost'][index]),
                            'nominal_abs_error': float(abs(predicted['nominal'][index] - truth['nominal_power'])),
                            'response_mae': float(np.mean(np.abs(predicted['deltas'][index] - truth['deltas']))),
                            'cost_abs_error': float(abs(predicted['cost'][index] - truth['cost']))}
                    row['candidate_ranked_better'] = row['points']['candidate']['cost'] < row['points']['incumbent']['cost']
                    log_power, delta = decode_outputs(model(grid_tensor).cpu())
                    _, _, grid_cost = cost_parts(log_power.expm1().numpy()[:, 0], delta.numpy(),
                                                  np.abs(grid_coords) * .0033)
                    grid_cost = grid_cost.reshape(grid_truth.shape)
                    grid_cost[~np.isfinite(grid_truth)] = np.nan
                    grid_predictions.append(grid_cost)
                    valid = np.isfinite(grid_truth) & np.isfinite(grid_cost)
                    true_values, pred_values = grid_truth[valid], grid_cost[valid]
                    ranks_true = np.argsort(np.argsort(true_values))
                    ranks_pred = np.argsort(np.argsort(pred_values))
                    argmin = np.argmin(np.where(valid, grid_cost, np.inf))
                    row['local_grid'] = {
                        'mae': float(np.mean(np.abs(true_values - pred_values))),
                        'spearman': float(np.corrcoef(ranks_true, ranks_pred)[0, 1]),
                        'predicted_min_true_cost': float(grid_truth.flat[argmin]),
                        'valid_points': int(valid.sum())}
                torch.save({'epoch': epoch, 'model_config': dict(model.config),
                            'state_dict': {key: value.detach().cpu().clone()
                                           for key, value in model.state_dict().items()}},
                           snapshots_dir / f'epoch{epoch:02}.pt')
                evidence['epochs'].append(row)
            finally:
                for module, mode in modes:
                    module.training = mode
            if (random.getstate() != rng[0] or not same_numpy_state(np.random.get_state(), rng[1])
                    or not torch.equal(torch.get_rng_state(), rng[2])
                    or any(not torch.equal(a, b) for a, b in zip(torch.cuda.get_rng_state_all(), rng[3]))):
                raise AssertionError('Observation changed a random-number state.')
            print(f"Observed pass {epoch:02}: new point cost {row['points']['candidate']['cost']:.9f}; "
                  f"best-known point cost {row['points']['incumbent']['cost']:.9f}", flush=True)

        observe(0)
        calls = 0
        original_step = torch.optim.AdamW.step

        def observed_step(optimizer, *args, **kwargs):
            nonlocal calls
            result = original_step(optimizer, *args, **kwargs)
            calls += 1
            if calls % updates_per_epoch == 0:
                observe(calls // updates_per_epoch)
            return result

        with patch.object(torch.optim.AdamW, 'step', observed_step):
            original_fit(model, train, weights, validation, checkpoint_path, detector, params, metadata,
                         seed=seed, delta_scale_w=delta_scale_w, reference_row_count=reference_row_count)
        if calls != 20 * updates_per_epoch or len(evidence['epochs']) != 21:
            raise AssertionError('Incomplete repeated training round.')

    try:
        with patch.object(finetune, '_fit_model', observed_fit), \
                patch('finesse.Model.run', side_effect=AssertionError('New Finesse simulations are forbidden here.')):
            checkpoint = finetune.run_finetune(
                data_dir, models_dir / 'base_500_stencil.pt',
                str(output_dir / 'repeated_round{}.pt'), current_round=1,
                finetune_weight=100, hyperparams=settings)
    finally:
        current_sources = source_hashes()
        preserved = all(Path(path).is_file() and sha256(path) == digest for path, digest in sources.items())
        preserved = preserved and all(sources.get(path) == digest for path, digest in current_sources.items())
        evidence['source_artifacts_preserved'] = preserved
        if not preserved:
            raise AssertionError('A protected production artifact changed during the diagnostic.')

    repeated_model, repeated = load_checkpoint(checkpoint + '.pt', device='cpu')
    differences = [(saved_model.state_dict()[key] - value).abs().max().item()
                   for key, value in repeated_model.state_dict().items()]
    max_difference = max(differences)
    history_differences = []
    for old_row, new_row in zip(saved['training_metadata']['history'], repeated['training_metadata']['history']):
        for key, value in old_row.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value is not None:
                history_differences.append(abs(value - new_row[key]))
    evidence['selected_epoch'] = repeated['training_metadata']['best_epoch']
    evidence['original_selected_epoch'] = saved['training_metadata']['best_epoch']
    evidence['exact_replay'] = {
        'selected_weights_equal': max_difference == 0,
        'max_abs_parameter_difference': max_difference,
        'history_max_abs_difference': max(history_differences),
        'history_lengths_equal': len(saved['training_metadata']['history']) == len(repeated['training_metadata']['history'])}
    selected = evidence['epochs'][evidence['selected_epoch']]
    baseline = evidence['epochs'][0]
    evidence['summary'] = {
        'correct_ranking_epochs': [row['epoch'] for row in evidence['epochs'] if not row['candidate_ranked_better']],
        'best_candidate_cost_epoch': min(evidence['epochs'], key=lambda row: row['points']['candidate']['cost_abs_error'])['epoch'],
        'best_incumbent_cost_epoch': min(evidence['epochs'], key=lambda row: row['points']['incumbent']['cost_abs_error'])['epoch'],
        'best_validation_epoch_including_zero': min(
            [row for row in evidence['epochs'] if row['epoch'] == 0 or row['production_eligible']],
            key=lambda row: row['validation_score'])['epoch'],
        'selected_candidate_cost_error_better_than_start': selected['points']['candidate']['cost_abs_error'] < baseline['points']['candidate']['cost_abs_error'],
        'selected_incumbent_cost_error_better_than_start': selected['points']['incumbent']['cost_abs_error'] < baseline['points']['incumbent']['cost_abs_error'],
        'selected_validation_better_than_start': selected['validation_score'] < baseline['validation_score']}
    (output_dir / 'evidence.json').write_text(json.dumps(evidence, indent=2, allow_nan=False) + '\n')
    np.savez_compressed(output_dir / 'local_maps.npz', itm_axis=itm, etm_axis=etm,
                        truth_cost=grid_truth, predicted_costs=np.array(grid_predictions), epochs=np.arange(21))
    rows = []
    for row in evidence['epochs']:
        for name, point in row['points'].items():
            rows.append({'pass': row['epoch'], 'point': name, 'selected': row['epoch'] == evidence['selected_epoch'],
                         'production_eligible': row['production_eligible'],
                         'actual_finesse_cost': evidence['truth'][name]['cost'],
                         **{key: value for key, value in point.items() if key != 'deltas'},
                         'validation_score': row['validation_score'],
                         'correct_point_ranking': not row['candidate_ranked_better']})
    with (output_dir / 'epoch_predictions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    from analysis.surrogate_diagnostics.stencil_run8_finetune_report import build_report
    build_report(output_dir, report_path)
    print(json.dumps({'report': str(report_path), 'output': str(output_dir),
                      'exact_replay': evidence['exact_replay'], 'summary': evidence['summary']}, indent=2))
    return evidence


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--report', type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    run_check(args.output_dir, args.report)
