"""Read-only trajectory audit of stencil run4's stable-data replenishment.

Reconstruct saved online costs and verify frozen training controls. No optical
model evaluation, model fitting, optimizer search, or production log writes run.
"""

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch

from MLP.stencil.replenishment import (
    role_rocs, validate_generated_dataset, validate_manifest,
)
from .dataset import fingerprints, repo_path, write_csv, write_json
from .saved_artifacts import restricted_graph_readers
from .stencil_run_audit import analyze_online, compare_controls, read_run, saved_scale_controls
from .stencil_stability_run_audit import (
    _raw_base_geometry, checkpoint_paths, make_plots as reference_plots, strict_geometry_mask,
    verify_eligibility,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalized_training_settings(settings):
    """Remove only replenishment identifiers and equivalent explicit weighting."""
    settings = copy.deepcopy(settings)
    settings.pop('finetune_weight', None)
    settings.pop('finetune_weight_mode', None)
    for stage in ('base', 'finetune'):
        settings[stage].pop('supplemental_training_data', None)
    return settings


def comparison_metrics(target, reference):
    keys = ('best_true_full_cost', 'true_full_cost_mean', 'median_true_full_cost', 'last_true_full_cost',
            'nominal_power_mae', 'delta_mae', 'full_cost_mae', 'perturbation_cost_mae')
    return {
        'percent_change_run4_relative_to_reference': {
            key: 100 * (target[key] / reference[key] - 1) for key in keys if reference.get(key)
        },
        'online_comparison_is_paired': False,
        'interpretation': 'Each adaptive run selects its own designs. Changes in online errors combine location and prediction quality; use shared-label cohorts for accuracy comparisons.',
    }


def verify_stage_counts(training, number):
    """Preserve the original reference update count while fitting extra groups."""
    reference_rows = 400 + 5 * number
    steps = math.ceil(reference_rows / 32)
    epochs = 1000 if number == 0 else 20
    expected = {
        'reference_training_row_count': reference_rows,
        'reference_validation_row_count': 100,
        'training_row_count': 400 + 5 * number,
        'training_group_count': 80 + number,
        'validation_row_count': 75,
        'validation_group_count': 15,
        'optimizer_updates_per_epoch': steps,
        'optimizer_update_count': steps * epochs,
        'supplemental_training_group_count': 17,
        'supplemental_training_row_count': 85,
    }
    for key, value in expected.items():
        require(training.get(key) == value, f'Run4 stage {number} disagrees with planned {key}.')
    return reference_rows, steps


def audit_controls(target, reference, hashes):
    """Verify every run4 stage, the new labels, and separation of test roles."""
    pair = compare_controls([target, reference])
    for key in ('base_data_sha256', 'initial_samples_sha256', 'initial_graph_count', 'split_seed',
                'train_indices', 'validation_indices', 'delta_scale_w', 'delta_scale_multiplier',
                'delta_scale_reference_w', 'loss_config', 'checkpoint_selection', 'pso_settings',
                'objective_settings', 'model_config', 'state_floating_dtypes', 'planned_round_count'):
        require(pair['matches'][key], f'Run4 changed non-replenishment control {key}.')
    for label, values in pair['runs'].items():
        require(values['base_hash_matches_checkpoint'] and values['base_hash_matches_metadata'],
                f'Original data provenance differs in {label}.')
    files, settings = target['metadata']['files'], target['metadata']['settings']
    require(normalized_training_settings(settings['training']) == normalized_training_settings(reference['metadata']['settings']['training']),
            'Run4 changes a training hyperparameter beyond supplementation and explicit equivalent weight.')
    require(settings['training']['finetune_weight'] == 100, 'Run4 must explicitly preserve feedback weight 100.')
    require(settings['pso']['round_seeds'] == list(range(1730, 1770)), 'PSO schedule changed.')
    manifest_path = repo_path(files['replenishment_manifest'])
    manifest = validate_manifest(manifest_path)
    supplement_path = repo_path(files['supplemental_training_data'])
    test_path = repo_path(files['reserved_evaluation_data'])
    supplemental_validation = validate_generated_dataset(supplement_path, manifest_path, 'training')
    test_validation = validate_generated_dataset(test_path, manifest_path, 'evaluation')
    require((supplemental_validation['design_count'], test_validation['design_count']) == (17, 5),
            'Unexpected supplemental training/test counts.')
    train_rocs, test_rocs = role_rocs(manifest, 'training'), role_rocs(manifest, 'evaluation')
    require(not np.isclose(train_rocs[:, None], test_rocs[None], rtol=0, atol=1e-9).all(2).any(),
            'Training and reserved evaluation geometry overlap.')
    geometry, powers = _raw_base_geometry(target)
    stable, g = strict_geometry_mask(geometry, settings['objective']['cavity_length_m'])
    base_payload = torch.load(checkpoint_paths(target)[0], map_location='cpu', weights_only=True)
    reference_payload = torch.load(checkpoint_paths(reference)[0], map_location='cpu', weights_only=True)
    base, old = base_payload['training_metadata'], reference_payload['training_metadata']
    for key in ('base_data_sha256', 'split_seed', 'train_indices', 'validation_indices',
                'train_group_indices', 'validation_group_indices', 'loss_config', 'checkpoint_selection',
                'eligible_train_group_indices', 'eligible_validation_group_indices',
                'reference_checkpoint', 'reference_checkpoint_sha256', 'normalization_policy'):
        require(base[key] == old[key], f'Original stable control changed: {key}.')
    require(saved_scale_controls(base) == saved_scale_controls(old), 'Run4 response scales changed.')
    require(base['supplemental_training_sha256'] == hashes[str(supplement_path)], 'Supplement hash differs.')
    require(base['supplemental_manifest_sha256'] == hashes[str(manifest_path)], 'Manifest hash differs.')
    for name in ('input_mean', 'input_scale'):
        require(torch.equal(base_payload['state_dict'][name], reference_payload['state_dict'][name]),
                f'Run4 preprocessing changed: {name}.')
    stages = []
    for number, path in enumerate(checkpoint_paths(target)):
        payload = torch.load(path, map_location='cpu', weights_only=True)
        t = payload['training_metadata']
        require(t['current_round'] == number, 'Checkpoint stage numbering differs.')
        verify_eligibility(t, stable)
        verify_stage_counts(t, number)
        require(payload['model_config'] == reference_payload['model_config'], 'Architecture differs.')
        require(all(value.dtype == torch.float64 for value in payload['state_dict'].values() if value.is_floating_point()),
                'Floating state precision changed.')
        for key in ('stability_policy', 'cavity_length_m', 'train_indices', 'validation_indices',
                    'loss_config', 'checkpoint_selection', 'reference_checkpoint', 'reference_checkpoint_sha256',
                    'normalization_policy', 'supplemental_training_data', 'supplemental_training_sha256',
                    'supplemental_training_group_ids', 'supplemental_training_nominal_rocs',
                    'supplemental_manifest_path', 'supplemental_manifest_sha256'):
            require(t[key] == base[key], f'Frozen control changed at stage {number}: {key}.')
        require(np.allclose(t['supplemental_training_nominal_rocs'], train_rocs, rtol=0, atol=1e-9),
                'Supplemental membership differs from preassigned training geometry.')
        require(saved_scale_controls(t) == saved_scale_controls(base), 'Frozen response scales changed.')
        for name in ('input_mean', 'input_scale'):
            require(torch.equal(payload['state_dict'][name], base_payload['state_dict'][name]),
                    f'Normalization changed at stage {number}.')
        expected_params = settings['training']['base' if number == 0 else 'finetune']
        require(t['hyperparams'] == expected_params, 'Saved training hyperparameters differ from run metadata.')
        if number:
            previous = checkpoint_paths(target)[number - 1]
            require(t['previous_checkpoint_filename'] == previous.name, 'Checkpoint chain differs.')
            require(t['base_checkpoint_sha256'] == hashes[str(checkpoint_paths(target)[0])], 'Base checkpoint hash differs.')
            require(t['newest_round_weight'] == 100, 'Newest feedback weight differs.')
            require(t['replay_rounds'] == list(range(1, number)), 'Replay rounds differ.')
            for r in range(1, number + 1):
                key = str(r)
                require(t['round_data_sha256'][key] == hashes[str(target['root'] / f'round{r}.h5')], 'Feedback source changed.')
                require(t['round_data_counts'][key] == t['round_eligible_data_counts'][key] == 5, 'Feedback row counts differ.')
                require(t['round_stability_eligibility'][key]['stability_mask'] == [True], 'Feedback geometry is ineligible.')
        stages.append({'checkpoint_round': number, 'path': str(path), 'best_epoch': t['best_epoch'],
                       'best_selection_score': t['best_selection_score'], 'training_rows': t['training_row_count'],
                       'training_designs': t['training_group_count'], 'validation_designs': t['validation_group_count'],
                       'reference_training_rows': t['reference_training_row_count'],
                       'optimizer_updates_per_epoch': t['optimizer_updates_per_epoch'],
                       'optimizer_update_count': t['optimizer_update_count'],
                       'supplemental_training_designs': 17, 'supplemental_training_hash_verified': True,
                       'fixed_validation_and_preprocessing_verified': True,
                       'delta_scale_w': t['delta_scale_w'], 'newest_round_weight': t.get('newest_round_weight')})
    evaluation_summary_path = repo_path(files['reserved_evaluation_directory']) / 'summary.json'
    evaluation = json.loads(evaluation_summary_path.read_text())
    require(evaluation['design_count'] == 5 and evaluation['power_label_count'] == 25,
            'Saved reserved evaluation count differs.')
    require(len(evaluation['metrics']) == 8, 'Reserved evaluation must compare all eight saved base/final checkpoints.')
    require(all(value['no_exact_nominal_overlap_with_fitting_or_selection_data']
                for value in evaluation['exposure_checks'].values()), 'Reserved test overlap is recorded.')
    for name, digest in evaluation['source_sha256'].items():
        require(str(repo_path(name)) in hashes and hashes[str(repo_path(name))] == digest,
                f'Saved reserved evaluation source differs: {name}')
    return {
        'paired_run3_controls': pair,
        'all_41_checkpoint_stages_verified': True,
        'non_intervention_training_settings_match_run3': True,
        'original_data_split_and_eligible_validation_match_run3': True,
        'all_stage_input_normalization_exactly_frozen': True,
        'all_stage_response_scales_exactly_frozen': True,
        'all_stage_original_splits_and_masks_verified': True,
        'all_stage_supplemental_membership_and_source_hashes_verified': True,
        'total_optimizer_updates': sum(row['optimizer_update_count'] for row in stages),
        'base_group_count': len(stable), 'eligible_original_training_group_count': 63,
        'supplemental_training_group_count': 17, 'eligible_training_group_count': 80,
        'eligible_validation_group_count': 15, 'reserved_test_group_count': 5,
        'supplemental_dataset': supplemental_validation, 'reserved_test_dataset': test_validation,
        'reserved_test_exposure_checks_verified': True,
        'reserved_test_labels_used_by_training_or_selection': False,
        'test_generation_timing_evidence': 'Driver generates tests after final_result is saved; separate role manifests and all saved checkpoint fitting memberships are verified. Filesystem timestamps are not treated as proof of execution history.',
        'stable_original_zero_power_rows_retained': int(((powers == 0) & stable[:, None]).sum()),
        'eligible_original_all_five_g_range': [float(g[stable].min()), float(g[stable].max())],
        'input_mean': base_payload['state_dict']['input_mean'].tolist(),
        'input_scale': base_payload['state_dict']['input_scale'].tolist(),
        **saved_scale_controls(base),
    }, stages


def source_paths(runs):
    paths = set()
    for run in runs:
        for kind in ('data', 'models'):
            directory = repo_path(f'MLP/stencil/{kind}/{run["root"].name}')
            paths.update(path for path in directory.rglob('*') if path.is_file())
    target_files = runs[-1]['metadata']['files']
    paths.add(repo_path(target_files['replenishment_manifest']))
    evaluation_summary = json.loads((repo_path(target_files['reserved_evaluation_directory']) / 'summary.json').read_text())
    paths.update(repo_path(path) for path in evaluation_summary['source_sha256'])
    return sorted(paths)


def make_plots(output, all_rounds, all_rows, labels):
    """Keep run colors consistent when response baselines add extra curves."""
    reference_plots(output, all_rounds, all_rows, labels)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for index, label in enumerate(labels):
        rows = [row for row in all_rounds if row['run_label'] == label]
        x, color, short = [row['round'] for row in rows], f'C{index}', label.replace('stencil_run', 'Run')
        for axis, key in zip(axes.flat, ('true_total_cost', 'cumulative_best_true_full_cost',
                                         'nominal_power_error', 'delta_mae')):
            axis.plot(x, [row[key] for row in rows], color=color, label=short)
        axes[1, 1].plot(x, [row['zero_response_delta_mae'] for row in rows], '--', color=color,
                        alpha=.55, label=f'{short} zero response')
    for axis, title in zip(axes.flat, ('Finesse-verified online full cost', 'Cumulative best verified cost',
                                      'Original nominal error [W]', 'Original response MAE [W]')):
        axis.set(title=title, xlabel='Round')
        axis.grid(alpha=.2)
        axis.legend(fontsize=8, ncol=2 if axis is axes[1, 1] else 1)
    axes[1, 1].set_yscale('log')
    fig.savefig(output / 'online_cost_power.png', dpi=170)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    output = repo_path(args.output)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite analysis output {output}')
    runs = [read_run(f'MLP/stencil/data/run{number}') for number in (1, 2, 3, 4)]
    sources = source_paths(runs)
    hashes = fingerprints(sources)
    online, all_rows, all_rounds = {}, [], []
    for run in runs:
        rows, rounds, summary = analyze_online(run)
        online[run['label']] = summary
        all_rows.extend(rows)
        all_rounds.extend(rounds)
    with restricted_graph_readers():
        controls, stages = audit_controls(runs[-1], runs[-2], hashes)
    comparisons = {label: comparison_metrics(online['stencil_run4'], values)
                   for label, values in online.items() if label != 'stencil_run4'}
    target_rounds = [row for row in all_rounds if row['run_label'] == 'stencil_run4']
    require(len(target_rounds) == 40 and all(row['all_five_geometrically_stable'] and row['valid_fixed_q']
                                          for row in target_rounds), 'Run4 feedback must be complete, stable, fixed-q stencils.')
    require(fingerprints(sources) == hashes, 'A saved source changed during analysis.')
    retained = min((values['best_true_full_cost'], label, values['best_true_full_cost_round'])
                   for label, values in online.items())
    summary = {
        'online': online, 'comparisons': comparisons, 'controls': controls,
        'retained_best': {'run_label': retained[1], 'round': retained[2], 'true_full_cost': retained[0],
                          'record': online[retained[1]]['best_round_record']},
        'run4_all_200_feedback_geometries_stable': True,
        'run4_all_200_feedback_graphs_match_original_powers_and_steps': True,
        'source_hashes_before_and_after_equal': True, 'source_sha256': hashes,
        'limitations': ['Online errors use different adaptively selected designs, not a paired pointwise benchmark.',
                        'Run4 adds new stable coverage while holding loss, original preprocessing, validation membership and optimizer update budget fixed. One seed schedule cannot establish a general causal effect.',
                        'Checkpoint controls verify saved metadata and data membership, not a complete replay of execution history.',
                        'Geometric stability does not guarantee successful locking or high power.',
                        'All observed online true responses are negative; always predicting a negative sign is a perfect sign-only baseline.',
                        'The five reserved test designs are a small geometry-selected cohort, not an independent random population sample.'],
    }
    output.mkdir(parents=True)
    write_json(output / 'summary.json', summary)
    write_json(output / 'controls.json', controls)
    write_csv(output / 'online_rows.csv', all_rows)
    write_csv(output / 'online_rounds.csv', all_rounds)
    write_csv(output / 'checkpoint_stages.csv', stages)
    keys = ('round_count', 'best_true_full_cost', 'best_true_full_cost_round', 'true_full_cost_mean',
            'median_true_full_cost', 'last_true_full_cost', 'power_mae', 'nominal_power_mae', 'delta_mae',
            'zero_response_delta_mae_w', 'delta_mae_divided_by_zero_response_mae', 'full_cost_mae',
            'perturbation_cost_mae', 'optimistic_cost_groups', 'median_true_to_predicted_cost_ratio',
            'all_five_geometrically_stable_groups')
    write_csv(output / 'comparison_metrics.csv', [{'run_label': label, **{key: values[key] for key in keys}}
                                               for label, values in online.items()])
    make_plots(output, all_rounds, all_rows, list(online))
    print(json.dumps({'output': str(output), 'comparisons': comparisons, 'retained_best': summary['retained_best'],
                      'total_optimizer_updates': controls['total_optimizer_updates']}, allow_nan=False))


if __name__ == '__main__':
    main()
