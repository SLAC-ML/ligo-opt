"""Audit completed stencil run5 and compare ten saved base/final models.

Reads existing powers; beam traces only. No fitting, PSO or power solves.
"""
import argparse
import json

import numpy as np
import torch

from MLP.stencil.beam_run import validate_sources
from MLP.stencil.checkpoint import load_checkpoint
from MLP.stencil.evaluation import summarize_predictions
from MLP.stencil.features import BEAM_MODE
from MLP.stencil.predictor import StencilPowerPredictor
from utils.finesse_base import base_kat, gnn_base_kat
from . import stencil_checkpoint_audit as reference
from . import stencil_replenishment_checkpoint_audit as replenished
from . import stencil_scaling_checkpoint_audit as scaling
from .dataset import fingerprints, repo_path, write_csv, write_json
from .stencil_run_audit import analyze_online, read_run


def predict(predictor, groups):
    geometry = np.stack([g.features[0, :2] for g in groups])
    template = gnn_base_kat if predictor.model.feature_mode == BEAM_MODE else base_kat
    outputs = predictor.predict_stencil_batch(geometry, template)
    powers = np.asarray([p.powers for p in outputs])
    flags = np.asarray([p.valid_flags for p in outputs])
    return powers, flags


def metrics(predictor, groups):
    powers, flags = predict(predictor, groups)
    row, _, _ = summarize_predictions(np.stack([g.powers for g in groups]), powers,
        np.stack([g.steps for g in groups]), flags.all(1))
    return row, powers, flags


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='analysis/surrogate_diagnostics/outputs/stencil_run5_checkpoints')
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    output = repo_path(args.output)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    plan = validate_sources(repo_path('.'))
    runs = [read_run(f'MLP/stencil/data/run{n}') for n in range(1, 6)]
    meta = runs[-1]['metadata']
    files = meta['files']
    detector = meta['settings']['objective']['detector']
    initial = reference.load_saved_groups(repo_path(files['base_data']), detector)
    supplemental = reference.load_saved_groups(repo_path(files['supplemental_training_data']), detector)
    evaluation = reference.load_saved_groups(repo_path(files['reserved_evaluation_data']), detector)
    feedback = {run['label']: [g for n in range(1, 41) for g in reference.load_saved_groups(
        repo_path(run['metadata']['files']['round_data_template'].format(n)), detector, round_number=n)] for run in runs}
    sources = [p for n in range(1, 6) for kind in ('data', 'models')
               for p in repo_path(f'MLP/stencil/{kind}/run{n}').rglob('*') if p.is_file()]
    sources += [repo_path(files['replenishment_manifest'])]
    before = fingerprints(sources)
    records, history, _, controls = replenished.audit_replenished_checkpoints(
        meta, initial, feedback['stencil_run5'], 'stencil5', supplemental)
    if not controls['all_checks_pass'] or controls['optimizer_updates_planned_total'] != 25940:
        raise ValueError(f'Run5 checkpoint audit failed: {controls}')
    train, validation = controls['eligible_train_group_indices'], controls['eligible_validation_group_indices']
    cohorts = {'initial_train_stable': [initial[i] for i in train],
               'initial_validation_stable': [initial[i] for i in validation],
               'supplemental_training': supplemental, 'examined_evaluation': evaluation,
               **{f'{label}_feedback': groups for label, groups in feedback.items()}}
    replenished.assert_unseen_rocs(evaluation, [*initial, *supplemental,
        *[g for groups in feedback.values() for g in groups]])
    metric_rows, group_rows, delta_rows = [], [], []
    accepted_by_cohort = {name: [] for name in cohorts}
    stored = {}
    for run in runs:
        for stage in ('base', 'final'):
            f = run['metadata']['files']
            path = repo_path(f['base_checkpoint'] if stage == 'base' else f['finetune_checkpoint_template'].format(40))
            predictor = StencilPowerPredictor(path, device='cpu')
            payload = torch.load(path, map_location='cpu', weights_only=True)
            label = f"{run['label']}_{stage}"
            for name, groups in cohorts.items():
                row, powers, flags = metrics(predictor, groups)
                row.update(model_label=label, cohort=name,
                    exposure=('checkpoint_selection_holdout' if 'validation' in name else
                              'previously_examined_development_comparison' if name == 'examined_evaluation' else
                              'fitting_exposure_depends_on_model_and_cohort'))
                if name in ('initial_validation_stable', 'examined_evaluation'):
                    parts = scaling.selection_components(predictor.model, payload['training_metadata'], groups)
                    row['joint_selection_score'] = parts['nominal_loss'] + payload['training_metadata']['loss_config']['delta_weight'] * parts['delta_loss']
                metric_rows.append(row)
                good = flags.all(1) & np.isfinite(powers).all(1)
                accepted_by_cohort[name].append(good)
                stored[label, name] = powers, flags
                selected = [g for g, keep in zip(groups, good) if keep]
                if selected:
                    a, b = reference.prediction_records(selected, powers[good], flags[good],
                        {'model_label': label, 'cohort': name, 'policy': 'production'})
                    group_rows.extend(a); delta_rows.extend(b)
    common_rows = []
    for name, groups in cohorts.items():
        common = np.logical_and.reduce(accepted_by_cohort[name])
        if not common.any():
            continue
        selected = [g for g, keep in zip(groups, common) if keep]
        for (label, cohort), (powers, flags) in stored.items():
            if cohort != name:
                continue
            row, _, _ = summarize_predictions(np.stack([g.powers for g in selected]), powers[common],
                np.stack([g.steps for g in selected]), flags[common].all(1))
            common_rows.append(dict(model_label=label, cohort=name, **row))
    online, online_rows, online_rounds = {}, [], []
    for run in runs:
        rows, rounds, summary = analyze_online(run)
        online[run['label']] = summary
        online_rows.extend(rows); online_rounds.extend(rounds)
    evolution = []
    for n, group in enumerate(feedback['stencil_run5'], 1):
        for stage, checkpoint_round in (('pre', n-1), ('post', n), ('final', 40)):
            path = repo_path(files['base_checkpoint'] if checkpoint_round == 0 else
                            files['finetune_checkpoint_template'].format(checkpoint_round))
            row, _, _ = metrics(StencilPowerPredictor(path, device='cpu'), [group])
            evolution.append(dict(round=n, stage=stage, checkpoint_round=checkpoint_round, **row))
    if fingerprints(sources) != before:
        raise RuntimeError('A production source changed during audit.')
    retained = min((v['best_true_full_cost'], label, v['best_true_full_cost_round']) for label, v in online.items())
    output.mkdir(parents=True)
    write_json(output/'summary.json', {'controls': controls, 'cohort_metrics': metric_rows,
        'common_finite_cohort_metrics': common_rows, 'online': online,
        'retained_best': dict(true_full_cost=retained[0], run_label=retained[1], round=retained[2]),
        'initial_feature_mode': plan['feature_mode'], 'source_sha256': before,
        'source_hashes_before_and_after_equal': True,
        'raw_all_100_beam_outputs_available': False,
        'notes': ['Beam inputs are unavailable outside the all-five feature domain.',
                  'Validation selected checkpoints; five reused evaluation designs are a small examined development cohort.',
                  'Online comparisons use different adaptive locations and one seed schedule.']})
    for name, rows in [('checkpoint_audit',records), ('training_history',history),
                       ('cohort_metrics',metric_rows), ('common_finite_cohort_metrics',common_rows),
                       ('cohort_groups',group_rows), ('cohort_deltas',delta_rows),
                       ('online_rows',online_rows), ('online_rounds',online_rounds), ('feedback_pre_post',evolution)]:
        write_csv(output/f'{name}.csv', rows)
    print(json.dumps({'output': str(output), 'all_checks_pass': controls['all_checks_pass']}))


if __name__ == '__main__':
    main()
