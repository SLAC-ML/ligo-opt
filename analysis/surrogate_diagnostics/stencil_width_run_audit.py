"""Audit completed stencil run6 against the two-input run4 width baseline.

Reads saved labels/checkpoints and the existing Finesse cost grid. Runs frozen
NN inference and native beam guards only; no training, PSO, power solves or
production cost logging. Historical artifacts are fingerprinted before/after.
"""

import argparse
import copy
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from MLP.stencil.checkpoint import load_checkpoint
from MLP.stencil.evaluation import objective_costs, summarize_predictions
from MLP.stencil.predictor import StencilPowerPredictor
from MLP.stencil.width_run import validate_sources
from .dataset import fingerprints, repo_path, write_csv, write_json
from .stencil_checkpoint_audit import load_saved_groups, raw_predictions
from .stencil_grid_audit import metric_subset, native_checks
from .stencil_replenishment_checkpoint_audit import audit_replenished_checkpoints
from .stencil_replenishment_grid_audit import ranking_metrics
from .stencil_run_audit import analyze_online, read_run


def require(condition, message):
    if not condition:
        raise ValueError(message)


def comparison_controls(runs, payloads):
    """Check the actual saved intervention, independent of current driver flags."""
    a, b = [runs[n]['metadata']['settings'] for n in (4, 6)]
    pa, pb = [payloads[n]['base'] for n in (4, 6)]
    ta, tb = [p['training_metadata'] for p in (pa, pb)]
    settings_match = {}
    for role in ('base', 'finetune'):
        left, right = [copy.deepcopy(s['training'][role]) for s in (a, b)]
        for settings in (left, right):
            settings.pop('supplemental_training_data')
        settings_match[f'{role}_hyperparameters_match'] = left == right
    original_sampling = [copy.deepcopy(s['sampling']) for s in (a, b)]
    for settings in original_sampling:
        settings.pop('initial_data_reuse')
    settings_match.update({
        'sampling_controls_match': original_sampling[0] == original_sampling[1],
        'objective_controls_match': a['objective'] == b['objective'],
        'pso_controls_match': a['pso'] == b['pso'],
        'planned_rounds_match': a['experiment']['planned_rounds'] == b['experiment']['planned_rounds'] == 40,
        'explicit_feedback_weight_matches': a['training']['finetune_weight'] == b['training']['finetune_weight'] == 100,
        'only_declared_width_changed': pa['model_config']['input_size'] == pb['model_config']['input_size'] == 2
            and pa['model_config']['hidden_sizes'] == [64, 64] and pb['model_config']['hidden_sizes'] == [32, 32]
            and all(pa['model_config'][key] == pb['model_config'][key]
                    for key in ('output_size', 'dtype', 'perturbation_fraction')),
        'two_roc_input_names_match': a['stencil']['input_names'] == b['stencil']['input_names'] == ['ITM_Rc', 'ETM_Rc'],
        'normalization_matches_exactly': all(torch.equal(pa['state_dict'][key], pb['state_dict'][key])
                                            for key in ('input_mean', 'input_scale')),
        'initial_split_and_scale_match': all(ta[key] == tb[key] for key in (
            'train_indices', 'validation_indices', 'eligible_train_group_indices', 'eligible_validation_group_indices',
            'delta_scale_w', 'delta_scale_reference_w', 'delta_scale_multiplier', 'loss_config')),
        'supplemental_geometry_and_labels_match': all(ta[key] == tb[key] for key in (
            'supplemental_training_nominal_rocs', 'supplemental_training_sha256', 'supplemental_manifest_sha256')),
        'initial_and_evaluation_labels_identical': all(
            fingerprints([runs[4]['root'] / name])[str(runs[4]['root'] / name)]
            == fingerprints([runs[6]['root'] / name])[str(runs[6]['root'] / name)]
            for name in ('base_500.h5', 'initial_samples.csv', 'initial_extra_train_85.h5',
                         'initial_extra_train_85_samples.csv', 'evaluation_25.h5', 'evaluation_25_samples.csv')),
        'run6_has_no_beam_feature_caches': not (runs[6]['root'] / 'features').exists(),
    })
    return {'all_checks_pass': all(settings_match.values()), 'checks': settings_match}


def native_predictions(path, groups):
    from utils.finesse_base import gnn_base_kat
    predictor = StencilPowerPredictor(path, device='cpu')
    rocs = np.stack([group.features[0, :2] for group in groups])
    predictions = predictor.predict_stencil_batch(rocs, gnn_base_kat)
    return np.asarray([p.powers for p in predictions]), np.asarray([all(p.valid_flags) for p in predictions])


def group_metrics(groups, predicted, flags):
    return summarize_predictions(np.stack([g.powers for g in groups]), predicted,
                                 np.stack([g.steps for g in groups]), flags)[0]


def base_learning_curves(records, histories):
    result = {}
    for n in (4, 6):
        variant = f'stencil{n}'
        record = next(r for r in records if r['variant'] == variant and int(r['round']) == 0)
        history = [r for r in histories if r['variant'] == variant and int(r['round']) == 0]
        chosen = next(r for r in history if int(r['epoch']) == int(record['best_epoch']))
        last = max(history, key=lambda r: int(r['epoch']))
        result[str(n)] = {
            'selected_epoch': int(chosen['epoch']), 'last_epoch': int(last['epoch']),
            'selected_training_loss': float(chosen['training_loss']),
            'last_training_loss': float(last['training_loss']),
            'selected_validation_score': float(chosen['selection_score']),
            'last_validation_score': float(last['selection_score']),
        }
    return result


def audit_grid(output, models, paths):
    """Reuse fingerprinted historical predictions and infer run6 natively."""
    from utils.finesse_base import base_kat
    old_root = repo_path('analysis/surrogate_diagnostics/outputs/stencil_run4_grid')
    previous = json.loads((old_root / 'summary.json').read_text())
    require(fingerprints(list(previous['source_sha256'])) == previous['source_sha256'],
            'A source of the historical grid analysis changed.')
    with np.load(old_root / 'cost_grids.npz', allow_pickle=False) as saved:
        itm, etm = saved['ITM_ROC_List'].copy(), saved['ETM_ROC_List'].copy()
        true_grid = saved['cached_finesse_cost_grid'].copy()
        domain_grid = saved['all_five_stable_grid'].copy()
        costs = {label: saved[f'{label}_cost_grid'].ravel().copy()
                 for label in ('stencil_run4_base', 'stencil_run4_final')}
    x, y = np.meshgrid(itm, etm, indexing='ij')
    params = np.column_stack((x.ravel(), y.ravel()))
    true, domain = true_grid.ravel(), domain_grid.ravel()
    common, core = domain & np.isfinite(true), domain & np.isfinite(true) & (true < .003)
    steps = abs(params) * .0033
    require(int(common.sum()) == 1946 and int(core.sum()) == 697, 'Historical grid domain changed.')
    arrays, results = {}, {}
    for stage in ('base', 'final'):
        label = f'stencil_run6_{stage}'
        predictor = StencilPowerPredictor(paths[label], device='cpu')
        powers = np.full((len(params), 5), np.nan)
        native = np.zeros(len(params), dtype=bool)
        eligible = predictor.predict_stencil_batch(params[domain], base_kat)
        powers[domain] = np.asarray([p.powers for p in eligible])
        native[domain] = np.asarray([all(p.valid_flags) for p in eligible])
        predicted = objective_costs(powers, steps)
        predicted[~domain | ~native] = np.inf
        costs[label] = predicted
        arrays[f'{label}_powers'] = powers
        arrays[f'{label}_native_valid'] = native
        print(f'{label}: grid inference complete ({common.sum()} eligible points).', flush=True)
    chosen = {int(np.argmin(np.where(common, true, np.inf)))}
    rows = []
    for label, predicted in costs.items():
        ranking = ranking_metrics(predicted, true, common, core)
        selected = ranking['selected_flat_grid_index']
        chosen.add(selected)
        results[label] = {
            'all_stable': metric_subset(predicted, true, common),
            'core': metric_subset(predicted, true, core), 'ranking': ranking,
            'selected_rocs': params[selected].tolist(), 'selected_cached_true_cost': float(true[selected]),
            'selected_predicted_cost': float(predicted[selected]),
        }
        rows.append({'model_label': label, **results[label]['all_stable'],
                     **{f'core_{key}': value for key, value in results[label]['core'].items()}, **ranking})
    checks = native_checks(paths, params, sorted(chosen), costs,
                           {'cost_mode': 'full', 'power_weight': .5, 'perturbation_weight': .5}, 'p_ITM_p2_i')
    require(all(row['cost_agrees'] for row in checks), 'Native objective checks disagree with grid predictions.')
    np.savez_compressed(output / 'grid_costs.npz', ITM_ROC_List=itm, ETM_ROC_List=etm,
                        true_cost_grid=true_grid, all_five_stable=domain_grid,
                        **{f'{key}_cost_grid': value.reshape(true_grid.shape) for key, value in costs.items()}, **arrays)
    write_csv(output / 'grid_metrics.csv', rows)
    write_csv(output / 'native_adapter_spotchecks.csv', checks)
    return {'eligible_points': int(common.sum()), 'core_points': int(core.sum()),
            'cached_best_cost': float(true[common].min()), 'models': results,
            'native_spotchecks_pass': True, 'native_spotcheck_count': len(checks),
            'historical_predictions_reused_from': str(old_root),
            'all_run6_eligible_points_use_native_guards': True}, (itm, etm, true_grid, domain_grid, costs)


def plots(output, rounds, metrics, histories, arrays):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    colors = {1: '#64748b', 4: '#0072b2', 6: '#d55e00'}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for number in (1, 4, 6):
        selected = [r for r in rounds if r['run_label'] == f'stencil_run{number}']
        axes[0, 0].plot([r['round'] for r in selected], [r['cumulative_best_true_full_cost'] for r in selected],
                        label=f'Run{number}', color=colors[number])
    axes[0, 0].set(title='Best Finesse-verified cost so far', xlabel='Feedback round', ylabel='Full cost')
    for number in (4, 6):
        hist = [r for r in histories if r['variant'] == f'stencil{number}' and r['round'] == 0]
        axes[0, 1].semilogy([r['epoch'] for r in hist], [r['selection_score'] for r in hist],
                           color=colors[number], label=f'Run{number}')
    axes[0, 1].set(title='Base validation selection score', xlabel='Epoch', ylabel='Nominal + weighted response loss')
    for ax, field, title in ((axes[1, 0], 'delta_mae_w', 'Signed-response MAE [W]'),
                              (axes[1, 1], 'nominal_power_mae_w', 'Nominal-power MAE [W]')):
        for index, number in enumerate((4, 6)):
            selected = [next(r for r in metrics if r['model_label'] == f'stencil_run{number}_final' and r['cohort'] == cohort)
                        for cohort in ('initial_validation_stable', 'examined_evaluation')]
            ax.bar(np.arange(2) + (index - .5) * .35, [r[field] for r in selected], width=.35,
                   color=colors[number], label=f'Run{number}, final')
        ax.set(xticks=[0, 1], xticklabels=['15 validation designs', '5 examined evaluation designs'], title=title)
    for ax in axes.ravel():
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(output / 'width_comparison.png', dpi=170)
    plt.close(fig)
    itm, etm, truth, domain, predictions = arrays
    x, y = np.meshgrid(itm, etm, indexing='ij')
    norm = LogNorm(vmin=float(truth[domain].min()), vmax=float(np.percentile(truth[domain], 95)))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    surfaces = [('Cached Finesse cost', truth), ('Run4 final: 64 / 64', predictions['stencil_run4_final'].reshape(truth.shape)),
                ('Run6 final: 32 / 32', predictions['stencil_run6_final'].reshape(truth.shape))]
    for ax, (title, values) in zip(axes, surfaces):
        values = np.where(domain & np.isfinite(values), values, np.nan)
        mesh = ax.pcolormesh(x, y, np.ma.masked_invalid(values), norm=norm, cmap='viridis_r', shading='auto')
        best = np.unravel_index(np.nanargmin(values), values.shape)
        ax.plot(itm[best[0]], etm[best[1]], 'r+', ms=12, mew=2)
        ax.set(title=title, xlabel='ITM ROC [m]', ylabel='ETM ROC [m]')
    fig.colorbar(mesh, ax=axes, label='Full cost (shared logarithmic scale)')
    fig.savefig(output / 'cost_maps.png', dpi=170)
    plt.close(fig)


def markdown_report(summary, output):
    online, grid, metrics = summary['online'], summary['grid'], summary['cohort_metrics']
    a, b = online['stencil_run4'], online['stencil_run6']
    def metric(number, stage, cohort):
        return next(row for row in metrics if row['model_label'] == f'stencil_run{number}_{stage}' and row['cohort'] == cohort)
    def number(value):
        return f'{value:.9g}' if value is not None else 'n/a'
    lines = ['# Stencil run6: two ROC inputs and two 32-neuron layers', '',
             'Run6 completed all forty rounds and its post-training evaluation. The saved network is '
             '`2 -> 32 -> 32 -> 5`, float64, with 1,317 trainable parameters. The two-input run4 '
             'baseline has 4,677 parameters: a 71.84% reduction.', '',
             '## Original online optimization', '',
             '| Metric (lower cost is better) | Run4: 64 / 64 | Run6: 32 / 32 |', '| --- | ---: | ---: |']
    for label, field in [('Best verified cost', 'best_true_full_cost'), ('Best round', 'best_true_full_cost_round'),
                         ('Mean verified cost', 'mean_true_full_cost'), ('Median verified cost', 'median_true_full_cost'),
                         ('Final verified cost', 'last_true_full_cost'), ('Online response MAE [W]', 'delta_mae')]:
        lines.append(f'| {label} | {number(a[field])} | {number(b[field])} |')
    incumbent = online['stencil_run1']['best_true_full_cost']
    lines += ['', f"Run6's best cost is **{100*(1-b['best_true_full_cost']/a['best_true_full_cost']):.3f}% lower** than run4's; "
              f"its mean is **{100*(b['mean_true_full_cost']/a['mean_true_full_cost']-1):.3f}% higher**. "
              f"The existing run1 incumbent remains better at **{incumbent:.12f}**. "
              f"Run6's best is **{100*(b['best_true_full_cost']/incumbent-1):.3f}% above** it.", '',
              'Online errors are measured at each run’s own adaptively selected geometries. They are not same-location accuracy comparisons.', '',
              '## Same-cohort accuracy', '',
              '| Cohort / checkpoint | Nominal MAE [W] | Signed-response MAE [W] | Zero-response MAE [W] | Full-cost MAE |',
              '| --- | ---: | ---: | ---: | ---: |']
    for cohort in ('initial_train_stable', 'supplemental_training', 'initial_validation_stable', 'examined_evaluation'):
        for n in (4, 6):
            for stage in ('base', 'final'):
                row = metric(n, stage, cohort)
                lines.append(f"| {cohort}, run{n} {stage} | {number(row['nominal_power_mae_w'])} | "
                             f"{number(row['delta_mae_w'])} | {number(row['zero_response_delta_mae_w'])} | {number(row['full_cost_mae'])} |")
    val_a, val_b = [metric(n, 'final', 'initial_validation_stable') for n in (4, 6)]
    eval_a, eval_b = [metric(n, 'final', 'examined_evaluation') for n in (4, 6)]
    lines += ['', f"Final validation response MAE improves by **{100*(1-val_b['delta_mae_w']/val_a['delta_mae_w']):.2f}%**, "
              f"while nominal MAE worsens by **{100*(val_b['nominal_power_mae_w']/val_a['nominal_power_mae_w']-1):.2f}%**. "
              f"On the five examined evaluation designs, response MAE improves by **{100*(1-eval_b['delta_mae_w']/eval_a['delta_mae_w']):.2f}%** "
              f"and nominal MAE worsens by **{100*(eval_b['nominal_power_mae_w']/eval_a['nominal_power_mae_w']-1):.2f}%**.", '',
              'Validation repeatedly selected checkpoints. The five evaluation designs were examined in prior experiments; '
              'these are development comparisons, not an untouched final test. Four partner responses from a design are correlated.', '',
              '## Cost ranking on the existing 50 x 50 grid', '',
              f"The common comparison uses {grid['eligible_points']} all-five-stable points and "
              f"{grid['core_points']} points with true cost below 0.003. Cached best: {grid['cached_best_cost']:.12f}.", '',
              '| Checkpoint | Core cost MAE | Selected true rank / 1946 | Gap above cached best | Top-50 overlap | Core Spearman rho | Invalid predictions |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for label, item in grid['models'].items():
        rank = item['ranking']
        lines.append(f"| {label} | {number(item['core']['mean_absolute_cost_error'])} | {rank['selected_true_cost_rank']} | "
                     f"{100*rank['gap_above_cached_best']:.3f}% | {100*rank['top_n_overlap']:.0f}% | "
                     f"{number(rank['core_spearman_rho'])} | {rank['invalid_prediction_count']} |")
    ga, gb = [grid['models'][f'stencil_run{n}_final'] for n in (4, 6)]
    lines += ['', f"Final low-cost-region ranking worsens: Spearman correlation falls from "
              f"**{ga['ranking']['core_spearman_rho']:.3f} to {gb['ranking']['core_spearman_rho']:.3f}**, "
              f"and core cost MAE increases by **{100*(gb['core']['mean_absolute_cost_error']/ga['core']['mean_absolute_cost_error']-1):.2f}%**. "
              'The narrower model is therefore not a clear improvement in objective ranking.']
    lines += ['', 'Grid predictions for run4 are reused only after checking their recorded source hashes. '
              'Run6 uses native production guards at every eligible point; selected-point adapter costs are independently checked. '
              'Ranking uses flat-index tie breaks; Spearman uses average ranks. The cache contains total costs, not five true powers '
              'per point, and lacks a complete historical optical-source fingerprint. Its discrete best is not a continuous global optimum.', '',
              '## Integrity and fitting behavior', '',
              f"Saved controls match outside the declared width change: **{summary['comparison_controls']['all_checks_pass']}**. "
              'The same 80 initial training designs, 15 validation designs, frozen ROC normalization and response scale, loss, '
              'update budgets, feedback weight 100, and PSO schedule were verified.', '']
    for n, item in summary['checkpoint_controls'].items():
        lines.append(f"- Run{n}: all 41 checkpoints pass integrity/selection checks: {item['all_checks_pass']}; "
                     f"maximum score reconstruction residual {item['max_selection_score_absolute_residual']:.3g}; "
                     f"planned optimizer updates {item['optimizer_updates_planned_total']}; final fitting designs {item['final_training_groups']}.")
    ca, cb = [summary['base_learning_curves'][str(n)] for n in (4, 6)]
    lines += ['', 'Both base learning curves show lower training loss but worsening validation after the selected epoch. '
              f"Run4 validation score rises from **{ca['selected_validation_score']:.3f} at epoch {ca['selected_epoch']}** "
              f"to **{ca['last_validation_score']:.3f} at epoch {ca['last_epoch']}**; "
              f"run6 rises from **{cb['selected_validation_score']:.3f} at epoch {cb['selected_epoch']}** "
              f"to **{cb['last_validation_score']:.3f} at epoch {cb['last_epoch']}**. "
              'This supports stronger late-stage overfitting in the 64-neuron model. '
              'Validation checkpoint selection restores the earlier weights; those late-epoch weights were not used for search.', '',
              f"All saved ten-model evaluation metrics reconstruct; largest numeric residual "
              f"{summary['saved_evaluation_reconstruction']['max_absolute_residual']:.3g}. "
              'Base and final epochs and all saved histories are retained in the accompanying tables. '
              'Different label magnitudes and newest-design weighting make raw training-versus-validation loss gaps '
              'insufficient to diagnose overfitting by themselves.', '',
              'The smaller width largely preserves online optimization cost under this seed and improves average response errors, '
              'while sacrificing nominal-power accuracy and local cost ranking. It does not establish that 64 neurons are inherently excessive. '
              'Both widths still struggle with the small responses that distinguish good designs. '
              'Later feedback data differ because the two adaptive searches choose different locations. '
              'Use repeated matched initializations and fresh evaluation designs before making a broad generalization claim.', '',
              f"![Optimization, fitting and accuracy](outputs/{output.name}/width_comparison.png)", '',
              f"![Cached and predicted cost maps](outputs/{output.name}/cost_maps.png)", '',
              f"[Detailed metrics and integrity checks](outputs/{output.name}/summary.json)",
              f"[Per-cohort metrics](outputs/{output.name}/cohort_metrics.csv)",
              f"[Per-update feedback metrics](outputs/{output.name}/feedback_pre_post.csv)", '',
              'This audit did not train a model, launch PSO, calculate new Finesse powers, or append production cost logs.']
    report = repo_path('analysis/surrogate_diagnostics/STENCIL_RUN6_FINDINGS.md')
    with report.open('x') as stream:
        stream.write('\n'.join(lines) + '\n')
    return str(report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='analysis/surrogate_diagnostics/outputs/stencil_run6_width')
    args = parser.parse_args(argv)
    output = repo_path(args.output)
    require(not output.exists(), f'Refusing to overwrite {output}')
    root = repo_path('.')
    plan = validate_sources(root)
    runs = {n: read_run(f'MLP/stencil/data/run{n}') for n in (1, 4, 6)}
    sources = [p for n in (1, 4, 6) for kind in ('data', 'models')
               for p in repo_path(f'MLP/stencil/{kind}/run{n}').rglob('*') if p.is_file()]
    sources += [repo_path('MLP/stencil/experiments/run6/manifest.json'),
                repo_path('analysis/surrogate_diagnostics/outputs/stencil_run4_grid/cost_grids.npz'),
                repo_path('analysis/surrogate_diagnostics/outputs/stencil_run4_grid/summary.json')]
    hashes = fingerprints(sources)
    output.mkdir(parents=True)
    online, rounds, powers = {}, [], []
    for number, run in runs.items():
        raw, local, summary = analyze_online(run)
        summary['mean_true_full_cost'] = float(np.mean([row['true_total_cost'] for row in local]))
        online[run['label']] = summary
        rounds.extend(local)
        powers.extend(raw)
        print(f"Run{number}: best verified cost {summary['best_true_full_cost']:.12f} at round {summary['best_true_full_cost_round']}.", flush=True)
    write_csv(output / 'online_rounds.csv', rounds)
    write_csv(output / 'online_power_responses.csv', powers)
    payloads, paths = {}, {}
    for n in (4, 6):
        meta = runs[n]['metadata']
        paths[f'stencil_run{n}_base'] = repo_path(meta['files']['base_checkpoint'])
        paths[f'stencil_run{n}_final'] = repo_path(meta['files']['finetune_checkpoint_template'].format(40))
        payloads[n] = {stage: torch.load(paths[f'stencil_run{n}_{stage}'], map_location='cpu', weights_only=True)
                       for stage in ('base', 'final')}
    controls = comparison_controls(runs, payloads)
    require(controls['all_checks_pass'], f'Comparison controls failed: {controls}')
    base = load_saved_groups(runs[6]['root'] / 'base_500.h5', 'p_ITM_p2_i')
    supplement = load_saved_groups(runs[6]['root'] / 'initial_extra_train_85.h5', 'p_ITM_p2_i')
    examined = load_saved_groups(runs[6]['root'] / 'evaluation_25.h5', 'p_ITM_p2_i')
    feedback = {n: [group for r in range(1, 41) for group in load_saved_groups(
        runs[n]['root'] / f'round{r}.h5', 'p_ITM_p2_i', round_number=r)] for n in (4, 6)}
    records, histories, checkpoint_controls, models = [], [], {}, {}
    for n in (4, 6):
        supplemental = load_saved_groups(runs[n]['root'] / 'initial_extra_train_85.h5', 'p_ITM_p2_i')
        rec, hist, fitted, checks = audit_replenished_checkpoints(runs[n]['metadata'], base, feedback[n], f'stencil{n}', supplemental)
        require(checks['all_checks_pass'], f'Run{n} checkpoint audit failed: {checks["failed_checks"]}')
        records.extend(rec)
        histories.extend(hist)
        models[n] = fitted
        checkpoint_controls[str(n)] = checks
        print(f'Run{n}: all 41 checkpoint integrity and validation-selection checks passed.', flush=True)
    write_csv(output / 'checkpoint_audit.csv', records)
    write_csv(output / 'training_histories.csv', histories)
    base_meta = payloads[6]['base']['training_metadata']
    best1 = online['stencil_run1']['best_true_full_cost_round']
    cohorts = {
        'initial_train_stable': [base[i] for i in base_meta['eligible_train_group_indices']],
        'supplemental_training': supplement,
        'initial_validation_stable': [base[i] for i in base_meta['eligible_validation_group_indices']],
        'examined_evaluation': examined,
        'run4_feedback': feedback[4], 'run6_feedback': feedback[6],
        'run1_incumbent': load_saved_groups(runs[1]['root'] / f'round{best1}.h5', 'p_ITM_p2_i'),
    }
    metrics, arrays, predictions = [], {}, {}
    for label, path in paths.items():
        predictions[label] = {}
        for cohort, groups in cohorts.items():
            predicted, flags = native_predictions(path, groups)
            row = {'model_label': label, 'cohort': cohort, **group_metrics(groups, predicted, flags)}
            metrics.append(row)
            predictions[label][cohort] = row
            arrays[f'{label}_{cohort}_powers'] = predicted
            arrays[f'{label}_{cohort}_native_valid'] = flags
    write_csv(output / 'cohort_metrics.csv', metrics)
    np.savez_compressed(output / 'cohort_predictions.npz', **arrays)
    saved_evaluation = json.loads((runs[6]['root'] / 'evaluation/summary.json').read_text())
    require(fingerprints(list(saved_evaluation['source_sha256'])) == saved_evaluation['source_sha256'], 'Saved evaluation source changed.')
    residuals, saved_checks = [], []
    for expected in saved_evaluation['metrics']:
        label = expected['model_label']
        if label in predictions:
            actual = {key: value for key, value in predictions[label]['examined_evaluation'].items() if key not in ('model_label', 'cohort')}
        else:
            predicted, flags = native_predictions(expected['checkpoint'], examined)
            actual = group_metrics(examined, predicted, flags)
        for key, value in actual.items():
            error = 0 if value is None and expected[key] is None else abs(value - expected[key])
            require(error < 1e-10, f'Saved evaluation differs for {label}:{key}.')
            residuals.append(error)
            saved_checks.append({'model_label': label, 'metric': key, 'recomputed': value, 'saved': expected[key], 'residual': error})
    write_csv(output / 'saved_evaluation_checks.csv', saved_checks)
    evolution = []
    for n in (4, 6):
        for r, group in enumerate(feedback[n], 1):
            for stage, checkpoint_round in (('pre', r - 1), ('post', r), ('final', 40)):
                # All these saved groups passed the original native fixed-q and
                # geometry checks; this diagnostic is a raw same-location replay.
                predicted = raw_predictions(models[n][checkpoint_round], [group], 'stencil1')
                evolution.append({'run_number': n, 'round': r, 'stage': stage,
                                  'exposure': 'unseen_before_update' if stage == 'pre' else 'feedback_fitting_exposure',
                                  **group_metrics([group], predicted, np.ones(1, dtype=bool))})
    write_csv(output / 'feedback_pre_post.csv', evolution)
    grid, grid_arrays = audit_grid(output, models, paths)
    plots(output, rounds, metrics, histories, grid_arrays)
    require(fingerprints(sources) == hashes, 'A historical artifact changed during the audit.')
    summary = {
        'experiment': 'stencil_run6_width_comparison', 'primary_baseline': 'stencil_run4',
        'online': online, 'comparison_controls': controls, 'checkpoint_controls': checkpoint_controls,
        'base_learning_curves': base_learning_curves(records, histories),
        'cohort_metrics': metrics, 'grid': grid,
        'saved_evaluation_reconstruction': {'all_metrics_reconstruct': True, 'models': len(saved_evaluation['metrics']),
                                             'max_absolute_residual': max(residuals)},
        'fresh_initial_power_simulations': 0, 'new_training_or_pso': False,
        'source_hashes_unchanged': True, 'preserved_artifact_count': len(hashes), 'source_sha256': hashes,
        'analysis_recipe_sha256': fingerprints([Path(__file__).resolve()]),
        'single_initialization_and_adaptive_trajectory': True,
    }
    write_json(output / 'summary.json', summary)
    report = markdown_report(summary, output)
    print(json.dumps({'report': report, 'output': str(output), 'checks_passed': True,
                      'preserved_artifacts': len(hashes), 'grid': grid}, allow_nan=False), flush=True)


if __name__ == '__main__':
    with patch('finesse.Model.run', side_effect=AssertionError('New power simulations forbidden in this audit')):
        torch.set_num_threads(1)
        main()
