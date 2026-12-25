"""Post-run raw MC interval diagnostics using saved labels and cached costs.

256 draws reduce sampling noise; these development cohorts do not constitute
an independent calibration/test set. No new Finesse powers are calculated.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from .data import StencilDataset
from .dropout_run import MC_SETTINGS, validate_sources
from .evaluation import objective_costs
from .features import sha256
from .predictor import StencilPowerPredictor
from .uncertainty import distribution_stats, json_value, save_uncertainty


def coverage_metrics(truth, draws):
    """Count unavailable intervals as misses and also expose availability."""
    from scipy.stats import spearmanr
    truth = np.asarray(truth)
    stats = distribution_stats(draws)
    finite_truth = np.isfinite(truth)
    available = finite_truth & np.isfinite(stats['lower']) & np.isfinite(stats['upper'])
    covered = available & (truth >= stats['lower']) & (truth <= stats['upper'])
    finite_mean = finite_truth & np.isfinite(stats['mean'])
    errors = abs(stats['mean'] - truth)
    association = finite_mean & np.isfinite(stats['std'])
    rho = None
    if association.sum() >= 3 and np.ptp(errors[association]) and np.ptp(stats['std'][association]):
        value = float(spearmanr(errors[association], stats['std'][association]).statistic)
        rho = value if np.isfinite(value) else None
    def avg(values):
        return float(np.mean(values)) if values.size else None
    return {
        'finite_truth_count': int(finite_truth.sum()), 'available_interval_count': int(available.sum()),
        'unavailable_interval_count': int((finite_truth & ~available).sum()),
        'covered_count': int(covered.sum()),
        'coverage_including_unavailable_as_miss': float(covered.sum()/finite_truth.sum()) if finite_truth.any() else None,
        'coverage_on_available_intervals': float(covered.sum()/available.sum()) if available.any() else None,
        'mean_interval_width': avg((stats['upper'] - stats['lower'])[available]),
        'mc_mean_mae': avg(errors[finite_mean]), 'mc_mean_mae_count': int(finite_mean.sum()),
        'mean_sample_std': avg(stats['std'][available]), 'error_spread_spearman': rho,
    }


def cohort_metrics(result, *, truth_powers=None, truth_costs=None):
    steps = abs(result.nominal_rocs) * .0033
    row = {'design_count': len(result.nominal_rocs), 'n_samples': result.n_samples,
           'native_rejected_design_count': int((~result.native_valid_flags.all(axis=1)).sum()),
           'invalid_cost_draw_count': int((~result.cost_valid).sum()),
           'cost_distributions_with_invalid_draws': int((~result.cost_valid.all(axis=0)).sum())}
    if truth_powers is not None:
        truth_powers = np.asarray(truth_powers)
        delta = truth_powers[:, 1:] - truth_powers[:, :1]
        nominal = coverage_metrics(truth_powers[:, 0], result.power_samples[:, :, 0])
        response = coverage_metrics(delta, result.delta_samples)
        row.update({f'nominal_{key}': value for key, value in nominal.items()})
        row.update({f'response_{key}': value for key, value in response.items()})
        row['nominal_deterministic_mae'] = float(abs(result.deterministic_powers[:, 0] - truth_powers[:, 0]).mean())
        row['response_deterministic_mae'] = float(abs(
            result.deterministic_powers[:, 1:] - result.deterministic_powers[:, :1] - delta).mean())
        row['response_zero_baseline_mae'] = float(abs(delta).mean())
        truth_costs = objective_costs(truth_powers, steps)
    cost = coverage_metrics(truth_costs, result.cost_samples)
    row.update({f'cost_{key}': value for key, value in cost.items()})
    deterministic = objective_costs(result.deterministic_powers, steps)
    deterministic[~result.native_valid_flags.all(axis=1)] = np.inf
    common = np.isfinite(deterministic) & np.isfinite(truth_costs)
    row['cost_deterministic_mae'] = float(abs(deterministic[common] - truth_costs[common]).mean()) if common.any() else None
    row['cost_deterministic_mae_count'] = int(common.sum())
    return json_value(row)


def write_report(output, rows, summary):
    from analysis.surrogate_diagnostics.render_findings import render
    lines = ['# Stencil run7: Monte Carlo dropout uncertainty', '',
             'Two ROC inputs, two 64-neuron SiLU layers and 10% dropout after each hidden layer. '
             'PSO uses deterministic dropout-off predictions. The recorded uncertainty uses 64 draws before each '
             'selected design is evaluated with Finesse; post-run diagnostics use 256 draws.', '',
             '**These are raw model-spread intervals, not calibrated confidence guarantees.** '
             'Validation selected checkpoints and the five evaluation designs were examined previously. '
             'More draws improve Monte Carlo precision without adding independent evaluation designs.', '',
             '## Same-cohort diagnostics', '',
             '| Checkpoint / cohort | Designs | Samples | Nominal MC MAE [W] | Response MC MAE [W] | Cost MC MAE | Cost interval coverage | Unavailable cost intervals |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    def fmt(value):
        return f'{value:.6g}' if value is not None else 'unavailable'
    for row in rows:
        value = row['cost_coverage_including_unavailable_as_miss']
        coverage = f'{100*value:.1f}%' if value is not None else 'unavailable'
        lines.append(f"| {row['stage']} / {row['cohort']} | {row['design_count']} | {row['n_samples']} | "
                     f"{fmt(row.get('nominal_mc_mean_mae'))} | {fmt(row.get('response_mc_mean_mae'))} | "
                     f"{fmt(row['cost_mc_mean_mae'])} | {coverage} | {row['cost_unavailable_interval_count']} |")
    lines += ['', 'Intervals are the empirical 2.5%–97.5% quantiles. Coverage counts unavailable intervals as misses; '
              'availability and coverage conditional on available intervals are both recorded in the evidence. '
              'Any invalid cost draw makes unconditional cost moments and intervals unavailable. Raw invalid values '
              'remain in NPZ files; no draws are silently discarded or clipped. '
              'The nominal and response errors use the same joint samples, and full cost is calculated for each draw before averaging.', '',
              'The initial-training cohort has fitting exposure. Four signed responses from one design are correlated. '
              'The cached grid supplies objective costs only, so power/response coverage cannot be inferred there. '
              'Dropout spread does not automatically include systematic model bias or optical model discrepancy.', '',
              '## Uncertainty and error plots', '',
              '![Development interval coverage](coverage.png)', '',
              '![Final-model uncertainty maps](uncertainty_maps.png)', '',
              '![Does uncertainty track cost error?](error_vs_uncertainty.png)', '',
              '[Aggregate metrics](metrics.csv)', '', '[Provenance and uncertainty settings](summary.json)', '',
              'Sample standard deviation uses ddof=1; it is not divided by the square root of the sample count. '
              'All stochastic draws, joint output covariance and validity masks are saved next to this report. '
              'Sampling seeds and modes are recorded. No model fitting, PSO or new Finesse power solves occur in these diagnostics.']
    if (output.parent / 'evaluation/metrics.csv').is_file():
        lines += ['', '## Deterministic baseline comparison', '',
                  'The dropout-off prediction remains the PSO score. The same examined evaluation designs '
                  'compare run7 with run4, run6 and earlier frozen models:', '',
                  '[Deterministic baseline evaluation metrics](../evaluation/metrics.csv)']
    source = output / 'report.md'
    source.write_text('\n'.join(lines) + '\n')
    template = Path(__file__).resolve().parents[2] / 'analysis/surrogate_diagnostics/RUN3_FINDINGS.html'
    render(source, output / 'report.html', template=template)


def plot_diagnostics(output, rows, grid):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    names = ('validation', 'examined_evaluation')
    for ax, field, title in zip(axes, ('nominal', 'response', 'cost'), ('Nominal power', 'Signed responses', 'Full cost')):
        for index, stage in enumerate(('base', 'final')):
            selected = [next(r for r in rows if r['stage'] == stage and r['cohort'] == name) for name in names]
            values = [r.get(f'{field}_coverage_including_unavailable_as_miss') for r in selected]
            ax.bar(np.arange(2)+(index-.5)*.35, [np.nan if v is None else v for v in values], width=.35, label=stage)
        ax.axhline(.95, color='black', ls=':', label='Nominal 95% interval')
        ax.set(title=title, xticks=[0, 1], xticklabels=['Validation', 'Examined eval.'], ylim=(0, 1.05))
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Coverage; unavailable intervals count as misses')
    axes[0].legend(fontsize=8)
    fig.suptitle('Raw MC interval coverage on development designs')
    fig.savefig(output / 'coverage.png', dpi=160)
    plt.close(fig)
    itm, etm, truth, domain, result = grid
    stats = distribution_stats(result.cost_samples)
    surfaces = [truth, stats['mean'], stats['std'], (~result.cost_valid).mean(axis=0)]
    titles = ['Cached Finesse cost', 'MC mean cost', 'MC cost standard deviation', 'Invalid cost draw fraction']
    x, y = np.meshgrid(itm, etm, indexing='ij')
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.5), constrained_layout=True)
    for index, (ax, values, title) in enumerate(zip(axes, surfaces, titles)):
        full = np.full(domain.size, np.nan)
        if index == 0:
            full[:] = values.ravel()
            full[~domain.ravel()] = np.nan
        else:
            full[domain.ravel()] = values
        masked = np.ma.masked_invalid(full.reshape(domain.shape))
        mesh = ax.pcolormesh(x, y, masked, cmap='viridis' if index == 2 else 'magma', shading='auto',
                             **({'vmin': 0, 'vmax': 1} if index == 3 else {}))
        if not np.isfinite(full).any():
            ax.text(.5, .5, 'Unavailable: invalid MC draws', ha='center', transform=ax.transAxes)
        fig.colorbar(mesh, ax=ax)
        ax.set(title=title, xlabel='ITM ROC [m]', ylabel='ETM ROC [m]')
    fig.savefig(output / 'uncertainty_maps.png', dpi=160)
    plt.close(fig)
    cost_truth = truth[domain]
    finite = np.isfinite(stats['std']) & np.isfinite(stats['mean']) & np.isfinite(cost_truth)
    errors = abs(stats['mean'] - cost_truth)
    selected = finite & (stats['std'] > 0) & (errors > 0)
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    if selected.any():
        ax.scatter(stats['std'][selected], errors[selected], s=9, alpha=.4)
        ax.set(xscale='log', yscale='log')
    else:
        ax.text(.5, .5, 'No finite cost-spread / error pairs', ha='center', transform=ax.transAxes)
    ax.set(xlabel='Sampled cost standard deviation', ylabel='Absolute error of MC mean cost',
           title='Final model on cached development grid')
    ax.grid(alpha=.2)
    fig.savefig(output / 'error_vs_uncertainty.png', dpi=160)
    plt.close(fig)


def _run_diagnostics(data_dir, output_dir=None):
    from analysis.surrogate_diagnostics.dataset import fingerprints, write_csv
    from utils.cavity_stability import stable_stencil_mask
    from utils.finesse_base import gnn_base_kat

    data = Path(data_dir).resolve()
    root = Path(__file__).resolve().parents[2]
    if not (data / 'final_result.pkl').is_file() or not (data / 'evaluation/summary.json').is_file():
        raise ValueError('Save the completed run and examined evaluation before uncertainty diagnostics.')
    plan = validate_sources(root)
    metadata = json.loads((data / 'metadata.json').read_text())
    if metadata['settings']['stencil']['uncertainty'] != MC_SETTINGS:
        raise ValueError('Saved uncertainty settings differ from the prepared run7.')
    output = Path(output_dir) if output_dir is not None else data / 'uncertainty_diagnostics'
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite uncertainty diagnostics: {output}')
    base_path = Path(metadata['files']['base_checkpoint'])
    final_path = Path(metadata['files']['finetune_checkpoint_template'].format(40))
    grid_path = Path(plan['diagnostic_grid']['path'])
    sources = ([p for p in data.rglob('*') if p.is_file()]
               + [p for p in base_path.parent.rglob('*') if p.is_file()] + [grid_path])
    hashes = fingerprints(sources)
    for number in range(1, 41):
        online = json.loads((data / 'uncertainty' / f'round{number}.json').read_text())
        samples = data / 'uncertainty' / online['raw_samples_file']
        producing = base_path if number == 1 else Path(metadata['files']['finetune_checkpoint_template'].format(number-1))
        if (online['n_samples'] != 64 or online['seed'] != MC_SETTINGS['seed']+number
                or online['metadata']['selection_round'] != number
                or online['metadata']['checkpoint_round'] != number-1
                or online['metadata']['checkpoint_sha256'] != sha256(producing)
                or online['raw_samples_sha256'] != sha256(samples)):
            raise ValueError(f'Original-online uncertainty provenance changed in round {number}.')
    base = torch.load(base_path, map_location='cpu', weights_only=True)['training_metadata']
    original = StencilDataset(data / 'base_500.h5', detector='p_ITM_p2_i')
    extra = StencilDataset(data / 'initial_extra_train_85.h5', detector='p_ITM_p2_i')
    examined = StencilDataset(data / 'evaluation_25.h5', detector='p_ITM_p2_i')
    def labels(dataset):
        return np.stack([p.numpy() for p in dataset.row_powers])
    rocs, powers = original.x.numpy(), labels(original)
    cohorts = {
        'initial_training': (np.concatenate((rocs[base['eligible_train_group_indices']], extra.x.numpy())),
                             np.concatenate((powers[base['eligible_train_group_indices']], labels(extra)))),
        'validation': (rocs[base['eligible_validation_group_indices']], powers[base['eligible_validation_group_indices']]),
        'examined_evaluation': (examined.x.numpy(), labels(examined)),
    }
    if sha256(grid_path) != plan['diagnostic_grid']['sha256']:
        raise ValueError('Cached diagnostic grid changed.')
    with np.load(grid_path, allow_pickle=False) as cached:
        itm, etm, truth = cached['ITM_ROC_List'].copy(), cached['ETM_ROC_List'].copy(), cached['cost_grid'].copy()
        cache_settings = json.loads(str(cached['cost_settings']))
        if (not cached['completed_grid'].all() or str(cached['pd_name']) != 'p_ITM_p2_i'
                or cache_settings['cost_mode'] != 'full' or cache_settings['full_power_weight'] != .5
                or cache_settings['full_perturbation_weight'] != .5 or cache_settings['roc_perturbation_percent'] != .0033):
            raise ValueError('Cached grid objective contract differs from run7.')
    x, y = np.meshgrid(itm, etm, indexing='ij')
    grid_rocs = np.column_stack((x.ravel(), y.ravel()))
    domain = stable_stencil_mask(grid_rocs).reshape(truth.shape) & np.isfinite(truth)
    output.mkdir(parents=True)
    rows, artifacts, final_grid = [], {}, None
    for stage_index, (stage, checkpoint) in enumerate((('base', base_path), ('final', final_path))):
        with torch.random.fork_rng(devices=[]):
            predictor = StencilPowerPredictor(checkpoint, device='cpu')
        if (predictor.model.dropout_p != .1 or predictor.model.config['hidden_sizes'] != [64, 64]
                or predictor.model.feature_mode != 'rocs_v1'):
            raise ValueError('Run7 diagnostics require the trained two-input 64-by-64 dropout model.')
        for cohort_index, name in enumerate((*cohorts, 'cached_grid')):
            inputs = grid_rocs[domain.ravel()] if name == 'cached_grid' else cohorts[name][0]
            seed = MC_SETTINGS['seed'] + 10000 + stage_index*100 + cohort_index
            result = predictor.predict_stencil_uncertainty_batch(inputs, gnn_base_kat,
                n_samples=MC_SETTINGS['diagnostic_samples'], seed=seed)
            reference = save_uncertainty(output / f'{stage}_{name}', result, metadata={
                'stage': stage, 'cohort': name, 'checkpoint': str(checkpoint),
                'checkpoint_sha256': sha256(checkpoint),
                'evaluation_exposure': 'fitting' if name == 'initial_training' else 'previously_used_development_data',
            })
            metrics = cohort_metrics(result, truth_costs=truth[domain] if name == 'cached_grid' else None,
                                     truth_powers=None if name == 'cached_grid' else cohorts[name][1])
            rows.append({'stage': stage, 'cohort': name, **metrics})
            artifacts[f'{stage}_{name}'] = reference
            if stage == 'final' and name == 'cached_grid':
                final_grid = (itm, etm, truth, domain, result)
    summary = {
        'uncertainty': MC_SETTINGS, 'metrics': rows, 'sample_artifacts': artifacts,
        'cohort_design_counts': {name: len(values[0]) for name, values in cohorts.items()},
        'cached_grid_design_count': int(domain.sum()), 'diagnostic_grid': plan['diagnostic_grid'],
        'raw_intervals_are_not_calibrated_coverage_guarantees': True,
        'source_sha256': hashes, 'historical_sources_unchanged': fingerprints(sources) == hashes,
        'new_finesse_power_solves': 0, 'model_fitting_or_pso_started': False,
    }
    if not summary['historical_sources_unchanged']:
        raise RuntimeError('A production source changed during diagnostics.')
    write_csv(output / 'metrics.csv', rows)
    (output / 'summary.json').write_text(json.dumps(json_value(summary), indent=2, allow_nan=False)+'\n')
    plot_diagnostics(output, rows, final_grid)
    write_report(output, rows, summary)
    return output / 'report.html'


def run_diagnostics(data_dir, output_dir=None):
    prior_threads = torch.get_num_threads()
    try:
        # Tiny 64-wide repeated inference is inefficient with very large BLAS
        # thread pools; restore the process setting after the diagnostic stage.
        torch.set_num_threads(min(prior_threads, 4))
        with patch('finesse.Model.run', side_effect=AssertionError('New Finesse powers forbidden in diagnostics')):
            return _run_diagnostics(data_dir, output_dir)
    finally:
        torch.set_num_threads(prior_threads)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parents[2] / 'MLP/stencil/data/run7')
    parser.add_argument('--output', type=Path, help='A new output directory; existing diagnostics are never overwritten.')
    args = parser.parse_args()
    print(run_diagnostics(args.data_dir, args.output))
