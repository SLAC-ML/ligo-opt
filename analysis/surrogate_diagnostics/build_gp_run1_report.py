"""Build the GP run1 findings from saved artifacts; no fitting or simulation."""

from __future__ import annotations

import base64
import csv
import html
import json
from pathlib import Path
import re
import subprocess
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / 'archive/GP/stencil/data/run1'
SAVED = HERE / 'outputs/gp_stencil_run1'
OUT = HERE / 'outputs/gp_stencil_run1_report'


def read(path):
    return json.loads(path.read_text())


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def f(value):
    return f'{value:.7g}'


def plot_finesse_chosen_points(grid, rounds, initial, best):
    """Overlay every saved proposal on the original cached Finesse cost grid."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    xy = np.array([r['physical_record']['params'] for r in rounds])
    numbers = np.array([r['round'] for r in rounds])
    assert len(rounds) == 40 and np.array_equal(numbers, np.arange(1, 41))
    shape = grid['all_five_stable'].shape
    xx, yy = [grid['inputs'][:, j].reshape(shape) for j in range(2)]
    costs = grid['cached_finesse_cost']
    eligible = grid['all_five_stable'] & np.isfinite(costs) & (costs > 0)
    background = np.ma.masked_where(~eligible, costs)
    cost_norm = LogNorm(vmin=costs[eligible].min(), vmax=costs[eligible].max())
    round_norm = matplotlib.colors.Normalize(vmin=numbers.min(), vmax=numbers.max())

    # Group nearby revisits solely to position labels. Every original point is
    # still drawn at its exact ROC coordinates, without jitter or snapping.
    distance = np.linalg.norm(xy[:, None] - xy[None, :], axis=2)
    remaining = set(range(len(xy)))
    groups = []
    while remaining:
        group = {min(remaining)}
        frontier = list(group)
        while frontier:
            point = frontier.pop()
            neighbours = set(np.flatnonzero(distance[point] < 120)) & remaining - group
            group.update(neighbours)
            frontier.extend(neighbours)
        remaining.difference_update(group)
        groups.append(sorted(group))
    cluster = np.array(max(groups, key=len))
    low, high = xy[cluster].min(axis=0), xy[cluster].max(axis=0)
    padding = np.maximum((high - low) * .35, [45, 25])
    low, high = low - padding, high + padding

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8), constrained_layout=True,
                             gridspec_kw={'width_ratios': [1.35, 1]})
    for ax in axes:
        image = ax.pcolormesh(xx, yy, background, shading='auto', cmap='Greys', norm=cost_norm)
        ax.contour(xx, yy, background, levels=[.003], colors='#008f86', linewidths=1.2)
        ax.plot(xy[:, 0], xy[:, 1], color='#b47a3e', alpha=.45, lw=.9, zorder=2)
        points = ax.scatter(xy[:, 0], xy[:, 1], c=numbers, cmap='plasma', norm=round_norm,
                            s=65, edgecolors='#18232f', linewidths=.55, zorder=4)
        ax.set(xlabel='ITM ROC (m)', ylabel='ETM ROC (m)', facecolor='#dce3e8')

    ax = axes[0]
    ax.set_title('All 40 GP choices over cached Finesse full cost')
    ax.set_xlim(xx.min() - 35, xx.max() + 35)
    ax.set_ylim(yy.min() - 35, yy.max() + 35)
    ax.scatter(*initial['params'], marker='D', s=90, c='white', edgecolors='black',
               linewidths=1.3, zorder=5)
    ax.scatter(*best['params'], marker='*', s=270, c='#1ac9aa', edgecolors='black',
               linewidths=1.1, zorder=6)
    ax.add_patch(Rectangle(low, *(high - low), fill=False, linestyle='--',
                           linewidth=1.2, edgecolor='#195b9b', zorder=5))
    for group in groups:
        location = xy[group].mean(axis=0)
        if len(group) == len(cluster) and np.array_equal(group, cluster):
            label, offset = f'{len(cluster)} nearby choices\n(detail at right)', (28, 28)
        else:
            labels = [str(numbers[i]) for i in group]
            label = ', '.join(labels[:3])
            if len(labels) > 3:
                label += '\n' + ', '.join(labels[3:])
            offset = (12, -23) if location[1] > 3900 else (13, 15)
            if numbers[group[0]] == 8:
                label += ' (best online)'
                offset = (15, -25)
        ax.annotate(label, location, xytext=offset, textcoords='offset points', fontsize=8,
                    bbox={'boxstyle': 'round,pad=.2', 'facecolor': 'white', 'alpha': .9, 'edgecolor': 'none'},
                    arrowprops={'arrowstyle': '-', 'color': '#46535e', 'lw': .7}, zorder=7)
    ax.legend(handles=[
        Line2D([], [], color='#b47a3e', lw=1, label='Evaluation order (1 → 40)'),
        Line2D([], [], color='#008f86', lw=1.2, label='True cost = 0.003'),
        Line2D([], [], marker='D', color='black', markerfacecolor='white', linestyle='none', label='Initial incumbent'),
        Line2D([], [], marker='*', color='black', markerfacecolor='#1ac9aa', markersize=12,
               linestyle='none', label=f"Best online (round {best['round']})")],
        loc='lower left', fontsize=8, framealpha=.95)
    fig.colorbar(image, ax=ax, label='Cached Finesse full cost (log scale)', fraction=.045, pad=.025)

    ax = axes[1]
    ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]),
           title=f'Close-up: {len(cluster)} nearby choices, labelled by round')
    # Put labels on two shelves to keep the exact, tightly spaced markers visible.
    order = cluster[np.argsort(xy[cluster, 0])]
    for side, indices in enumerate(np.array_split(order, 2)):
        indices = indices[np.argsort(xy[indices, 1])]
        for label_y, i in zip(np.linspace(.07, .93, len(indices)), indices):
            ax.annotate(str(numbers[i]), xy[i], xytext=(.03 if side == 0 else .97, label_y),
                        textcoords='axes fraction', ha='left' if side == 0 else 'right',
                        fontsize=9, weight='bold',
                        bbox={'boxstyle': 'round,pad=.18', 'facecolor': 'white', 'alpha': .92, 'edgecolor': '#c6cdd4'},
                        arrowprops={'arrowstyle': '-', 'color': '#46535e', 'lw': .7}, zorder=7)
    fig.colorbar(points, ax=ax, label='GP iteration / feedback round',
                 ticks=[1, 10, 20, 30, 40], fraction=.045, pad=.025)
    fig.savefig(OUT / 'finesse_chosen_points.png', dpi=180)
    fig.savefig(OUT / 'finesse_chosen_points.pdf')
    plt.close(fig)
    with (OUT / 'chosen_points.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['round', 'itm_roc_m', 'etm_roc_m', 'finesse_full_cost', 'selection_rule'])
        writer.writerows([r['round'], *r['physical_record']['params'], r['physical_record']['cost'],
                          r['proposal']['selection_rule']] for r in rounds)


def render_report(source):
    """Use the established renderer when available, embedding local evidence."""
    # Pandoc is the renderer used by the other findings; images are embedded so
    # the report can be shared independently of the repository.
    pandoc = shutil.which('pandoc')
    if not pandoc:
        raise RuntimeError('Pandoc is required to render the standalone findings HTML.')
    style = OUT / 'report.css'
    style.write_text('body{font:16px/1.55 system-ui,sans-serif;max-width:1200px;'
                     'margin:36px auto;padding:0 24px;color:#18232f}'
                     'table{border-collapse:collapse;display:block;overflow-x:auto;'
                     'margin:24px 0}th,td{border:1px solid #d8dde5;padding:8px 12px;'
                     'text-align:left}th{background:#edf2f7}img{max-width:100%;height:auto}'
                     'h1,h2{line-height:1.25}a{color:#135a9d}')
    destination = source.with_suffix('.html')
    subprocess.run([pandoc, str(source), '--standalone', '--embed-resources',
                    '--resource-path', str(HERE), '--css', str(style),
                    '--metadata', 'title=GP run1 findings', '-o', str(destination)],
                   cwd=HERE, check=True)
    document = destination.read_text()
    # Keep linked CSV/JSON evidence portable too, matching earlier reports.
    def embed(match):
        relative = html.unescape(match.group(1))
        path = HERE / relative
        if path.suffix not in ('.json', '.csv') or not path.is_file():
            return match.group(0)
        mime = 'application/json' if path.suffix == '.json' else 'text/csv'
        data = base64.b64encode(path.read_bytes()).decode('ascii')
        return f'href="data:{mime};base64,{data}" download="{html.escape(path.name)}"'
    destination.write_text(re.sub(r'href="([^\"]+)"', embed, document))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    saved = {stage: read(SAVED / stage / 'summary.json') for stage in ('base', 'final')}
    result = read(DATA / 'final_result.json')
    rounds = result['rounds']
    n = np.array([r['round'] for r in rounds])
    truth = np.array([r['physical_record']['cost'] for r in rounds])
    plugin = np.array([r['proposal']['cost_at_mean_targets'] for r in rounds])
    q10, median, q90 = [np.array([r['proposal'][k] for r in rounds]) for k in
                       ('sampled_cost_q10', 'sampled_cost_median', 'sampled_cost_q90')]
    fallback = np.array([r['proposal']['selection_rule'] == 'zero_ei_cost_q10_fallback' for r in rounds])
    initial = result['best_verified']
    best = result['best_online']
    valid = [saved['base']['validation']] + [r['validation'] for r in rounds]
    all_fits = [read(ROOT / 'archive/GP/stencil/models/run1' / name) for name in
                ['base_fit.json'] + [f'round{i}_fit.json' for i in range(1, 41)]]
    # Fit files use the same schema as the embedded summary fit records.
    fits = [output for fit in all_fits for output in fit['outputs']]
    attempts = [attempt for output in fits for attempt in output['attempts']]
    failed_attempts = sum(not a['success'] for a in attempts)
    no_success = sum(not any(a['success'] for a in output['attempts']) for output in fits)
    power_keys = ('nominal', 'ITM_plus', 'ITM_minus', 'ETM_plus', 'ETM_minus')
    true_power = np.array([[r['physical_record']['powers'][k] for k in power_keys] for r in rounds])
    predicted_power = np.array([r['proposal']['predicted_powers'] for r in rounds])
    true_delta = true_power[:, 1:] - true_power[:, :1]
    pred_delta = predicted_power[:, 1:] - predicted_power[:, :1]
    online = {'count': len(rounds), 'accepted': sum(r['accepted_for_training'] for r in rounds),
              'best_cost': float(truth.min()), 'mean_cost': float(truth.mean()),
              'median_cost': float(np.median(truth)), 'last_cost': float(truth[-1]),
              'nominal_mae_w': float(np.abs(predicted_power[:, 0] - true_power[:, 0]).mean()),
              'response_mae_w': float(np.abs(pred_delta - true_delta).mean()),
              'zero_response_mae_w': float(np.abs(true_delta).mean()),
              'plugin_cost_mae': float(np.abs(plugin - truth).mean()),
              'fallback_count': int(fallback.sum()), 'below_q10_count': int((truth < q10).sum()),
              'within_q10_q90_count': int(((truth >= q10) & (truth <= q90)).sum()),
              'above_q90_count': int((truth > q90).sum())}

    grid = {}
    arrays = {}
    for stage in ('base', 'final'):
        with np.load(SAVED / stage / 'predictions.npz', allow_pickle=False) as z:
            arrays[stage] = {k: z[k] for k in z.files}
        z = arrays[stage]
        tc, pc = z['cached_finesse_cost'].ravel(), z['plugin_cost'].ravel()
        eligible = z['all_five_stable'].ravel() & np.isfinite(tc) & (tc > 0)
        indices = np.flatnonzero(eligible)
        pred_order = indices[np.lexsort((indices, np.where(np.isfinite(pc[indices]), pc[indices], np.inf)))]
        true_order = indices[np.lexsort((indices, tc[indices]))]
        selected = pred_order[0]
        grid[stage] = {**saved[stage]['grid']['shape'], 'selected_flat_index': int(selected),
                       'selected_params': z['inputs'][selected].tolist(),
                       'selected_predicted_cost': float(pc[selected]), 'selected_true_cost': float(tc[selected]),
                       'selected_true_rank': int(np.flatnonzero(true_order == selected)[0] + 1),
                       'selected_gap_percent': float(100 * (tc[selected] / tc[true_order[0]] - 1)),
                       'top50_overlap': len(set(pred_order[:50]) & set(true_order[:50])) / 50,
                       'cached_best_cost': float(tc[true_order[0]]),
                       'cached_best_params': z['inputs'][true_order[0]].tolist()}

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), constrained_layout=True)
    ax = axes[0]
    ax.plot(n, truth, 'o-', ms=4, label='New Finesse evaluations')
    ax.plot(n, np.minimum.accumulate(truth), label='Best online so far', color='#218739', lw=2)
    ax.axhline(initial['cost'], color='#c23838', ls='--', label='Initial-training incumbent')
    ax.set(yscale='log', xlabel='Round', ylabel='Physical full cost', title='Online search: no new incumbent')
    ax.legend(fontsize=8)
    xy = np.array([r['physical_record']['params'] for r in rounds])
    ax = axes[1]
    ax.plot(xy[:, 0], xy[:, 1], color='0.8', lw=1, zorder=0)
    points = ax.scatter(xy[:, 0], xy[:, 1], c=n, cmap='viridis', s=30)
    ax.scatter(*initial['params'], marker='*', c='#c23838', s=170, label='Initial incumbent')
    ax.scatter(*best['params'], marker='*', c='#218739', s=170, label='Best online (round 8)')
    ax.set(xlabel='ITM ROC (m)', ylabel='ETM ROC (m)', title='Evaluated geometries')
    ax.legend(fontsize=8)
    fig.colorbar(points, ax=ax, label='Round')
    fig.savefig(OUT / 'online_trajectory.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for ax, key, label in zip(axes, ('nominal_power_mae_w', 'delta_mae_w', 'full_cost_mae'),
                              ('Nominal-power MAE (W)', 'Signed-response MAE (W)', 'Full-cost MAE')):
        ax.plot(range(41), [v[key] for v in valid], marker='.', color='#2166ac')
        ax.set(xlabel='Checkpoint round (0 = base)', ylabel=label, title='Same 15 validation designs')
        if key == 'delta_mae_w':
            ax.axhline(valid[0]['zero_response_delta_mae_w'], color='#c23838', ls='--', label='Zero-response baseline')
            ax.set_yscale('log')
            ax.legend(fontsize=8)
    fig.savefig(OUT / 'validation_errors.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    ax = axes[0]
    ax.fill_between(n, q10, q90, color='#bdd7e7', alpha=.8, label='Posterior cost q10–q90')
    ax.plot(n, median, color='#2166ac', label='Posterior cost median')
    ax.plot(n, truth, 'o', ms=4, color='#b2182b', label='Finesse cost')
    ax.set(yscale='log', xlabel='Round', ylabel='Physical cost', title='Cost distributions are pessimistic at selected points')
    ax.legend(fontsize=8)
    ax = axes[1]
    ei = np.array([r['proposal']['expected_improvement'] for r in rounds])
    ax.bar(n, ei * 1e7, color=np.where(fallback, '#d9a441', '#2166ac'))
    ax.scatter(n[fallback], np.zeros(fallback.sum()), marker='x', c='#b27600', label='Zero-EI fallback')
    ax.set(xlabel='Round', ylabel='Sampled EI × 10⁷', title=f'{fallback.sum()}/40 rounds use lower-quantile fallback')
    ax.legend(fontsize=8)
    fig.savefig(OUT / 'acquisition_diagnostics.png', dpi=150)
    plt.close(fig)

    z = arrays['base']
    shape = z['all_five_stable'].shape
    xx, yy = z['inputs'][:, 0].reshape(shape), z['inputs'][:, 1].reshape(shape)
    mask = z['all_five_stable']
    maps = [z['cached_finesse_cost'], arrays['base']['plugin_cost'], arrays['final']['plugin_cost']]
    positive = np.concatenate([v[mask & np.isfinite(v) & (v > 0)] for v in maps])
    norm = LogNorm(vmin=positive.min(), vmax=positive.max())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for ax, values, label in zip(axes, maps, ['Cached Finesse', 'GP base plug-in cost', 'GP final plug-in cost']):
        view = np.ma.masked_where(~mask | ~np.isfinite(values), values)
        im = ax.pcolormesh(xx, yy, view, shading='auto', norm=norm, cmap='viridis')
        ax.contour(xx, yy, np.ma.masked_where(~mask, maps[0]), levels=[.003], colors='white', linewidths=.8)
        ax.set(xlabel='ITM ROC (m)', ylabel='ETM ROC (m)', title=label, facecolor='#ddd')
    fig.colorbar(im, ax=axes, label='Full cost (shared log scale)', shrink=.85)
    fig.savefig(OUT / 'grid_comparison.png', dpi=150)
    plt.close(fig)

    plot_finesse_chosen_points(arrays['base'], rounds, initial, best)

    # Historical numbers come from completed saved audits, not copied prose.
    old = read(HERE / 'outputs/stencil_run5_checkpoints/summary.json')
    old_online = old['online']
    old_rows = []
    with (HERE / 'outputs/stencil_run5_checkpoints/cohort_metrics.csv').open() as stream:
        old_rows = list(csv.DictReader(stream))
    online_rows = []
    for name in ('stencil_run1', 'stencil_run4', 'stencil_run5'):
        m = old_online[name]
        online_rows.append([name.replace('stencil_', 'MLP stencil '), f(m['best_true_full_cost']),
                            m['best_true_full_cost_round'], f(m['true_full_cost_mean']), f(m['delta_mae'])])
    online_rows.append(['GP run1', f(online['best_cost']), best['round'], f(online['mean_cost']), f(online['response_mae_w'])])
    accuracy_rows = []
    for row in old_rows:
        if row['cohort'] == 'initial_validation_stable' and row['model_label'] in ('run4_base','run4_final','run5_base','run5_final','stencil_run4_base','stencil_run4_final','stencil_run5_base','stencil_run5_final'):
            accuracy_rows.append([row['model_label'], f(float(row['nominal_power_mae_w'])),
                                  f(float(row['delta_mae_w'])), f(float(row['delta_to_zero_response_ratio'])), f(float(row['full_cost_mae']))])
    for stage in ('base', 'final'):
        m = saved[stage]['validation']
        accuracy_rows.append([f'GP {stage}', f(m['nominal_power_mae_w']), f(m['delta_mae_w']),
                              f(m['delta_to_zero_response_ratio']), f(m['full_cost_mae'])])
    train_rows = [[stage, saved[stage]['training']['design_count'],
                   f(saved[stage]['training']['nominal_power_mae_w']), f(saved[stage]['training']['delta_mae_w']),
                   f(saved[stage]['training']['full_cost_mae'])] for stage in ('base', 'final')]
    grid_rows = [[stage, f(g['global_cost_mae_finite_only']), f(g['core_cost_mae_finite_only']),
                 f(g['global_spearman']), f(g['core_spearman']),
                 f"{100*g['low_cost_region_overlap']['recall']:.1f}%", g['selected_true_rank'],
                 f"{g['selected_gap_percent']:.3f}%", f"{100*g['top50_overlap']:.0f}%"] for stage, g in grid.items()]
    uncertainty_rows = []
    scale = saved['base']['model']['target_scale']
    names = ('z0', 'a_ITM', 'b_ITM', 'a_ETM', 'b_ETM')
    for index, name in enumerate(names):
        b = saved['base']['validation']['target_uncertainty']['per_output'][name]
        e = saved['final']['validation']['target_uncertainty']['per_output'][name]
        uncertainty_rows.append([name, f(e['mae']), f(e['mean_latent_std']),
                                 f"{100*b['coverage_95_percent']:.1f}%", f"{100*e['coverage_95_percent']:.1f}%",
                                 f(scale[index] * .001)])
    evidence = {'online': online, 'best_online': best, 'best_verified': initial, 'grid': grid,
                'fit_status': {'attempts': len(attempts), 'failed_attempts': failed_attempts,
                               'output_fits': len(fits), 'output_fits_without_success': no_success},
                'source_role': 'Saved run data and existing development diagnostics; no training or simulation.'}
    (OUT / 'summary.json').write_text(json.dumps(evidence, indent=2) + '\n')
    better_old = 100 * (1 - best['cost'] / old_online['stencil_run1']['best_true_full_cost'])
    worse_initial = 100 * (best['cost'] / initial['cost'] - 1)
    base, final = saved['base']['validation'], saved['final']['validation']
    audit_path = HERE / 'outputs/gp_stencil_run1_audit/summary.json'
    audit_paragraph = ''
    coverage_paragraph = ''
    if audit_path.is_file():
        audit = read(audit_path)
        chain, provenance = audit['checkpoint_chain'], audit['provenance']
        if not chain['all_checkpoint_checks_passed'] or not provenance['source_hashes_unchanged']:
            raise ValueError('Independent source/checkpoint audit did not pass.')
        audit_paragraph = (
            f"The independent saved-artifact audit verifies all **{chain['verified_link_count']}** "
            "checkpoint/feedback/parent links, exact conditioning populations, frozen normalization "
            "and exclusion of validation geometries. Original source hashes match; "
            f"**{provenance['source_file_count']}** audited files remain unchanged. Recomputed physical "
            f"costs agree within **{audit['online']['maximum_cost_recompute_error']:.3g}**. "
            "This checks saved-artifact consistency, rather than replaying the historical execution."
        )
        coverage = audit['online']['target_prequential_coverage']
        coverage_paragraph = (
            "On the adaptively selected online designs, the original latent target intervals cover "
            f"**{coverage['coverage_95_percent'] * 100:.0f}%** of the 200 target cells at nominal 95%, "
            f"and **{coverage['coverage_68_percent'] * 100:.0f}%** at nominal 68%. "
            "Broad target intervals therefore coexist with predominantly high sampled costs. "
            "The objective takes absolute response magnitudes, so uncertainty around small signed "
            "responses can increase sampled cost even when the true response lies near the mean. "
            "That mechanism is consistent with these diagnostics; this analysis does not isolate it "
            "from mean error or the independent-head assumption."
        )
    report = f'''# GP run1: a competitive online minimum, but no improvement over the initial incumbent

## Main result

**All 40 feedback rounds completed, but none improved the best initial-training design.**
The best new Finesse evaluation is **{best['cost']:.12f} in round {best['round']}**,
at ITM **{best['params'][0]:.9f} m**, ETM **{best['params'][1]:.9f} m**.
It is **{better_old:.3f}% lower** than the best online result from the earlier MLP stencil runs,
but **{worse_initial:.5f}% higher** than GP's already known training incumbent
**{initial['cost']:.12f}**. Keep that initial incumbent at
ITM **{initial['params'][0]:.9f} m**, ETM **{initial['params'][1]:.9f} m**.

This is a promising local search result, not evidence of an accurate general surrogate.
Final validation signed-response MAE is **{final['delta_mae_w']:.4f} W**,
**{final['delta_to_zero_response_ratio']:.2f}×** the zero-response baseline.
The acquisition uses its zero-EI fallback in **{online['fallback_count']}/40 rounds**;
the true cost lies below its predicted tenth percentile in **{online['below_q10_count']}/40**.
The global model and its uncertainty need attention before treating another full run as a reliable improvement strategy.

This report reads saved labels, predictions, fit logs and earlier audits. It does not retrain, run PSO,
or solve new Finesse powers. See the [executed notebook](results_overview_gp_run1.ipynb).

## Experiment and comparison scope

The run uses five independent float64 Matérn-5/2 ARD GPs for `z0, a_ITM, b_ITM, a_ETM, b_ETM`.
Inputs are the two ROCs. Nominal power is `expm1(z0)`; signed responses are `b ± a`.
The initial 80 training designs (63 original plus 17 supplemental) and 15 validation designs
are the stencil run4 cohort. Forty successful feedback stencils increase conditioning to 120 designs.
Validation never conditions the GP or defines the incumbent. It remains an already examined development
cohort across this project, rather than a fresh final test.

{audit_paragraph}

The saved backend is GPyTorch on CUDA device 3 with float64 arithmetic. Each head fits two length scales
and a variance by marginal likelihood, with three starts per stage. Initial target mean/std stay frozen.
The model uses fixed standardized noise variance `1e-6` and separate jitter `1e-10`.
The all-five stability gate, fixed-nominal-q perturbations of 0.33%, and physical full-cost formula remain.
PSO maximizes sampled expected improvement using 1,024 fixed Sobol-normal samples within each round;
it does not minimize the decoded posterior-mean cost used for the diagnostic maps.

Compared with the MLP experiments, model family, fitting objective, uncertainty and acquisition change together.
There is one adaptive trajectory; this does not isolate a causal benefit of GPs or establish repeatability.

## Original online results

{table(['Run', 'Best online cost', 'Best round', 'Mean online cost', 'Online response MAE (W)'], online_rows)}

GP median online cost is **{online['median_cost']:.9f}**, mean **{online['mean_cost']:.9f}**,
and last-round cost **{online['last_cost']:.9f}**. The good round-8 minimum does not imply
consistently better proposals: the mean is higher than in the cited MLP stencil runs.
Acquisition may deliberately explore, so average proposal cost is a search-efficiency description,
not a same-location surrogate-accuracy comparison.

Original pre-feedback GP nominal MAE is **{online['nominal_mae_w']:.6g} W**;
signed-response MAE is **{online['response_mae_w']:.6g} W**, against a zero-response
baseline of **{online['zero_response_mae_w']:.6g} W** on its own proposals.
Plug-in cost MAE is **{online['plugin_cost_mae']:.6g}**. These original predictions are kept separate
from the final model's exposed training reconstruction.

![Online costs and evaluated geometries](outputs/gp_stencil_run1_report/online_trajectory.png)

### Where the GP chose to evaluate on the Finesse ROC landscape

![All 40 chosen points across iterations over the true cached Finesse ITM/ETM ROC cost map](outputs/gp_stencil_run1_report/finesse_chosen_points.png)

The background is the saved **Finesse full-cost grid**, with ITM ROC on the horizontal axis and ETM ROC
on the vertical axis. Colored markers show all **40 original chosen designs** at their exact coordinates;
color gives the iteration, and the thin connecting line follows evaluation order. Labels identify the
iterations, with close revisits grouped on the full map and individually labelled in the right-hand close-up.
The star marks round 8's best online design; the diamond marks the initial-training incumbent.
Gray-blue regions fail the all-five geometric stability gate. The teal contour marks true cost 0.003.

The close-up enlarges the same cached 50×50 grid; its large background cells are not additional Finesse
samples. Connecting lines indicate order only. The overlay uses the saved feedback geometries and does
not interpolate or move the chosen points. Download the [plot as PDF](outputs/gp_stencil_run1_report/finesse_chosen_points.pdf)
or the [coordinates and verified costs for all 40 points](outputs/gp_stencil_run1_report/chosen_points.csv).

The initial incumbent is an existing Finesse-labeled training design (`base_500.h5:design_17`).
Earlier reports quoted their best *online* designs; recognizing this training incumbent does not mean
the GP discovered a new lower cost. The cached-grid best is a third candidate set, with cost
**{grid['base']['cached_best_cost']:.12f}**. It is used only for development diagnostics and never sets this run's incumbent.

## Training accuracy does not transfer to validation

{table(['GP stage', 'Training designs', 'Nominal MAE (W)', 'Response MAE (W)', 'Full-cost MAE'], train_rows)}

The very small training errors show close interpolation of conditioning labels. Base and final training
metrics have different populations (80 versus 120), so their difference is not a matched-cohort improvement score.

{table(['Checkpoint / same 15 validation designs', 'Nominal MAE (W)', 'Response MAE (W)', 'Response / zero baseline', 'Full-cost MAE'], accuracy_rows)}

Within the GP, response MAE improves **{100*(1-final['delta_mae_w']/base['delta_mae_w']):.1f}%**
and nominal MAE **{100*(1-final['nominal_power_mae_w']/base['nominal_power_mae_w']):.1f}%** from base to final,
but both remain poor on held-out locations. The zero-response baseline is
**{final['zero_response_delta_mae_w']:.6f} W**. Response sign accuracy changes from
**{100*base['response_sign_accuracy']:.1f}%** to **{100*final['response_sign_accuracy']:.1f}%**.
All fifteen predicted costs are finite, so the reported MAEs do not hide discarded invalid validation predictions.
The response/cost errors were lower at round 2 than at round 40; more conditioning data did not monotonically
improve this fixed validation cohort. No checkpoint was selected retrospectively by these metrics.

![Validation accuracy through all checkpoints](outputs/gp_stencil_run1_report/validation_errors.png)

## Acquisition and uncertainty

The first fourteen proposals all used the lower-cost-q10 fallback after sampled EI was zero.
Across the full run, **{online['fallback_count']}** proposals use that rule and **{40-online['fallback_count']}** use positive sampled EI.
Zero Monte Carlo EI means none of the finite sample improvements contributed at the selected candidate;
it does not prove that exact expected improvement is mathematically zero.

Actual Finesse cost is below q10 in **{online['below_q10_count']}/40**, inside q10–q90 in
**{online['within_q10_q90_count']}/40**, and above q90 in **{online['above_q90_count']}/40**.
The posterior cost distributions are predominantly pessimistic at selected locations. This is a warning
for acquisition behavior, not a formal calibration test on independent random designs: these points were
chosen adaptively using the same posterior. Plug-in mean-head costs and nonlinear posterior cost quantiles
describe different quantities and should not be interchanged.

{coverage_paragraph}

![Acquisition diagnostics](outputs/gp_stencil_run1_report/acquisition_diagnostics.png)

{table(['Latent output', 'Final MAE', 'Final mean latent SD', 'Base 95% coverage', 'Final 95% coverage', 'Raw observation-noise SD'], uncertainty_rows)}

Units are log1p power for `z0` and W for the other four outputs. There are only fifteen labels per head;
the 75 output cells are not 75 independent geometries. Nominal and ITM-even 95% interval coverage is
80% at the final checkpoint. Large intervals for other heads can cover labels despite poor mean predictions.
Latent intervals exclude observation noise and jitter and are not cost confidence bounds.

The fixed standardized noise implies raw observation SD of about **10.65 mW** for `a_ITM`,
**14.64 mW** for `a_ETM`, and **6.29 mW** for `b_ETM`, while the best online design's total signed
responses are roughly **2.7–3.5 mW**. This is a useful smoothing/noise-scale hypothesis to test;
it is not proof of the cause, and observation noise is not an irreducible floor added to the latent acquisition draws.

## Cached grid: broad basin and fine ordering

The same 50×50 cached Finesse grid contains **1,946** all-five-stable points and a **697-point** core
with true cost below 0.003. All GP costs on those stable points are finite.
Basin overlap compares the model's lowest 697 points with the true core; it does not measure whether
697 model predictions fall below the numerical threshold 0.003. Global top-50 overlap compares the
lowest fifty predictions and true costs across all 1,946 stable points.

{table(['GP', 'Global cost MAE', 'Core cost MAE', 'Global Spearman', 'Core Spearman', 'Basin overlap', 'Selected true rank / 1946', 'Selected gap', 'Global top-50 overlap'], grid_rows)}

Feedback reduces average cost error, but basin overlap falls from **66.6% to 59.4%** and core rank
correlation from **0.2895 to 0.1641**. Lower average error does not preserve local ordering.
The single selected grid minimum does improve: true rank **561 → 269**, and gap above the cached
best **15.94% → 6.35%**. That narrower improvement coexists with weaker region-wide ranking and
top-fifty overlap (**6% → 2%**).
The base plug-in grid minimum selects {tuple(grid['base']['selected_params'])} m, true cost
**{grid['base']['selected_true_cost']:.9f}**; final selects {tuple(grid['final']['selected_params'])} m,
true cost **{grid['final']['selected_true_cost']:.9f}**. These diagnostic mean-head minima are not the
actual sampled-EI acquisition choices. Grid ranks use flat-index tie breaking; Spearman uses average tie ranks.

![GP and cached Finesse cost maps, shared logarithmic color scale](outputs/gp_stencil_run1_report/grid_comparison.png)

White contours mark the true cost<0.003 region; gray points fail the external geometry gate.
The cached grid is already examined development evidence, with costs rather than five true powers per point.
It cannot establish grid-wide response accuracy or a continuous global optimum.

## Fit status and recommended next step

Of **{len(attempts)} optimizer starts**, **{failed_attempts}** report unsuccessful termination;
**{no_success}/{len(fits)} head fits** have no successful start. Final `z0` reports abnormal termination
for all three starts. Its best marginal likelihood changes only slightly from the warm start, so these flags
alone do not prove a corrupted checkpoint. They should be resolved before treating hyperparameters as reliably converged.

Retain the initial-training incumbent and use this run as a diagnostic baseline. Before another forty-round
experiment, inspect the saved small-response stencils around the good region, the largest validation errors,
and head-wise noise scales. A controlled offline sensitivity check of fit tolerance/noise assumptions and
acquisition sampling would help separate numerical termination, response smoothing, and sparse-sample EI effects.
Change one factor at a time and compare the same development geometries. Any later claim of improved
generalization needs fresh evaluation designs and repeated search seeds.

No settings or original run artifacts were changed by this report.

## Reproducible evidence

- [Computed overview metrics](outputs/gp_stencil_run1_report/summary.json)
- [Saved base metrics](outputs/gp_stencil_run1/base/summary.json)
- [Saved final metrics](outputs/gp_stencil_run1/final/summary.json)
- [Base diagnostic maps](outputs/gp_stencil_run1/base/report.html)
- [Final diagnostic maps](outputs/gp_stencil_run1/final/report.html)
- [Executed notebook](results_overview_gp_run1.ipynb)

Rebuild using `/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_gp_run1_report`.
'''
    if audit_path.is_file():
        report += '''
- [Saved-artifact audit and source checks](outputs/gp_stencil_run1_audit/summary.json)
- [Original online predictions and recomputed costs](outputs/gp_stencil_run1_audit/online_rounds.csv)
- [Validation at all 41 stages](outputs/gp_stencil_run1_audit/validation_by_round.csv)
- [Checkpoint chain checks](outputs/gp_stencil_run1_audit/checkpoint_chain.csv)

Recompute the saved-artifact audit with
`/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.gp_run1_audit`.
'''
    destination = HERE / 'GP_RUN1_FINDINGS.md'
    destination.write_text(report)
    render_report(destination)
    print(destination)
    print(destination.with_suffix('.html'))
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    main()
