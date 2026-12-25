"""Overlay saved run8 feedback candidates on the cached Finesse cost grid.

No inference, fitting, PSO, or new Finesse powers. The map remains the original
coarse cached grid; feedback markers retain their exact off-grid coordinates.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def create_overlay(data_dir=None, output_dir=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import FormatStrFormatter

    from analysis.surrogate_diagnostics.build_stencil_run8_report import read_records
    from utils.cavity_stability import stable_stencil_mask

    data = Path(data_dir or ROOT / 'MLP/stencil/data/run8').resolve()
    output = Path(output_dir or ROOT / 'analysis/surrogate_diagnostics/outputs/stencil_run8_report').resolve()
    rows, record_hashes = read_records(data)
    manifest_path = data / 'experiment_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    grid_path = Path(manifest['diagnostic_grid']['path'])
    grid_hash = hashlib.sha256(grid_path.read_bytes()).hexdigest()
    if grid_hash != manifest['diagnostic_grid']['sha256']:
        raise ValueError('Cached Finesse grid differs from the run8 manifest.')
    with np.load(grid_path, allow_pickle=False) as cached:
        itm, etm, costs = (cached[key].copy() for key in ('ITM_ROC_List', 'ETM_ROC_List', 'cost_grid'))
        completed = cached['completed_grid'].copy()
        settings = json.loads(str(cached['cost_settings']))
        detector = str(cached['pd_name'])
    if (costs.shape != (len(itm), len(etm)) or completed.shape != costs.shape
            or not (np.diff(itm) > 0).all() or not (np.diff(etm) > 0).all()
            or detector != 'p_ITM_p2_i' or settings != {
                'cost_mode': 'full', 'full_perturbation_weight': .5,
                'full_power_weight': .5, 'roc_perturbation_percent': .0033}):
        raise ValueError('Cached Finesse axes or physical objective do not match run8.')
    x, y = np.meshgrid(itm, etm, indexing='ij')
    stable = stable_stencil_mask(np.column_stack((x.ravel(), y.ravel()))).reshape(costs.shape)
    valid = completed & stable & np.isfinite(costs) & (costs > 0)
    if not valid.any():
        raise ValueError('No valid completed Finesse grid costs.')
    background = np.ma.masked_where(~valid, costs)
    best_index = np.unravel_index(np.argmin(np.where(valid, costs, np.inf)), costs.shape)
    grid_best = np.array([itm[best_index[0]], etm[best_index[1]]])
    initial = rows[0]['incumbent_before']
    incumbent = np.asarray(initial['params'])
    coords = np.asarray([r['params'] for r in rows])
    explore = np.asarray([r['kappa'] > 0 for r in rows])
    boxes = np.unique(np.asarray([[*r['local_bounds']['lower'], *r['local_bounds']['upper']]
                                  for r in rows]), axis=0)
    lower, upper = boxes[:, :2].min(axis=0), boxes[:, 2:].max(axis=0)
    padding = (upper - lower) * .12
    zoom_lower, zoom_upper = lower - padding, upper + padding
    local = valid & (x >= zoom_lower[0]) & (x <= zoom_upper[0]) & (y >= zoom_lower[1]) & (y <= zoom_upper[1])
    if not local.any():
        raise ValueError('No cached grid nodes in the saved search neighborhood.')
    best_new = min((r for r in rows if r['finesse_reference_cost'] is not None),
                   key=lambda r: r['finesse_reference_cost'])
    upper_hits = sum(abs(r['params'][1] - r['local_bounds']['upper'][1]) < 1e-6 for r in rows)
    paths = {extension: output / f'ground_truth_overlay.{extension}' for extension in ('png', 'pdf')}
    evidence_path = output / 'ground_truth_overlay_evidence.json'
    if any(path.exists() for path in (*paths.values(), evidence_path)):
        raise FileExistsError('Ground-truth overlay already exists; choose a new output directory.')
    output.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8.1))
    fig.subplots_adjust(left=.065, right=.965, bottom=.19, top=.79, wspace=.28)
    fig.suptitle('Run8 feedback candidates on the Finesse reference cost map', y=.975, fontsize=17)
    cmap = plt.get_cmap('Greys').copy()
    cmap.set_bad('#e7ebef')
    norms = [LogNorm(float(costs[valid].min()), float(costs[valid].max())),
             Normalize(float(costs[local].min()), float(costs[local].max()))]
    for index, (ax, norm) in enumerate(zip(axes, norms)):
        mesh = ax.pcolormesh(x, y, background, shading='nearest', cmap=cmap, norm=norm, rasterized=True)
        for box in boxes:
            ax.add_patch(Rectangle(box[:2], box[2]-box[0], box[3]-box[1],
                                   fill=False, ec='#424242', ls='--', lw=1.3, zorder=3))
        ax.scatter(coords[~explore, 0], coords[~explore, 1], s=43, marker='o',
                   c='#0072b2', edgecolors='white', linewidths=.55, zorder=5)
        ax.scatter(coords[explore, 0], coords[explore, 1], s=65, marker='^',
                   c='#e69f00', edgecolors='#4b3500', linewidths=.65, zorder=6)
        ax.scatter(*incumbent, s=210, marker='*', c='#009e73', edgecolors='black', linewidths=.8, zorder=8)
        ax.scatter(*grid_best, s=105, marker='X', c='#cc3311', edgecolors='white', linewidths=.65, zorder=8)
        ax.scatter(*best_new['params'], s=140, marker='D', facecolors='none',
                   edgecolors='#882255', linewidths=1.7, zorder=9)
        ax.set(xlabel='ITM ROC [m]', ylabel='ETM ROC [m]', aspect='equal')
        ax.grid(alpha=.15, color='#52606d', linewidth=.6)
        colorbar = fig.colorbar(mesh, ax=ax, fraction=.046, pad=.025)
        colorbar.set_label('Finesse reference cost' + (' (log scale)' if index == 0 else ' (linear scale)'))
        if index == 1:
            colorbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.6f'))
        if index == 0:
            ax.set(xlim=(itm.min(), itm.max()), ylim=(etm.min(), etm.max()), title='Full cached domain')
        else:
            ax.set(xlim=(zoom_lower[0], zoom_upper[0]), ylim=(zoom_lower[1], zoom_upper[1]),
                   title='Zoom: local search neighborhood')
            common = dict(fontsize=9, bbox=dict(boxstyle='round,pad=.25', fc='white', alpha=.94, ec='#c4cbd2'),
                          arrowprops=dict(arrowstyle='-', color='#59636e', lw=.8), zorder=10)
            ax.annotate(f'Initial best\n{initial["finesse_reference_cost"]:.8f}',
                        xy=incumbent, xytext=(-85, -35), textcoords='offset points', **common)
            ax.annotate(f'Cached-grid minimum\n{costs[best_index]:.8f}',
                        xy=grid_best, xytext=(12, -43), textcoords='offset points', **common)
            ax.annotate(f'Best new: round {best_new["round"]}\n{best_new["finesse_reference_cost"]:.8f}',
                        xy=best_new['params'], xytext=(-90, -46), textcoords='offset points', **common)
            if upper_hits:
                hits = coords[np.asarray([abs(r['params'][1] - r['local_bounds']['upper'][1]) < 1e-6 for r in rows])]
                ax.annotate(f'{upper_hits}/40 selections at the\nupper ETM search boundary',
                            xy=(float(np.median(hits[:, 0])), float(hits[0, 1])),
                            xytext=(.04, .96), textcoords='axes fraction', va='center', **common)
    legend = [
        Line2D([], [], marker='o', color='none', markerfacecolor='#0072b2', markeredgecolor='white', markersize=8,
               label=f'Exploitation: κ = 0 ({int((~explore).sum())})'),
        Line2D([], [], marker='^', color='none', markerfacecolor='#e69f00', markeredgecolor='#4b3500', markersize=8,
               label=f'Exploration: κ = 0.25 ({int(explore.sum())})'),
        Line2D([], [], marker='*', color='none', markerfacecolor='#009e73', markeredgecolor='black', markersize=13,
               label='Initial / final best Finesse design'),
        Line2D([], [], marker='X', color='none', markerfacecolor='#cc3311', markeredgecolor='white', markersize=9,
               label='Minimum on cached grid'),
        Line2D([], [], marker='D', color='none', markerfacecolor='none', markeredgecolor='#882255', markersize=9,
               label=f'Best new candidate (round {best_new["round"]})'),
        Line2D([], [], color='#424242', ls='--', lw=1.3, label='Saved PSO search bounds'),
    ]
    fig.legend(handles=legend, loc='upper center', bbox_to_anchor=(.5, .93), ncol=3, fontsize=10, frameon=False)
    fig.text(.065, .10, 'All 40 Finesse-evaluated feedback candidates are plotted at their exact coordinates; close selections overlap.', fontsize=10)
    fig.text(.065, .075, 'Background: existing 50 × 50 cached Finesse grid, shown without smoothing. Darker = higher cost; blue-gray = excluded / unavailable.', fontsize=10)
    fig.text(.065, .05, 'The cached-grid minimum is a discrete reference point. PSO internal particles are not included. No new Finesse simulations.', fontsize=10)
    for extension, path in paths.items():
        fig.savefig(path, dpi=180, facecolor='white', bbox_inches='tight', pad_inches=.15)
    plt.close(fig)
    evidence = {'candidate_count': len(rows), 'exploitation_count': int((~explore).sum()),
                'exploration_count': int(explore.sum()), 'upper_etm_boundary_count': upper_hits,
                'initial_best': initial,
                'best_new': {key: best_new[key] for key in ('round', 'params', 'finesse_reference_cost')},
                'cached_grid_minimum': {'params': grid_best.tolist(), 'cost': float(costs[best_index])},
                'cached_grid': {'path': str(grid_path), 'sha256': grid_hash, 'shape': list(costs.shape),
                                'valid_node_count': int(valid.sum()), 'settings': settings},
                'source_records': record_hashes,
                'points': [{key: row[key] for key in ('round', 'params', 'kappa', 'finesse_reference_cost')} for row in rows],
                'new_finesse_simulations': 0}
    evidence_path.write_text(json.dumps(evidence, indent=2, allow_nan=False) + '\n')
    for artifact in record_hashes:
        if hashlib.sha256(Path(artifact['path']).read_bytes()).hexdigest() != artifact['sha256']:
            raise RuntimeError('A source acquisition record changed during plotting.')
    if hashlib.sha256(grid_path.read_bytes()).hexdigest() != grid_hash:
        raise RuntimeError('Cached Finesse grid changed during plotting.')
    return {**{key: str(path) for key, path in paths.items()}, 'evidence': str(evidence_path),
            'candidate_count': len(rows)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'MLP/stencil/data/run8')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    print(json.dumps(create_overlay(args.data_dir, args.output_dir), indent=2))
