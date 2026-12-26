"""Build and optionally execute the saved-results direct-cost run1 overview.

Use the ligoopt Python executable and --execute.  The notebook reads existing
labels, predictions, histories, and figures; it never trains or runs Finesse.
The established IPython executor avoids a new nbclient dependency.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys
import textwrap

# Shared legacy builders import sibling helpers by their script names. Keep
# those imports available for both ``python path/to/script.py`` and ``-m``.
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from build_run4_notebook import make_cell
from build_run7_notebook import execute_notebook


TARGET = HERE / "results_overview_direct_cost_run1.ipynb"


def build_notebook():
    sections = [
        ("markdown", r"""
        # Direct-cost run1: can the current MLP learn the cost surface?

        This diagnostic replaces the five stencil outputs with one output for
        standardized **log full cost**, retaining the two nominal ROCs and
        64 → 64 SiLU backbone. It uses only stencil run4's eligible initial
        **80 training + 15 validation designs**. Five seeds receive the same
        1,000-epoch / 13,000-update budget. Each checkpoint is selected using
        validation loss. The separate capacity probe uses 5,000 epochs and
        training-only selection, with zero weight decay.

        This notebook reads saved artifacts. It performs no training, inference,
        beam tracing, PSO, or Finesse simulation. The cached grid is an already
        examined development benchmark, not an independent test. A predicted
        minimum is checked against its **saved grid cost**, without launching
        a continuous optimization or verifying a new design.

        See [the findings](DIRECT_COST_RUN1_FINDINGS.html) and
        [stencil run4](STENCIL_RUN4_FINDINGS.html).
        """),
        ("code", """
        from pathlib import Path
        import csv, hashlib, html, json
        import numpy as np
        import matplotlib.pyplot as plt
        from IPython.display import display, Image, HTML, Markdown

        ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
                    if (p / 'run.py').is_file() and (p / 'archive/MLP/direct_cost').is_dir())
        DATA = ROOT / 'archive/MLP/direct_cost/data/run1'
        MODELS = ROOT / 'archive/MLP/direct_cost/models/run1'
        OUTPUT = ROOT / 'analysis/surrogate_diagnostics/outputs/direct_cost_run1'
        summary = json.loads((OUTPUT / 'summary.json').read_text())
        audit_path = OUTPUT.parent / 'direct_cost_run1_audit/summary.json'
        audit = json.loads(audit_path.read_text()) if audit_path.is_file() else {}
        capacity_grid = audit.get('fits', {}).get('capacity_probe')
        frozen = json.loads((DATA / 'manifest.json').read_text())
        manifest = frozen['source_manifest']
        config = json.loads((DATA / 'run_config.json').read_text())
        with np.load(DATA / 'targets.npz', allow_pickle=False) as saved:
            targets = {key: saved[key].copy() for key in saved.files}
        with np.load(OUTPUT / 'predictions.npz', allow_pickle=False) as saved:
            predictions = {key: saved[key].copy() for key in saved.files}
        with (DATA / 'targets.csv').open(newline='') as stream:
            records = list(csv.DictReader(stream))
        seeds = [checkpoint['seed'] for checkpoint in summary['checkpoints']]
        histories = {seed: json.loads((MODELS / f'seed{seed}/history.json').read_text())
                     for seed in seeds}
        metrics = summary['models']
        assert len(seeds) == 5 and targets['train_inputs'].shape == (80, 2)
        assert targets['validation_inputs'].shape == (15, 2)
        assert summary['benchmark']['stable_count'] == 1946
        assert summary['benchmark']['core_count'] == 697

        def table(rows, columns=None):
            if not rows:
                return
            columns = columns or list(dict.fromkeys(key for row in rows for key in row))
            def render(value):
                if isinstance(value, (float, np.floating)):
                    value = f'{value:.6g}'
                return html.escape(str(value))
            header = ''.join('<th>' + render(key) + '</th>' for key in columns)
            body = ''.join('<tr>' + ''.join('<td>' + render(row.get(key, '—')) + '</td>'
                                          for key in columns) + '</tr>' for row in rows)
            display(HTML('<table><thead><tr>' + header + '</tr></thead><tbody>' + body + '</tbody></table>'))

        def saved_figure(name):
            display(Image(filename=str(OUTPUT / 'figures' / name)))

        print(summary['selection'])
        print(summary['benchmark_role'])
        """),
        ("markdown", r"""
        ## Fixed labels and objective

        Each nominal design has five saved Finesse powers. These produce **one
        scalar cost target**, using actual saved perturbation step magnitudes:

        \[
        C=\frac{0.5}{P_0}+0.5\sum_{j=1}^{4}
        \frac{|P_j-P_0|}{|\Delta R_j|},\qquad
        y=\frac{\log C-\mu_{\rm train}}{s_{\rm train}}.
        \]

        The model predicts \(\hat y\), decoded as
        \(\hat C=\exp(\mu_{\rm train}+s_{\rm train}\hat y)\).
        Target statistics use the 80 training costs only. ROC normalization is
        frozen from the original unfiltered training split, matching stencil
        run4. No trained stencil weights are transferred. Nominal and all four
        perturbed geometries must satisfy the existing stability gate.
        """),
        ("code", """
        table([{'cohort': 'original stable training', 'designs': manifest['original_training_design_count']},
               {'cohort': 'supplemental training', 'designs': manifest['supplemental_training_design_count']},
               {'cohort': 'total training', 'designs': manifest['training_design_count']},
               {'cohort': 'validation', 'designs': manifest['validation_design_count']}])
        table([{'cohort': split, 'true_cost_below_0.003': int((targets[f'{split}_cost'] < .003).sum()),
                'minimum_cost': float(targets[f'{split}_cost'].min()),
                'maximum_cost': float(targets[f'{split}_cost'].max())}
               for split in ('train', 'validation')])
        table([{'setting': name, 'value': manifest[name]} for name in
               ('source_power_label_count', 'split_seed', 'stability_policy',
                'input_normalization_policy', 'target_mean', 'target_scale',
                'reference_cost_max_absolute_difference', 'trained_weights_reused')])
        source_rows = []
        for name, source in manifest['sources'].items():
            path = Path(source['path'])
            if not path.is_file():
                path = ROOT / Path(source['path']).relative_to('/home/xuesi.ma/ligo-opt')
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            source_rows.append({'source': name, 'sha256': digest, 'matches_preparation': digest == source['sha256']})
        table(source_rows)
        assert all(row['matches_preparation'] for row in source_rows)
        if audit:
            assert audit['audit']['passed'], 'The independent saved-run audit did not pass.'
            table([{'saved_run_audit': key, 'value': audit['audit'][key]} for key in
                   ('passed', 'verified_fit_count', 'source_file_count', 'source_files_unchanged', 'fixed_split_verified',
                    'prepared_targets_verified', 'whole_histories_verified', 'reloaded_selection_losses_verified')])
        assert np.isclose(targets['train_y'].mean(), 0, atol=1e-12)
        assert np.isclose(targets['train_y'].std(), 1, atol=1e-12)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
        for split, marker in [('train', 'o'), ('validation', '^')]:
            x, costs = targets[f'{split}_inputs'], targets[f'{split}_cost']
            axes[0].scatter(x[:, 0], x[:, 1], marker=marker, label=f'{split}: {len(x)}', alpha=.8)
            axes[1].hist(np.log10(costs), bins=16, histtype='step', linewidth=1.8, label=split)
        axes[0].set(xlabel='ITM ROC [m]', ylabel='ETM ROC [m]', title='Fixed initial geometries')
        axes[1].set(xlabel='log10(full cost)', ylabel='Design count', title='Saved Finesse targets')
        for axis in axes:
            axis.legend(); axis.grid(alpha=.2)
        plt.show(); plt.close(fig)
        """),
        ("markdown", """
        ## All five validation-selected fits

        Loss curves and checkpoint selection use standardized log-cost MSE.
        The table also reports unstandardized log-cost MSE and decoded relative
        errors. Relative MAE is the mean of |predicted − true| / true. Every seed
        is retained; the grid never chooses a checkpoint or a preferred seed.
        """),
        ("code", """
        fit_rows = []
        for checkpoint in summary['checkpoints']:
            seed = checkpoint['seed']; model = metrics[f'seed_{seed}']
            history = histories[seed]
            selected = history[checkpoint['best_epoch'] - 1]
            assert len(history) == checkpoint['completed_epochs'] == 1000
            assert checkpoint['completed_optimizer_steps'] == 13000
            assert checkpoint['best_epoch'] == min(history, key=lambda row: row['validation_loss'])['epoch']
            fit_rows.append({'seed': seed, 'selected_epoch': checkpoint['best_epoch'],
                             'validation_selection_MSE': checkpoint['best_score'],
                             'train_log_MSE': model['training']['log_cost_mse'],
                             'validation_log_MSE': model['validation']['log_cost_mse'],
                             'train_relative_MAE_%': 100 * model['training']['mean_absolute_relative_cost_error'],
                             'validation_relative_MAE_%': 100 * model['validation']['mean_absolute_relative_cost_error']})
        table(fit_rows)
        saved_figure('training_curves.png')
        saved_figure('saved_label_parity.png')
        """),
        ("markdown", """
        ## Cached stable grid and low-cost core

        The same 50 × 50 grid contains 1,946 eligible points; its 697-point core
        is defined by **true Finesse cost < 0.003**. The core is a retrospective
        accuracy diagnostic: its true labels would not be available to restrict
        a new search. Neither training nor validation geometries match grid
        coordinates at the saved 1e−8 m tolerance.

        Nearest and linear interpolation use the same 80 training log-cost
        labels. Linear interpolation falls back to nearest outside the training
        convex hull. The pointwise seed-median map is descriptive and is not an
        additional trained model. Stencil run4 base predicts powers/responses,
        from which the same full cost is calculated.
        """),
        ("code", """
        table([{'setting': key, 'value': value} for key, value in summary['benchmark'].items()])
        table([{'cohort': key, **value} for key, value in summary['linear_interpolation_coverage'].items()])
        grid_rows = []
        for name, model in metrics.items():
            stable, core = model['grid_stable'], model['grid_core']
            grid_rows.append({'model': name,
                              'stable_cost_MAE': stable['mean_absolute_cost_error'],
                              'stable_relative_MAE_%': 100 * stable['mean_absolute_relative_cost_error'],
                              'stable_log_MAE': stable['log_cost_mae'],
                              'core_cost_MAE': core['mean_absolute_cost_error'],
                              'core_relative_MAE_%': 100 * core['mean_absolute_relative_cost_error'],
                              'core_Spearman': core['finite_subset_spearman'],
                              'top50_overlap_%': 100 * model['grid_ranking']['top_k_overlap_fraction'],
                              'invalid_stable_predictions': stable['invalid_prediction_count']})
        table(grid_rows)
        aggregate_rows = []
        for cohort in ('training', 'validation', 'grid_stable', 'grid_core'):
            for metric in ('mean_absolute_relative_cost_error', 'log_cost_mae', 'finite_subset_spearman'):
                values = summary['seed_aggregate'][cohort][metric]
                aggregate_rows.append({'cohort': cohort, 'metric': metric,
                                       **{key: values[key] for key in ('median', 'minimum', 'maximum')}})
        table(aggregate_rows)
        """),
        ("markdown", """
        ## Which grid point would each model choose?

        Each row selects the smallest predicted cost over all eligible grid
        points, then looks up that point's **cached Finesse cost**. Gap is
        100 × (selected true cost / best cached eligible cost − 1). This is not
        an online PSO result or proof of the continuous optimum. The entire
        five-seed distribution matters; one good seed is not a repeatable win.
        """),
        ("code", """
        minima = []
        for name, model in metrics.items():
            selected = model['grid_ranking']['selected_minimum']
            minima.append({'model': name, 'predicted_cost': selected['predicted_cost'],
                           'cached_Finesse_cost': selected['cached_finesse_cost'],
                           'gap_above_cached_best_%': 100 * selected['relative_gap_above_cached_best'],
                           'true_cost_rank_of_1946': selected['cached_true_cost_rank'],
                           'ITM_ROC_m': selected['itm_roc'], 'ETM_ROC_m': selected['etm_roc']})
        table(minima)
        gap = summary['seed_aggregate']['grid_ranking']['selected_minimum_true_cost_gap']
        print(f"Five-seed grid-minimum true-cost gap: median {100*gap['median']:.3f}%; "
              f"range {100*gap['minimum']:.3f}%–{100*gap['maximum']:.3f}%.")
        """),
        ("markdown", """
        ## Cost surfaces and error maps

        The saved cost panels share the fixed run4 color limits
        0.0024621424–1.5973509, with a logarithmic scale. Color saturation affects
        display only; no saved prediction or metric is clipped. Gray/blank
        regions are excluded geometries. Broad cost accuracy and ordering
        within the narrow low-cost valley answer different questions.
        """),
        ("code", """
        saved_figure('cost_maps.png')
        saved_figure('relative_error_maps.png')
        for filename in ('core_rank_maps.png', 'capacity_probe_local_cost_map.png'):
            path = OUTPUT.parent / 'direct_cost_run1_audit/figures' / filename
            if path.is_file():
                display(Image(filename=str(path)))
        """),
        ("markdown", r"""
        ## Raw network output before decoding the cost

        These plots show the direct output of the model's linear head:

        \[
        z_\theta(R_I,R_E)=f_\theta(R_I,R_E),\qquad
        \widehat{\log C}=\mu_{\rm train}+s_{\rm train}z_\theta,
        \qquad \hat C=\exp(\mu_{\rm train}+s_{\rm train}z_\theta).
        \]

        The plotted **z** is the standardized log-cost prediction, before
        applying the target mean, target scale, or exponential. ROC input
        normalization still occurs inside the model. The maps use a **linear
        color scale** with common limits across all five main seeds and the
        separate capacity probe. Each fit also has its own surface panel;
        fixed-ROC slices and the saved gradient view expose the shape directly.

        Linear and SiLU layers form a smooth, continuous function. They can
        still produce steep folds and narrow valleys between training labels.
        Blank regions are excluded by the all-five geometric stability mask;
        those sharp boundaries come from the display domain mask.

        This section reads saved raw-output arrays' summary and PNG figures.
        Model inference for these diagnostics was performed separately and
        does not run when executing this notebook.
        """),
        ("code", """
        RAW_OUTPUT = OUTPUT.parent / 'direct_cost_run1_raw_output'
        raw_output_summary = json.loads((RAW_OUTPUT / 'summary.json').read_text())
        display(HTML('<details><summary>Saved raw-output summary and plotting controls</summary><pre>'
                     + html.escape(json.dumps(raw_output_summary, indent=2)) + '</pre></details>'))
        for filename in ('raw_output_maps.png', 'raw_output_surfaces.png',
                         'raw_output_slices.png', 'raw_output_gradients.png'):
            display(Image(filename=str(RAW_OUTPUT / filename)))
        """),
        ("markdown", """
        ## Core parity: resolving small differences near the useful minimum

        These panels use the same 697 true low-cost points. A globally plausible
        cost map can still invert the shallow ordering in this valley. All
        seeds are displayed individually to expose that variation.
        """),
        ("code", """
        truth = predictions['cached_true_cost'].ravel()
        stable_mask = predictions['all_five_stable_mask'].ravel().astype(bool)
        core_mask = stable_mask & np.isfinite(truth) & (truth < .003)
        labels = [f'seed_{seed}' for seed in seeds] + ['nearest_log_cost', 'linear_log_cost', 'stencil_run4_base']
        fig, axes = plt.subplots(2, 4, figsize=(16, 7), constrained_layout=True)
        for axis, label in zip(axes.ravel(), labels):
            prediction = predictions[f'{label}_grid_prediction'].ravel()
            selected = core_mask & np.isfinite(prediction) & (prediction > 0)
            axis.scatter(truth[selected], prediction[selected], s=5, alpha=.35)
            axis.plot([truth[core_mask].min(), .003], [truth[core_mask].min(), .003], 'k--', linewidth=1)
            axis.set(xscale='log', yscale='log', xlabel='Cached Finesse cost', ylabel='Predicted cost',
                     title=f"{label}: ρ={metrics[label]['grid_core']['finite_subset_spearman']:.3f}")
            axis.grid(alpha=.2)
        plt.show(); plt.close(fig)
        """),
        ("markdown", """
        ## Separate capacity probe: extended training fit

        The probe retains the same 2 → 64 → 64 → 1 architecture and all 80
        training designs, but uses 5,000 epochs / 65,000 updates and **zero
        weight decay**. Its checkpoint minimizes training loss only. Validation
        is reported afterward. Both the budget and regularization differ from
        the main experiment, so this is not a matched-budget winner.

        A low training error demonstrates that the backbone can fit these
        labels under this optimization setup. It does not establish accurate
        interpolation throughout the domain or a reliable selected minimum.
        Additional grid inference of this saved probe, when present in the
        analysis audit, is a post-run diagnostic and does not select a new
        checkpoint. It does not change the original five main fits.
        """),
        ("code", """
        probe = summary['capacity_probe']
        probe_history = json.loads((MODELS / 'capacity_probe/history.json').read_text())
        assert len(probe_history) == probe['completed_epochs'] == 5000
        assert probe['completed_optimizer_steps'] == 65000
        assert probe['best_epoch'] == min(probe_history, key=lambda row: row['training_loss'])['epoch']
        table([{'selected_epoch': probe['best_epoch'], 'selection': probe['selection'],
                'updates': probe['completed_optimizer_steps'], 'weight_decay': probe['settings']['weight_decay']}])
        table([{'cohort': split, 'cost_MAE': probe[split]['mean_absolute_cost_error'],
                'relative_MAE_%': 100 * probe[split]['mean_absolute_relative_cost_error'],
                'median_relative_error_%': 100 * probe[split]['median_absolute_relative_cost_error'],
                'log_MSE': probe[split]['log_cost_mse'], 'Spearman': probe[split]['finite_subset_spearman']}
               for split in ('training', 'validation')])
        validation_records = [record for record in records if record['split_role'] == 'validation']
        probe_validation = predictions['capacity_probe_validation_prediction']
        outlier_order = np.argsort(np.abs(probe_validation / targets['validation_cost'] - 1))[::-1]
        table([{'validation_design': validation_records[index]['original_sample_id'],
                'ITM_ROC_m': targets['validation_inputs'][index, 0],
                'ETM_ROC_m': targets['validation_inputs'][index, 1],
                'true_cost': targets['validation_cost'][index],
                'probe_predicted_cost': probe_validation[index],
                'relative_error_%': 100 * abs(probe_validation[index] / targets['validation_cost'][index] - 1)}
               for index in outlier_order[:5]])
        saved_figure('capacity_probe_curves.png')
        if capacity_grid:
            table([{'domain': domain,
                    'relative_MAE_%': 100 * capacity_grid[domain]['mean_absolute_relative_cost_error'],
                    'cost_MAE': capacity_grid[domain]['mean_absolute_cost_error'],
                    'Spearman': capacity_grid[domain]['finite_subset_spearman']}
                   for domain in ('grid_stable', 'grid_core')])
            chosen = capacity_grid['grid_ranking']['selected_minimum']
            table([{'selection_domain': 'all 1946 stable points',
                    'predicted_cost': chosen['predicted_cost'],
                    'cached_Finesse_cost': chosen['cached_finesse_cost'],
                    'true_cost_gap_%': 100 * chosen['relative_gap_above_cached_best'],
                    'true_cost_rank': chosen['cached_true_cost_rank']}])
            display(Markdown('The extended fit improves core accuracy but still selects a false low-cost pocket. '
                             'Restricting selection using the true core would use Finesse labels unavailable to a new search. '
                             'Longer training alone has therefore not established reliable optimization.'))
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        for axis, split in zip(axes, ('train', 'validation')):
            actual = targets[f'{split}_cost']
            predicted = predictions[f'capacity_probe_{split}_prediction']
            low, high = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
            axis.loglog(actual, predicted, 'o', alpha=.65, markersize=4)
            axis.loglog([low, high], [low, high], 'k--')
            axis.set(title=f'Capacity probe: {split}', xlabel='Saved Finesse cost', ylabel='Predicted cost')
            axis.grid(alpha=.2)
        plt.show(); plt.close(fig)
        """),
        ("markdown", "## Interpretation from the saved metrics"),
        ("code", """
        aggregate = summary['seed_aggregate']
        core = aggregate['grid_core']
        negative = sum(metrics[f'seed_{seed}']['grid_core']['finite_subset_spearman'] < 0 for seed in seeds)
        linear = metrics['linear_log_cost']
        stencil = metrics['stencil_run4_base']
        lines = [
            f"- Direct-cost supervision lowers median core relative MAE to **{100*core['mean_absolute_relative_cost_error']['median']:.2f}%**, versus **{100*stencil['grid_core']['mean_absolute_relative_cost_error']:.2f}%** for stencil run4 base. This is an accuracy improvement, not a reliable minimum-selection improvement.",
            f"- **{negative} of {len(seeds)}** main seeds have negative core rank correlation. Median core Spearman is **{core['finite_subset_spearman']['median']:.3f}**; median selected-minimum true-cost gap is **{100*gap['median']:.2f}%** (range **{100*gap['minimum']:.3f}%–{100*gap['maximum']:.2f}%**).",
            f"- Linear interpolation of the same training log-cost labels reaches core relative MAE **{100*linear['grid_core']['mean_absolute_relative_cost_error']:.2f}%**, core Spearman **{linear['grid_core']['finite_subset_spearman']:.3f}**, and selected-minimum gap **{100*linear['grid_ranking']['selected_minimum']['relative_gap_above_cached_best']:.3f}%**. The labels carry useful local structure that these main neural fits do not reliably reproduce.",
            f"- The extended probe fits training costs to mean relative error **{100*probe['training']['mean_absolute_relative_cost_error']:.2f}%**; validation mean relative error remains **{100*probe['validation']['mean_absolute_relative_cost_error']:.2f}%** (median **{100*probe['validation']['median_absolute_relative_cost_error']:.2f}%**). This separates the ability to fit the labels from reliable generalization, and does not prove that MLP capacity is fundamentally inadequate.",
            "The five reused evaluation designs are not part of this experiment. No claim of a fresh independent test, continuous optimum, or repeatable online optimization gain follows from this cached-grid analysis."
        ]
        if capacity_grid:
            chosen = capacity_grid['grid_ranking']['selected_minimum']
            lines.insert(-1,
                f"- Post-run grid evaluation of the training-selected probe reaches core relative MAE **{100*capacity_grid['grid_core']['mean_absolute_relative_cost_error']:.2f}%** and core Spearman **{capacity_grid['grid_core']['finite_subset_spearman']:.3f}**, but its unrestricted minimum has true-cost gap **{100*chosen['relative_gap_above_cached_best']:.2f}%**. Better average fitting has not removed false minima outside the true low-cost valley.")
        lines.insert(-1,
            '- Inspect individual validation outliers and false low-cost pockets before another production search. The strong interpolation baseline is a useful control for local ordering; preserve the current data and benchmark when testing a change to fitting or representation.')
        display(Markdown('\\n\\n'.join(lines)))
        """),
    ]
    cells = [make_cell(kind, textwrap.dedent(text).strip() + "\n", f"direct-cost-run1-{index}")
             for index, (kind, text) in enumerate(sections)]
    for cell in cells:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python (ligoopt)", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "direct_cost_run1_refresh": {
                "target_variant": "direct_cost", "target_run": 1,
                "reads_saved_artifacts_only": True,
                "python": "/home/xuesi.ma/.conda/envs/ligoopt/bin/python",
                "command": "/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_direct_cost_run1_notebook.py --execute",
            },
        },
        "cells": cells,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    notebook = build_notebook()
    if args.execute:
        execute_notebook(notebook, TARGET)
    TARGET.write_text(json.dumps(notebook, indent=1) + "\n")
    print(TARGET)


if __name__ == "__main__":
    main()
