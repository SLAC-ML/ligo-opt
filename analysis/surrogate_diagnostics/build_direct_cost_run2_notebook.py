"""Build the saved-results, shape-focused direct-cost run2 notebook.

Run with the ligoopt Python executable and --execute. No fitting, model
inference, beam tracing, or Finesse power simulations occur in this notebook.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys
import textwrap

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from build_run4_notebook import make_cell
from build_run7_notebook import execute_notebook


TARGET = HERE / "results_overview_direct_cost_run2.ipynb"


def build_notebook():
    sections = [
        ("markdown", r"""
        # Direct-cost run2: broad shape and the central low-cost region

        The question here is whether the NN reproduces the **shape of the
        Finesse cost surface**: where the broad low-cost region lies, and how
        the smaller differences inside that region are ordered. Calibration
        (the numerical cost values) and ordering are evaluated separately.

        Run2 uses one full batch of all 80 fixed training designs per epoch.
        The five main fits have **1,000 epochs / 1,000 optimizer updates** each.
        The separate training-selected capacity probe has **5,000 updates**
        with zero weight decay. Run1 used 13 updates per epoch, so this is
        **not a matched-update comparison** of batch size alone.

        All tables and figures read saved labels, predictions, histories, and
        audit results. This notebook performs no training, inference, PSO,
        beam tracing, or Finesse simulation. The 50 × 50 grid is an already
        examined development benchmark, not a fresh independent test.

        See [the run2 findings](DIRECT_COST_RUN2_FINDINGS.html),
        [run1](results_overview_direct_cost_run1.ipynb), and
        [stencil run4](STENCIL_RUN4_FINDINGS.html).
        """),
        ("code", """
        from pathlib import Path
        import hashlib, html, json
        import numpy as np
        from IPython.display import display, Image, HTML, Markdown

        ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
                    if (p / 'run.py').is_file() and (p / 'archive/MLP/direct_cost').is_dir())
        DATA = ROOT / 'archive/MLP/direct_cost/data/run2'
        MODELS = ROOT / 'archive/MLP/direct_cost/models/run2'
        OUTPUT = ROOT / 'analysis/surrogate_diagnostics/outputs/direct_cost_run2'
        SHAPE = OUTPUT.parent / 'direct_cost_run2_shape'
        summary = json.loads((OUTPUT / 'summary.json').read_text())
        shape_summary = json.loads((SHAPE / 'summary.json').read_text())
        frozen = json.loads((DATA / 'manifest.json').read_text())
        manifest = frozen['source_manifest']
        config = json.loads((DATA / 'run_config.json').read_text())
        with np.load(DATA / 'targets.npz', allow_pickle=False) as saved:
            targets = {key: saved[key].copy() for key in saved.files}
        seeds = config['seeds']
        model_metrics = shape_summary['models']
        histories = {seed: json.loads((MODELS / f'seed{seed}/history.json').read_text())
                     for seed in seeds}
        assert targets['train_inputs'].shape == (80, 2)
        assert targets['validation_inputs'].shape == (15, 2)
        assert config['training']['updates_per_epoch'] == 1
        assert shape_summary['audit']['passed']

        def table(rows, columns=None):
            if not rows:
                return
            columns = columns or list(dict.fromkeys(key for row in rows for key in row))
            def render(value):
                if isinstance(value, (float, np.floating)):
                    value = f'{value:.6g}'
                elif isinstance(value, (dict, list)):
                    value = json.dumps(value, sort_keys=True)
                return html.escape(str(value))
            header = ''.join('<th>' + render(key) + '</th>' for key in columns)
            body = ''.join('<tr>' + ''.join('<td>' + render(row.get(key, '—')) + '</td>'
                                          for key in columns) + '</tr>' for row in rows)
            display(HTML('<table><thead><tr>' + header + '</tr></thead><tbody>' + body + '</tbody></table>'))

        def figure(directory, filename):
            display(Image(filename=str(directory / filename)))

        main_labels = [f'seed_{seed}' for seed in seeds]
        probe_label = 'capacity_probe'
        baseline_labels = [name for name in ('nearest_log_cost', 'linear_log_cost', 'stencil_run4_base')
                           if name in model_metrics]
        descriptive_labels = ['pointwise_seed_median'] if 'pointwise_seed_median' in model_metrics else []
        ordered_labels = main_labels + [probe_label] + baseline_labels + descriptive_labels
        assert all(name in model_metrics for name in ordered_labels)
        print('Selection:', summary['selection'])
        print('Benchmark:', summary['benchmark_role'])
        """),
        ("markdown", r"""
        ## Fixed data and the direct-cost output

        Each design contributes one cost derived from its five saved powers:

        \[
        C=\frac{0.5}{P_0}+0.5\sum_{j=1}^{4}
        \frac{|P_j-P_0|}{|\Delta R_j|},\quad
        z_\theta=f_\theta(R_I,R_E),\quad
        \hat C=\exp(\mu_{\rm train}+s_{\rm train}z_\theta).
        \]

        The backbone remains 2 → 64 → 64 → 1 with SiLU hidden layers, float64
        precision, and a linear output head. The loss is MSE of standardized
        log cost. Source labels, whole-design split, target normalization, and
        frozen ROC normalization match run1. The geometric gate requires the
        nominal design and all four perturbations to be stable.

        Exponentiation and a positive affine output transform preserve
        ordering. Differences between raw output and decoded cost can change
        visual amplitude without changing Spearman correlation or ranked sets.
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
        with np.load(ROOT / 'archive/MLP/direct_cost/data/run1/targets.npz', allow_pickle=False) as run1_targets:
            unchanged = all(targets[key].dtype == run1_targets[key].dtype
                            and targets[key].shape == run1_targets[key].shape
                            and targets[key].tobytes() == run1_targets[key].tobytes()
                            for key in targets)
        assert unchanged
        print('All saved target/input arrays are byte-identical to run1:', unchanged)
        table([{'setting': name, 'value': manifest[name]} for name in
               ('experiment', 'split_seed', 'stability_policy', 'input_normalization_policy',
                'target_mean', 'target_scale', 'optimizer_updates_per_epoch', 'reference_training_row_count')])
        source_rows = []
        for name, source in manifest['sources'].items():
            path = Path(source['path'])
            if not path.is_file():
                path = ROOT / Path(source['path']).relative_to('/home/xuesi.ma/ligo-opt')
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            source_rows.append({'source': name, 'sha256': digest, 'matches_preparation': digest == source['sha256']})
        assert all(row['matches_preparation'] for row in source_rows)
        table(source_rows)
        display(HTML('<details><summary>Saved shape-audit controls</summary><pre>'
                     + html.escape(json.dumps(shape_summary['audit'], indent=2)) + '</pre></details>'))
        """),
        ("markdown", """
        ## Fitting and checkpoint selection

        The main checkpoints minimize validation standardized log-cost MSE.
        Each epoch makes one full-batch update. The capacity probe instead
        minimizes training loss over its longer, zero-decay fit. Every seed is
        reported; neither the grid shape nor a predicted minimum selects a
        checkpoint. The validation designs are development data used during
        checkpoint selection.
        """),
        ("code", """
        fit_rows = []
        for checkpoint in summary['checkpoints']:
            seed = checkpoint['seed']; history = histories[seed]
            assert len(history) == checkpoint['completed_epochs'] == 1000
            assert checkpoint['completed_optimizer_steps'] == 1000
            assert checkpoint['best_epoch'] == min(history, key=lambda row: row['validation_loss'])['epoch']
            metrics = summary['models'][f'seed_{seed}']
            fit_rows.append({'seed': seed, 'selected_epoch': checkpoint['best_epoch'],
                             'completed_updates': checkpoint['completed_optimizer_steps'],
                             'validation_selection_MSE': checkpoint['best_score'],
                             'train_relative_MAE_%': 100 * metrics['training']['mean_absolute_relative_cost_error'],
                             'validation_relative_MAE_%': 100 * metrics['validation']['mean_absolute_relative_cost_error']})
        table(fit_rows)
        figure(OUTPUT / 'figures', 'training_curves.png')
        figure(OUTPUT / 'figures', 'saved_label_parity.png')
        """),
        ("markdown", """
        ## Broad surface shape over all stable geometries

        Spearman correlation measures relative ordering, so a calibration
        offset alone cannot spoil it. Pearson correlation of log costs checks
        broad shape while tolerating an affine offset and positive scale in
        log space. Both are paired with error metrics: strong correlation
        alone does not imply accurate numerical costs.

        A model can place the broad high-cost edge and low-cost interior in
        approximately the correct locations while distorting the shallow bowl
        inside the interior. The separate core panels below check that finer
        structure. Blank regions come from the external stability mask. The
        pointwise seed-median map is a descriptive aggregate, not a separately
        trained model or a seed selected using the grid.
        """),
        ("code", """
        broad_rows = []
        for name in ordered_labels:
            metrics = model_metrics[name]; shape = metrics['shape']
            broad_rows.append({'model': name, 'stable_points': metrics['grid_stable']['selected_count'],
                               'stable_Spearman': shape['stable_spearman'],
                               'stable_log_Pearson': shape['stable_log_pearson'],
                               'stable_log_MAE': metrics['grid_stable']['log_cost_mae'],
                               'stable_relative_MAE_%': 100 * metrics['grid_stable']['mean_absolute_relative_cost_error'],
                               'invalid_predictions': metrics['grid_stable']['invalid_prediction_count']})
        table(broad_rows)
        figure(SHAPE / 'figures', 'shape_maps.png')
        figure(SHAPE / 'figures', 'log_shape_parity.png')
        """),
        ("markdown", """
        ## Location and extent of the low-cost region

        The reference region contains the **697 grid points with true cost
        below 0.003**. For each model, take its **lowest 697 predicted costs**
        across the same stable domain. This equal-size comparison assesses
        location and extent without requiring calibrated cost values or a
        model-specific threshold. Recall and precision are equal because both
        sets have 697 points. Jaccard divides the intersection by the union.

        The additional lowest-10% overlap checks a smaller ranked region. These
        are shape diagnostics against cached labels; the true region is not
        used as an eligibility rule for a new search.
        """),
        ("code", """
        region_rows = []
        for name in ordered_labels:
            shape = model_metrics[name]['shape']
            overlap = shape['low_cost_region_overlap']
            assert overlap['actual_count'] == overlap['predicted_count'] == 697
            region_rows.append({'model': name, 'actual_points': overlap['actual_count'],
                                'predicted_points': overlap['predicted_count'],
                                'intersection': overlap['intersection'],
                                'recall_%': 100 * overlap['recall'],
                                'precision_%': 100 * overlap['precision'],
                                'Jaccard': overlap['jaccard'],
                                'lowest10%_overlap_%': 100 * shape['top10_percent_overlap']['recall']})
        table(region_rows)
        figure(SHAPE / 'figures', 'low_cost_region_overlap.png')
        """),
        ("markdown", """
        ## Fine structure inside the central low-cost region

        All models are evaluated on the **same true 697-point core**. Core
        Spearman and log-Pearson correlations assess shape within the bowl;
        absolute/relative errors assess calibration there. A broad region can
        overlap well while its internal ordering remains weak or inverted.

        The linear interpolant uses the same 80 training log-cost labels, with
        nearest-neighbor fallback outside the training convex hull. It provides
        a simple control for how much spatial structure can be reconstructed
        from those labels.
        """),
        ("code", """
        core_rows = []
        for name in ordered_labels:
            metrics = model_metrics[name]; shape = metrics['shape']
            core_rows.append({'model': name, 'core_points': metrics['grid_core']['selected_count'],
                              'core_Spearman': shape['core_spearman'],
                              'core_log_Pearson': shape['core_log_pearson'],
                              'core_cost_MAE': metrics['grid_core']['mean_absolute_cost_error'],
                              'core_relative_MAE_%': 100 * metrics['grid_core']['mean_absolute_relative_cost_error']})
        table(core_rows)
        figure(SHAPE / 'figures', 'core_rank_maps.png')
        """),
        ("markdown", """
        ## Capacity probe, reported separately

        The probe has the same 64 → 64 backbone, **5,000 full-batch updates**,
        zero weight decay, and training-only checkpoint selection. Its shape
        metrics appear in the comparison tables above with a separate label.
        Better fitting of the saved labels and better behavior between labels
        are different outcomes. This probe also has 13 times fewer updates
        than the run1 capacity probe, so epochs alone do not match budgets.
        """),
        ("code", """
        probe = summary['capacity_probe']
        probe_history = json.loads((MODELS / 'capacity_probe/history.json').read_text())
        assert len(probe_history) == probe['completed_epochs'] == 5000
        assert probe['completed_optimizer_steps'] == 5000
        assert probe['best_epoch'] == min(probe_history, key=lambda row: row['training_loss'])['epoch']
        table([{'selected_epoch': probe['best_epoch'], 'selection': probe['selection'],
                'updates': probe['completed_optimizer_steps'], 'weight_decay': probe['settings']['weight_decay']}])
        table([{'cohort': split, 'relative_MAE_%': 100 * probe[split]['mean_absolute_relative_cost_error'],
                'median_relative_error_%': 100 * probe[split]['median_absolute_relative_cost_error'],
                'log_MSE': probe[split]['log_cost_mse'], 'Spearman': probe[split]['finite_subset_spearman']}
               for split in ('training', 'validation')])
        figure(OUTPUT / 'figures', 'capacity_probe_curves.png')
        """),
        ("markdown", "## Shape assessment from the saved results"),
        ("code", """
        stable_rho = np.asarray([model_metrics[name]['shape']['stable_spearman'] for name in main_labels])
        core_rho = np.asarray([model_metrics[name]['shape']['core_spearman'] for name in main_labels])
        recalls = np.asarray([model_metrics[name]['shape']['low_cost_region_overlap']['recall'] for name in main_labels])
        core_error = np.asarray([model_metrics[name]['grid_core']['mean_absolute_relative_cost_error'] for name in main_labels])
        probe_shape = model_metrics[probe_label]['shape']
        interpretation = [
            f"- Across the five main full-batch fits, broad stable-grid Spearman is **{np.median(stable_rho):.3f} median** (range **{stable_rho.min():.3f}–{stable_rho.max():.3f}**). This captures substantial broad ordering while leaving spatial errors visible in the maps.",
            f"- The equal-size low-cost region comparison recovers **{100*np.median(recalls):.1f}% median** of the true 697-point region (range **{100*recalls.min():.1f}%–{100*recalls.max():.1f}%**). This measures the broad region's location independently of a numerical cost threshold.",
            f"- Within that same true region, core Spearman is **{np.median(core_rho):.3f} median** (range **{core_rho.min():.3f}–{core_rho.max():.3f}**); **{int((core_rho < 0).sum())}/5** seeds have negative correlation. Median core relative MAE is **{100*np.median(core_error):.2f}%**. Broad agreement therefore does not establish a faithfully reproduced central bowl.",
            f"- The separate extended probe has broad Spearman **{probe_shape['stable_spearman']:.3f}**, core Spearman **{probe_shape['core_spearman']:.3f}**, and low-cost-region recall **{100*probe_shape['low_cost_region_overlap']['recall']:.1f}%**. Its longer training and different regularization prevent treating it as a matched-budget main fit.",
        ]
        if 'linear_log_cost' in model_metrics:
            linear_shape = model_metrics['linear_log_cost']['shape']
            interpretation.append(f"- Linear interpolation of the same labels has core Spearman **{linear_shape['core_spearman']:.3f}** and region recall **{100*linear_shape['low_cost_region_overlap']['recall']:.1f}%**. It is a useful control for the fine structure available in the initial labels.")
        interpretation.append('These examined-grid results distinguish broad shape, central ordering, and calibration. They do not establish that an MLP lacks capacity, and the run1/run2 difference includes the optimizer-update budget. No new optical labels were generated for this analysis.')
        display(Markdown('\\n\\n'.join(interpretation)))
        """),
    ]
    cells = [make_cell(kind, textwrap.dedent(text).strip() + "\n", f"direct-cost-run2-{index}")
             for index, (kind, text) in enumerate(sections)]
    for cell in cells:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python (ligoopt)", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "direct_cost_run2_refresh": {
                "target_variant": "direct_cost", "target_run": 2,
                "reads_saved_artifacts_only": True,
                "focus": "broad_shape_and_central_ordering",
                "python": "/home/xuesi.ma/.conda/envs/ligoopt/bin/python",
                "command": "/home/xuesi.ma/.conda/envs/ligoopt/bin/python -m analysis.surrogate_diagnostics.build_direct_cost_run2_notebook --execute",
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
