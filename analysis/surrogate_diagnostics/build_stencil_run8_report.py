"""Build the run8 report from saved records and an optional cached cost grid.

This command does not load checkpoints or pickle files, evaluate Finesse, run
PSO, or train a model. The final-result file is checked only as a completion
marker. All 40 finalized acquisition records must already exist.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis.surrogate_diagnostics.render_findings import render, resolve_pandoc


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{label} must be a finite number')
    return float(value)


def _coordinates(value, label):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f'{label} must contain [ITM ROC, ETM ROC]')
    return [_finite(item, label) for item in value]


def _reject_nonfinite(value):
    raise ValueError(f'Nonfinite JSON value: {value}')


def read_records(data_dir):
    """Validate a completed run without opening its final-result pickle."""
    data_dir = Path(data_dir).resolve()
    if not (data_dir / 'final_result.pkl').is_file():
        raise FileNotFoundError(f'Completed-run marker is missing: {data_dir / "final_result.pkl"}')
    records, provenance = [], []
    previous_incumbent = None
    for number in range(1, 41):
        path = data_dir / 'acquisition' / f'round{number}.json'
        raw = path.read_bytes()
        record = json.loads(raw, parse_constant=_reject_nonfinite)
        if not isinstance(record, dict) or record.get('round') != number:
            raise ValueError(f'{path}: expected round {number}')
        for key in ('kappa', 'nn_predicted_cost', 'mc_cost_mean', 'mc_cost_std',
                    'acquisition_score', 'best_finesse_reference_cost'):
            _finite(record.get(key), f'round {number} {key}')
        if record['kappa'] < 0 or record['mc_cost_std'] < 0:
            raise ValueError(f'round {number}: kappa and standard deviation must be nonnegative')
        expected = record['nn_predicted_cost'] - record['kappa'] * record['mc_cost_std']
        if not math.isclose(record['acquisition_score'], expected, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f'round {number}: acquisition score does not match cost - kappa * std')
        _coordinates(record.get('params'), f'round {number} params')
        for key in ('incumbent_before', 'incumbent_after'):
            incumbent = record.get(key)
            if not isinstance(incumbent, dict):
                raise ValueError(f'round {number}: missing {key}')
            _coordinates(incumbent.get('params'), f'round {number} {key}.params')
            _finite(incumbent.get('finesse_reference_cost'), f'round {number} {key}.finesse_reference_cost')
        before = record['incumbent_before']['finesse_reference_cost']
        after = record['incumbent_after']['finesse_reference_cost']
        if previous_incumbent is not None and record['incumbent_before'] != previous_incumbent:
            raise ValueError(f'round {number}: incumbent continuity is broken')
        reference = record.get('finesse_reference_cost')
        if reference is not None:
            reference = _finite(reference, f'round {number} finesse_reference_cost')
        expected_best = min(before, reference) if reference is not None else before
        if after != expected_best or record['best_finesse_reference_cost'] != after:
            raise ValueError(f'round {number}: best reference cost disagrees with Finesse results')
        previous_incumbent = record['incumbent_after']
        records.append(record)
        provenance.append({'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()})
    return records, provenance


def _figures(directory, records):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    rounds = np.arange(1, 41)
    initial = records[0]['incumbent_before']
    costs = [initial['finesse_reference_cost']] + [r['best_finesse_reference_cost'] for r in records]
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.step(np.arange(41), costs, where='post', color='#1d4e89', label='Best Finesse reference cost')
    valid = [r for r in records if r.get('finesse_reference_cost') is not None]
    ax.scatter([r['round'] for r in valid], [r['finesse_reference_cost'] for r in valid],
               s=22, color='#adb5bd', label='Selected design Finesse reference cost')
    ax.set(xlabel='Feedback round (0 = initial incumbent)', ylabel='Physical cost',
           title='Improvement is determined by Finesse reference cost')
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
    fig.savefig(directory / 'best_reference_cost.png', dpi=160)
    plt.close(fig)

    coords = np.asarray([r['params'] for r in records])
    fig, ax = plt.subplots(figsize=(7, 5.5), constrained_layout=True)
    ax.plot(coords[:, 0], coords[:, 1], color='#adb5bd', linewidth=.7, alpha=.7)
    for explore, color, label in ((False, '#1d4e89', 'Improvement rounds (κ = 0)'),
                                  (True, '#d97706', 'Exploration rounds (κ > 0)')):
        use = np.asarray([bool(r['kappa'] > 0) == explore for r in records])
        ax.scatter(coords[use, 0], coords[use, 1], color=color, s=32, label=label)
    ax.scatter(*initial['params'], marker='*', s=160, color='black', label='Initial best Finesse design')
    ax.scatter(*records[-1]['incumbent_after']['params'], marker='*', s=130, color='#16a34a',
               label='Final best Finesse design')
    ax.set(xlabel='ITM ROC (m)', ylabel='ETM ROC (m)', title='Selected ROC pairs in feedback order')
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
    fig.savefig(directory / 'selected_rocs.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    error = [r['nn_predicted_cost'] - r['finesse_reference_cost'] for r in valid]
    ax.errorbar([r['round'] for r in valid], error, yerr=[r['mc_cost_std'] for r in valid],
                fmt='o', markersize=4, color='#1d4e89', ecolor='#94a3b8', capsize=2)
    ax.axhline(0, color='black', linewidth=1)
    ax.set(xlabel='Feedback round', ylabel='NN-predicted cost − Finesse reference cost',
           title='Signed prediction errors; bars show ±1 MC cost standard deviation')
    ax.grid(alpha=.2)
    fig.savefig(directory / 'prediction_error.png', dpi=160)
    plt.close(fig)


def run_report(data_dir=None, output_dir=None):
    """Export Markdown, self-contained HTML, evidence, and three saved figures.

    Existing run8 report outputs are never overwritten. Choose a different
    output directory to generate another version.
    """
    data_dir = Path(data_dir) if data_dir is not None else ROOT / 'MLP/stencil/data/run8'
    output_dir = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parent
    records, provenance = read_records(data_dir)
    evaluation_metrics = data_dir / 'evaluation' / 'metrics.csv'
    if evaluation_metrics.is_file():
        provenance.append({'path': str(evaluation_metrics.resolve()),
                           'sha256': hashlib.sha256(evaluation_metrics.read_bytes()).hexdigest()})
    source = output_dir / 'STENCIL_RUN8_FINDINGS.md'
    destination = output_dir / 'STENCIL_RUN8_FINDINGS.html'
    artifacts = output_dir / 'outputs' / 'stencil_run8_report'
    if any(path.exists() for path in (source, destination, artifacts)):
        raise FileExistsError('Run8 report output already exists; select a new output directory.')
    # Resolve external dependencies before creating report outputs.
    pandoc = resolve_pandoc()
    template = Path(__file__).resolve().with_name('RUN3_FINDINGS.html')
    if not template.is_file():
        raise FileNotFoundError(template)
    initial = records[0]['incumbent_before']
    final = records[-1]['incumbent_after']
    improvement = initial['finesse_reference_cost'] - final['finesse_reference_cost']
    summary = {
        'run': 8, 'round_count': len(records),
        'initial_best_finesse_reference_cost': initial['finesse_reference_cost'],
        'final_best_finesse_reference_cost': final['finesse_reference_cost'],
        'absolute_improvement': improvement,
        'relative_improvement': improvement / abs(initial['finesse_reference_cost'])
        if initial['finesse_reference_cost'] else None,
        'initial_best_params': initial['params'], 'final_best_params': final['params'],
        'exploration_rounds': sum(r['kappa'] > 0 for r in records),
        'improvement_rounds': sum(r['kappa'] == 0 for r in records),
        'source_directory': str(data_dir.resolve()),
        'source_artifacts': provenance,
        'report_method': 'saved finalized JSON and optional cached Finesse grid; no checkpoints, pickle loading, simulation, or training',
        'records': records,
    }
    artifacts.mkdir(parents=True, exist_ok=False)
    table = io.StringIO(newline='')
    columns = ['round', 'kappa', 'itm_roc_m', 'etm_roc_m', 'nn_predicted_cost', 'mc_cost_mean',
               'mc_cost_std', 'acquisition_score', 'finesse_reference_cost', 'best_finesse_reference_cost',
               'mask_seed', 'mask_sha256', 'checkpoint_sha256']
    writer = csv.DictWriter(table, fieldnames=columns)
    writer.writeheader()
    for record in records:
        row = {key: record.get(key) for key in columns}
        row.update(itm_roc_m=record['params'][0], etm_roc_m=record['params'][1])
        writer.writerow(row)
    (artifacts / 'rounds.csv').write_text(table.getvalue())
    _figures(artifacts, records)
    relative = 'outputs/stencil_run8_report'
    overlay_section = ''
    manifest_path = data_dir / 'experiment_manifest.json'
    if manifest_path.is_file():
        from analysis.surrogate_diagnostics.plot_stencil_run8_ground_truth import create_overlay
        overlay = create_overlay(data_dir, artifacts)
        overlay_evidence = json.loads(Path(overlay['evidence']).read_text())
        summary['ground_truth_overlay'] = overlay
        provenance.extend([
            {'path': str(manifest_path.resolve()), 'sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest()},
            {'path': overlay_evidence['cached_grid']['path'], 'sha256': overlay_evidence['cached_grid']['sha256']},
        ])
        overlay_section = f'''## Feedback candidates on the Finesse reference map

All 40 Finesse-evaluated feedback candidates are overlaid at their exact ROC
coordinates on the existing 50-by-50 cached Finesse grid. Blue circles are the
30 exploitation rounds; orange triangles are the 10 exploration rounds. Close
selections can overlap. These markers represent the selected feedback designs,
rather than all internal PSO particle positions. The full-domain panel uses a
logarithmic cost scale; the local zoom uses a linear scale. Grid cells are shown
without smoothing. The marked grid minimum is a discrete cached reference.

![All run8 feedback candidates on cached Finesse cost, full domain and local zoom]({relative}/ground_truth_overlay.png)

[Overlay coordinates and cached-grid provenance]({relative}/ground_truth_overlay_evidence.json)

'''
    (artifacts / 'evidence.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    percent = summary['relative_improvement']
    change = f'{100 * percent:.3g}%' if percent is not None else 'undefined (initial cost is zero)'
    source.write_text(f'''# Stencil run8: local uncertainty-guided PSO

This report uses the 40 finalized acquisition JSON records saved by run8 and,
when available, the existing cached Finesse cost grid. It
performs no simulation, optimization, or training. The final-result file is
checked only for existence; its pickle contents are not loaded.

## Finesse-confirmed outcome

| Quantity | Saved result |
|---|---:|
| Initial best Finesse reference cost | {initial['finesse_reference_cost']:.9g} |
| Final best Finesse reference cost | {final['finesse_reference_cost']:.9g} |
| Cost reduction | {improvement:.9g} ({change}) |
| Improvement rounds / exploration rounds | {summary['improvement_rounds']} / {summary['exploration_rounds']} |
| Initial best ROC pair (ITM, ETM; m) | {initial['params']} |
| Final best ROC pair (ITM, ETM; m) | {final['params']} |

Finesse reference cost is the existing physical cost calculated from Finesse
powers. Only an improvement in this reference cost updates the best design.
Each selected design's Finesse powers teach the NN during fine-tuning, including
designs that do not improve the best cost.

![Best Finesse reference cost and individual selected costs]({relative}/best_reference_cost.png)

## How PSO selected its candidates

PSO minimized `NN-predicted cost − κ × MC cost standard deviation`. The physical
cost definition remains unchanged. With κ = 0, selection used the deterministic
NN-predicted physical cost. Exploration rounds used a positive κ to favor some
uncertain predictions. The fixed dropout-mask bank was shared across candidates
within each search and refreshed for the next model update.

The search neighborhood was centered on the best Finesse-confirmed design.
The saved evidence records contain each round's actual bounds, incumbent,
coefficient, checkpoint hash, mask seed, and mask hash.

![Selected designs and initial and final best designs]({relative}/selected_rocs.png)

{overlay_section}
## NN prediction errors and dropout spread

Positive error means the NN predicted a higher cost than Finesse returned;
negative error means the NN was optimistic. Error bars show one sample standard
deviation of the MC physical-cost draws. They are not standard errors or
calibrated confidence intervals. Small dropout spread does not guarantee an
accurate prediction. Invalid Finesse results, if present, are omitted from the
error plot and do not update the best reference cost.

![Signed NN prediction error with MC spread]({relative}/prediction_error.png)

These records establish the cost trajectory for this run. They do not by
themselves establish that the acquisition strategy outperforms run7 under an
equal simulation budget.

## Saved evidence

- [Round-by-round acquisition and Finesse costs (CSV)]({relative}/rounds.csv)
- [Full finalized records, summary, and source SHA-256 hashes (JSON)]({relative}/evidence.json)
''')
    if evaluation_metrics.is_file():
        link = Path(os.path.relpath(evaluation_metrics.resolve(), output_dir.resolve())).as_posix()
        with source.open('a') as stream:
            stream.write('\n## Deterministic comparison on examined evaluation designs\n\n'
                         'These saved development-cohort metrics compare the frozen base/final models '
                         'using the existing physical objective. They are separate from online '
                         'Finesse improvement and were not used to choose candidates.\n\n'
                         f'[Historical and run8 deterministic evaluation metrics]({link})\n')
    render(source, destination, template=template, pandoc=pandoc)
    for artifact in provenance:
        if hashlib.sha256(Path(artifact['path']).read_bytes()).hexdigest() != artifact['sha256']:
            raise RuntimeError(f'Source artifact changed during reporting: {artifact["path"]}')
    return {'markdown': source, 'html': destination, 'artifacts': artifacts,
            'round_count': len(records), 'best_finesse_reference_cost': final['finesse_reference_cost']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'MLP/stencil/data/run8')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    result = run_report(args.data_dir, args.output_dir)
    print(result['html'])
