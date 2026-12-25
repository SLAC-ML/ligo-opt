"""Immutable run4 label reuse and launch checks for the beam-input experiment."""

import json
import csv
from pathlib import Path

import torch
import numpy as np

from .features import BEAM_MODE, make_feature_config, sha256
from .replenishment import validate_generated_dataset, validate_manifest


def _validate_sample_csv(path, dataset_path):
    from .data import StencilDataset
    from utils.training_groups import INITIAL_SAMPLE_TYPES
    dataset = StencilDataset(dataset_path)
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    geometry = torch.cat(dataset.row_features).numpy()[:, :2]
    if len(rows) != len(geometry):
        raise ValueError(f'Sample CSV row count changed: {path}')
    for i, row in enumerate(rows):
        if ((row['design_id'], row['sample_type'], row['h5_key']) !=
                (str(i // 5), INITIAL_SAMPLE_TYPES[i % 5], f'sim_{i}')
                or not np.allclose([float(row['itm_roc_m']), float(row['etm_roc_m'])], geometry[i], rtol=0, atol=1e-9)):
            raise ValueError(f'Sample CSV geometry/layout changed: {path}:{i}')


def validate_label_sources(repo_root):
    """Check completed run4 labels and comparison models without beam features."""
    root = Path(repo_root)
    data = root / 'MLP/stencil/data/run4'
    manifest = root / 'MLP/stencil/experiments/run4/manifest.json'
    validate_manifest(manifest)
    metadata = json.loads((data / 'metadata.json').read_text())
    base_model = root / 'MLP/stencil/models/run4/base_500_stencil.pt'
    saved = torch.load(base_model, map_location='cpu', weights_only=True)['training_metadata']
    evaluation = json.loads((data / 'evaluation/summary.json').read_text())
    expected = {
        data / 'base_500.h5': saved['base_data_sha256'],
        data / 'initial_extra_train_85.h5': saved['supplemental_training_sha256'],
        manifest: saved['supplemental_manifest_sha256'],
        data / 'evaluation_25.h5': evaluation['source_sha256'][str((data / 'evaluation_25.h5').resolve())],
        data / 'initial_samples.csv': metadata['settings']['sampling']['initial_data_reuse']['initial_samples_sha256'],
    }
    for path, digest in expected.items():
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'Run4 source differs from completed provenance: {path}')
    validate_generated_dataset(data / 'initial_extra_train_85.h5', manifest, 'training')
    validate_generated_dataset(data / 'evaluation_25.h5', manifest, 'evaluation')
    for name in ('initial_extra_train_85_samples.csv', 'evaluation_25_samples.csv'):
        if not (data / name).is_file():
            raise FileNotFoundError(data / name)
        expected[data / name] = sha256(data / name)
        _validate_sample_csv(data / name, data / name.replace('_samples.csv', '.h5'))
    models = {}
    for number in range(1, 5):
        directory = root / 'MLP/stencil/models' / f'run{number}'
        for stage, name in [('base', 'base_500_stencil.pt'), ('final', 'stencil_predictor_finetuned_round40.pt')]:
            path = directory / name
            if not path.is_file():
                raise FileNotFoundError(path)
            models[f'stencil_run{number}_{stage}'] = sha256(path)
    return {'source_files': {str(p.resolve()): h for p, h in expected.items()},
            'comparison_checkpoint_sha256': models,
            'training_designs': 80, 'validation_designs': 15, 'evaluation_designs': 5,
            'evaluation_use': 'previously_examined_common_development_cohort',
            'new_initial_power_simulations': 0}


def validate_sources(repo_root):
    root = Path(repo_root)
    plan = {'feature_mode': BEAM_MODE, 'feature_config': make_feature_config(),
            **validate_label_sources(root)}
    prepared = root / 'MLP/stencil/experiments/run5/manifest.json'
    if prepared.exists() and json.loads(prepared.read_text()) != plan:
        raise ValueError('Run5 sources or feature configuration differ from the prepared manifest.')
    return plan
