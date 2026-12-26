"""Plan stable run4 additions without labels; simulate each role only on launch.

The original 500 rows stay unchanged. Seventeen new whole stencils supplement
training; five separately reserved stencils are evaluated only after training.
Sampling and manifest validation never call Finesse or inspect candidate powers.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np

from utils.cavity_stability import (
    DEFAULT_CAVITY_LENGTH_M, DEFAULT_PERTURBATION_FRACTION,
    STABILITY_BOUNDARY_POLICY, STABILITY_CONVENTION, stable_stencil_mask,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / 'MLP/stencil/experiments/run4/manifest.json'
DEFAULT_BOUNDS = ((-4134.0, -1434.0), (1745.0, 4245.0))
ROLES = ('training', 'evaluation')


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _path(path):
    path = Path(path)
    return (REPO_ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def role_designs(manifest, role):
    if role not in ROLES:
        raise ValueError(f'Unknown replenishment role: {role!r}.')
    return [item for item in manifest['designs'] if item['role'] == role]


def role_rocs(manifest, role):
    return np.asarray([[item['itm_roc_m'], item['etm_roc_m']]
                       for item in role_designs(manifest, role)], dtype=np.float64)


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{name} must be a positive integer.')
    return value


def _nearest_distance(candidates, anchors):
    """Squared Euclidean distance in unit-scaled ROC coordinates."""
    if not len(anchors):
        return np.full(len(candidates), np.inf)
    return ((candidates[:, None, :] - anchors[None, :, :]) ** 2).sum(2).min(1)


def _maximin(candidates, anchors, count):
    distances = _nearest_distance(candidates, anchors)
    selected = []
    for _ in range(count):
        index = int(np.argmax(distances))
        if not np.isfinite(distances[index]) or distances[index] <= 1e-16:
            raise ValueError('Insufficient distinct stable candidates for the requested additions.')
        point = candidates[index].copy()
        selected.append(point)
        distances = np.minimum(distances, ((candidates - point) ** 2).sum(1))
        distances[index] = -np.inf
    return np.asarray(selected)


def validate_manifest(manifest_or_path, *, verify_sources=True):
    """Validate geometry/roles and optionally verify every immutable source hash.

    ``verify_sources=False`` skips file access only; it never skips schema,
    stability, duplicate, or reserved-role checks. No simulation is performed.
    """
    manifest = (json.loads(_path(manifest_or_path).read_text())
                if isinstance(manifest_or_path, (str, Path)) else manifest_or_path)
    if not isinstance(manifest, dict) or manifest.get('schema_version') != 1:
        raise ValueError('Unsupported replenishment manifest schema.')
    if manifest.get('stability_policy') != 'all_five':
        raise ValueError('Replenishment requires the strict all_five policy.')
    if manifest.get('stability_boundary_policy') != STABILITY_BOUNDARY_POLICY:
        raise ValueError('Replenishment boundary policy differs from training.')
    if manifest.get('stability_convention') != STABILITY_CONVENTION:
        raise ValueError('Replenishment signed-ROC convention differs from training.')
    length, fraction = manifest.get('cavity_length_m'), manifest.get('perturbation_fraction')
    if length != DEFAULT_CAVITY_LENGTH_M or fraction != DEFAULT_PERTURBATION_FRACTION:
        raise ValueError('Replenishment cavity length or perturbation fraction changed.')
    seed = manifest.get('sampling_seed')
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError('Replenishment sampling seed must fit an unsigned 32-bit integer.')
    if manifest.get('seed', seed) != seed:
        raise ValueError('Replenishment sampling seed aliases disagree.')
    bounds = np.asarray(manifest.get('bounds_m'), dtype=float)
    if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or (bounds[:, 1] <= bounds[:, 0]).any():
        raise ValueError('Replenishment bounds must be two finite increasing intervals.')
    designs = manifest.get('designs')
    expected = sum(_positive_int(manifest.get(f'{role}_design_count'), f'{role}_design_count') for role in ROLES)
    if not isinstance(designs, list) or len(designs) != expected:
        raise ValueError('Replenishment design list disagrees with role counts.')
    ids, geometries = [], []
    for item in designs:
        if not isinstance(item, dict) or item.get('role') not in ROLES:
            raise ValueError('Each replenishment design must have one known role.')
        if not isinstance(item.get('design_id'), str) or not item['design_id']:
            raise ValueError('Replenishment design IDs must be nonempty strings.')
        ids.append(item['design_id'])
        geometries.append([item.get('itm_roc_m'), item.get('etm_roc_m')])
    params = np.asarray(geometries, dtype=np.float64)
    if len(set(ids)) != len(ids) or not np.isfinite(params).all():
        raise ValueError('Replenishment IDs must be unique and ROCs finite.')
    if ((params < bounds[:, 0]) | (params > bounds[:, 1])).any():
        raise ValueError('Replenishment nominal geometry lies outside the fixed search bounds.')
    if not stable_stencil_mask(params, fraction, length).all():
        raise ValueError('Every replenishment geometry and all four partners must be stable.')
    span = bounds[:, 1] - bounds[:, 0]
    unit = (params - bounds[:, 0]) / span
    distances = ((unit[:, None] - unit[None, :]) ** 2).sum(2)
    np.fill_diagonal(distances, np.inf)
    if distances.min() <= 1e-16:
        raise ValueError('Replenishment training and evaluation designs must be distinct.')
    forbidden = np.asarray(manifest.get('excluded_existing_nominal_rocs'), dtype=np.float64)
    if forbidden.ndim != 2 or forbidden.shape[1] != 2 or not len(forbidden) or not np.isfinite(forbidden).all():
        raise ValueError('Manifest lacks finite original/feedback geometries to exclude.')
    if (_nearest_distance(unit, (forbidden - bounds[:, 0]) / span) <= 1e-16).any():
        raise ValueError('A replenishment geometry duplicates an existing initial or feedback design.')
    for role in ROLES:
        if len(role_designs(manifest, role)) != manifest[f'{role}_design_count']:
            raise ValueError(f'Replenishment {role} membership disagrees with its count.')
    files = manifest.get('source_files')
    if not isinstance(files, dict) or not files:
        raise ValueError('Replenishment manifest must retain original source hashes.')
    for key in ('base_data_path', 'source_checkpoint', 'reference_checkpoint'):
        if not isinstance(manifest.get(key), str) or str(_path(manifest[key])) not in files:
            raise ValueError(f'Replenishment lacks recorded provenance for {key}.')
    for name, digest in files.items():
        if (not Path(name).is_absolute() or not isinstance(digest, str) or len(digest) != 64
                or any(char not in '0123456789abcdef' for char in digest)):
            raise ValueError('Replenishment source hashes must be absolute paths and SHA256 values.')
        if verify_sources and (not Path(name).is_file() or file_sha256(name) != digest):
            raise ValueError(f'Replenishment source is missing or changed: {name}')
    return manifest


def prepare_manifest(manifest_path=DEFAULT_MANIFEST, *,
                     base_data_path='MLP/stencil/data/run3/base_500.h5',
                     source_checkpoint='MLP/stencil/models/run3/base_500_stencil.pt',
                     reference_checkpoint='MLP/stencil/models/run2/base_500_stencil.pt',
                     source_run_roots=None, seed=10402, training_design_count=17,
                     evaluation_design_count=5, candidate_count=12000):
    """Create a source-hashed, geometry-only manifest with predetermined roles.

    The training candidates fill gaps relative to the 63 original eligible
    training designs. Test candidates fill gaps relative to all existing nominal
    initial/feedback designs and the new training designs. Only coordinates are
    used for candidate selection; no candidate power labels are generated or
    used to accept/reject geometry.
    """
    import torch
    from scipy.stats import qmc
    from analysis.surrogate_diagnostics.saved_artifacts import load_result, restricted_graph_readers
    from .data import StencilDataset

    manifest_path = _path(manifest_path)
    csv_path = manifest_path.with_name('designs.csv')
    if manifest_path.exists() or csv_path.exists():
        raise FileExistsError(f'Refusing to overwrite replenishment plan: {manifest_path.parent}')
    training_design_count = _positive_int(training_design_count, 'training_design_count')
    evaluation_design_count = _positive_int(evaluation_design_count, 'evaluation_design_count')
    candidate_count = _positive_int(candidate_count, 'candidate_count')
    base_data_path, source_checkpoint, reference_checkpoint = map(_path, (base_data_path, source_checkpoint, reference_checkpoint))
    roots = list(source_run_roots) if source_run_roots is not None else [f'MLP/stencil/data/run{n}' for n in (1, 2, 3)]
    roots = list(map(_path, roots))
    source_paths = {base_data_path, source_checkpoint, reference_checkpoint}
    with restricted_graph_readers():
        initial = StencilDataset([base_data_path])
    original = initial.x.numpy()
    if len(original) != 100 or initial.raw_row_count != 500:
        raise ValueError('Replenishment requires the unchanged original 100-design / 500-row dataset.')
    payload = torch.load(source_checkpoint, map_location='cpu', weights_only=True)
    metadata = payload['training_metadata']
    if metadata.get('stability_policy') != 'all_five' or metadata.get('current_round') != 0:
        raise ValueError('Replenishment source checkpoint must be the stable-only base checkpoint.')
    if metadata['base_data_sha256'] != file_sha256(base_data_path):
        raise ValueError('Replenishment source checkpoint and original base data differ.')
    anchors = original[metadata['eligible_train_group_indices']]
    if len(anchors) != 63 or len(metadata['eligible_validation_group_indices']) != 15:
        raise ValueError('Expected the existing 63 training / 15 validation eligible design split.')
    forbidden = [original]
    for root in roots:
        for name in ('metadata.json', 'initial_samples.csv', 'base_500.h5', 'final_result.pkl'):
            path = root / name
            if not path.is_file():
                raise FileNotFoundError(f'Existing comparison run source is missing: {path}')
            source_paths.add(path)
        # Existing initial coordinates are the same but verify their bytes.
        if file_sha256(root / 'base_500.h5') != metadata['base_data_sha256']:
            raise ValueError('Existing comparison initial labels differ from the source dataset.')
        result = load_result(root / 'final_result.pkl')
        feedback = np.asarray(result['data'], dtype=np.float64)
        if feedback.shape != (40, 2) or not np.isfinite(feedback).all():
            raise ValueError('Expected forty finite saved feedback geometries per comparison run.')
        forbidden.append(feedback)
    hashes = {str(path): file_sha256(path) for path in sorted(source_paths)}
    forbidden = np.unique(np.concatenate(forbidden), axis=0)
    bounds = np.asarray(DEFAULT_BOUNDS)
    low, span = bounds[:, 0], bounds[:, 1] - bounds[:, 0]
    candidates = qmc.LatinHypercube(d=2, seed=seed).random(candidate_count)
    raw = low + candidates * span
    candidates = candidates[stable_stencil_mask(raw)]
    candidates = candidates[_nearest_distance(candidates, (forbidden - low) / span) > 1e-16]
    training = _maximin(candidates, (anchors - low) / span, training_design_count)
    evaluation = _maximin(candidates, np.concatenate(((forbidden - low) / span, training)), evaluation_design_count)
    designs = []
    for role, points in (('training', training), ('evaluation', evaluation)):
        for index, point in enumerate(low + points * span):
            designs.append({'design_id': f'{role}_{index:03d}', 'role': role,
                            'itm_roc_m': float(point[0]), 'etm_roc_m': float(point[1])})
    manifest = {
        'schema_version': 1, 'experiment': 'stencil_run4_stable_replenishment',
        'training_design_count': training_design_count, 'evaluation_design_count': evaluation_design_count,
        'seed': seed, 'sampling_seed': seed, 'candidate_pool_count': candidate_count,
        'candidate_stable_count': len(candidates), 'sampling_method': 'seeded_LHS_candidates_then_geometry_only_maximin',
        'bounds_m': bounds.tolist(), 'perturbation_fraction': DEFAULT_PERTURBATION_FRACTION,
        'cavity_length_m': DEFAULT_CAVITY_LENGTH_M, 'stability_policy': 'all_five',
        'stability_convention': STABILITY_CONVENTION, 'stability_boundary_policy': STABILITY_BOUNDARY_POLICY,
        'base_data_path': str(base_data_path), 'source_checkpoint': str(source_checkpoint),
        'reference_checkpoint': str(reference_checkpoint), 'source_files': hashes,
        'original_training_group_indices': metadata['train_group_indices'],
        'original_validation_group_indices': metadata['validation_group_indices'],
        'eligible_training_group_indices': metadata['eligible_train_group_indices'],
        'eligible_validation_group_indices': metadata['eligible_validation_group_indices'],
        'excluded_existing_nominal_rocs': forbidden.tolist(), 'designs': designs,
        'label_policy': 'geometry_only_selection; retain all stable low/zero powers; no target filtering',
        'evaluation_policy': 'reserved before training; label and evaluate only after all training; never replay or select checkpoints',
        'power_simulations_performed_during_preparation': 0,
    }
    validate_manifest(manifest)
    if any(file_sha256(path) != digest for path, digest in hashes.items()):
        raise RuntimeError('An existing source changed while preparing replenishment geometry.')
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=('design_id', 'role', 'itm_roc_m', 'etm_roc_m'))
        writer.writeheader()
        writer.writerows(designs)
    with manifest_path.open('x') as stream:
        json.dump(manifest, stream, indent=2)
        stream.write('\n')
    return manifest_path


def _simulate_design(itm, etm):
    """Yield exactly five labeled graphs using the original fixed-q convention."""
    import perturbation
    from archive.GNN.GNN_utils import kat_manipulation, model_to_nx_port
    from oracles import finesse_sim
    from utils.finesse_base import base_kat

    nominal = kat_manipulation(itm, etm, base_kat, nominal_q_value=None)
    pd, powers, q_names, q_values = finesse_sim(nominal)
    yield model_to_nx_port(nominal, pd, powers, q_names, q_values), itm, etm
    q = q_values[q_names.index('q_ITM_p1_i')]
    fixed_q = None if q == 0 else q
    (ip, im), (ep, em), _ = perturbation.calc_perturbed_params(itm, etm)
    for partner_itm, partner_etm in ((ip, etm), (im, etm), (itm, ep), (itm, em)):
        kat = kat_manipulation(partner_itm, partner_etm, base_kat, nominal_q_value=fixed_q)
        pd, powers, q_names, q_values = finesse_sim(kat)
        yield model_to_nx_port(kat, pd, powers, q_names, q_values), partner_itm, partner_etm


def _simulate_role(manifest_path, output_path, role):
    """Generate new role-specific labels, without modifying any original source."""
    from archive.GNN.GNN_utils import append_graph_to_h5
    from perturbation import roc_perturbation_percent
    from utils.progress import progress_bar, write
    from utils.training_groups import INITIAL_SAMPLE_TYPES

    manifest_path, output_path = _path(manifest_path), _path(output_path)
    manifest = validate_manifest(manifest_path)
    if roc_perturbation_percent != manifest['perturbation_fraction']:
        raise ValueError('Live perturbation settings differ from the frozen replenishment manifest.')
    samples_path = output_path.with_name(output_path.stem + '_samples.csv')
    partial = output_path.with_name('.' + output_path.name + '.partial')
    partial_csv = samples_path.with_name('.' + samples_path.name + '.partial')
    if str(output_path) in manifest['source_files'] or str(samples_path) in manifest['source_files']:
        raise ValueError('A replenishment output cannot replace an original source.')
    for candidate in (output_path, samples_path, partial, partial_csv):
        if candidate.exists():
            raise FileExistsError(f'Replenishment output already exists: {candidate}')
    if output_path.suffix != '.h5':
        raise ValueError('Replenishment label files must use .h5.')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_hash = file_sha256(manifest_path)
    with h5py.File(partial, 'x') as handle:
        handle.attrs['design_group_size'] = 5
        handle.attrs['roc_perturbation_fraction'] = manifest['perturbation_fraction']
        handle.attrs['supplementation_role'] = role
        handle.attrs['replenishment_manifest_path'] = str(manifest_path)
        handle.attrs['replenishment_manifest_sha256'] = manifest_hash
        handle.attrs['original_base_data_sha256'] = manifest['source_files'][manifest['base_data_path']]
    try:
        selected = role_designs(manifest, role)
        with partial_csv.open('x', newline='') as stream, progress_bar(total=5 * len(selected), desc=f'{role} additions') as bar:
            writer = csv.writer(stream)
            writer.writerow(('design_id', 'sample_type', 'h5_key', 'itm_roc_m', 'etm_roc_m', 'manifest_design_id', 'role'))
            for design_id, item in enumerate(selected):
                count = 0
                for offset, (graph, itm, etm) in enumerate(_simulate_design(item['itm_roc_m'], item['etm_roc_m'])):
                    if offset >= 5:
                        raise RuntimeError('A supplemental stencil yielded too many power rows.')
                    append_graph_to_h5(graph, partial)
                    writer.writerow((design_id, INITIAL_SAMPLE_TYPES[offset], f'sim_{5 * design_id + offset}',
                                     itm, etm, item['design_id'], role))
                    stream.flush()
                    bar.update(1)
                    count += 1
                if count != 5:
                    raise RuntimeError('A supplemental stencil must contain exactly five power rows.')
        if file_sha256(manifest_path) != manifest_hash:
            raise RuntimeError('Replenishment manifest changed while generating labels.')
        validate_manifest(manifest_path)
        validate_generated_dataset(partial, manifest_path, role)
        # Hard links provide exclusive creation, unlike rename's replace behavior.
        os.link(partial, output_path)
        os.link(partial_csv, samples_path)
    finally:
        partial.unlink(missing_ok=True)
        partial_csv.unlink(missing_ok=True)
    write(f'Generated {len(selected)} new {role} stencils / {5 * len(selected)} labels: {output_path}')
    return output_path


def simulate_training_extension(manifest_path, output_path):
    return _simulate_role(manifest_path, output_path, 'training')


def simulate_reserved_test(manifest_path, output_path):
    return _simulate_role(manifest_path, output_path, 'evaluation')


def validate_generated_dataset(path, manifest_path, role):
    """Require role, manifest, source, and exact five-row geometry agreement."""
    from analysis.surrogate_diagnostics.saved_artifacts import restricted_graph_readers
    from .data import StencilDataset

    path, manifest_path = _path(path), _path(manifest_path)
    manifest = validate_manifest(manifest_path)
    with h5py.File(path, 'r') as handle:
        expected = {
            'design_group_size': 5, 'roc_perturbation_fraction': manifest['perturbation_fraction'],
            'supplementation_role': role, 'replenishment_manifest_path': str(manifest_path),
            'replenishment_manifest_sha256': file_sha256(manifest_path),
            'original_base_data_sha256': manifest['source_files'][manifest['base_data_path']],
        }
        for key, value in expected.items():
            if handle.attrs.get(key) != value:
                raise ValueError(f'Replenishment dataset provenance disagrees: {key}.')
    with restricted_graph_readers():
        dataset = StencilDataset([path], perturbation_fraction=manifest['perturbation_fraction'])
    rocs = role_rocs(manifest, role)
    if len(dataset) != len(rocs) or dataset.raw_row_count != 5 * len(rocs):
        raise ValueError('Replenishment dataset contains an unexpected number of designs or rows.')
    if not np.allclose(dataset.x.numpy(), rocs, rtol=0, atol=1e-10):
        raise ValueError('Replenishment dataset geometries differ from their reserved manifest role.')
    if not np.all(dataset.group_sizes.numpy() == 5):
        raise ValueError('Replenishment labels require complete five-row stencils.')
    return {'role': role, 'design_count': len(dataset), 'power_label_count': dataset.raw_row_count,
            'manifest_sha256': file_sha256(manifest_path),
            'dataset_sha256': file_sha256(path), 'nominal_rocs': rocs.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default=str(DEFAULT_MANIFEST))
    args = parser.parse_args()
    print(prepare_manifest(args.manifest))


if __name__ == '__main__':
    main()
