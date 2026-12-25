"""Versioned nominal beam features, independent of optical power labels."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path

import finesse
import numpy as np

from utils.cavity_stability import stable_stencil_mask

ROC_MODE = 'rocs_v1'
BEAM_MODE = 'rocs_log_beam_radii_v1'
ROC_NAMES = ('ITM_Rc', 'ETM_Rc')
BEAM_NAMES = (*ROC_NAMES, 'log_w_ITM_over_1m', 'log_w_ETM_over_1m')


def feature_names(mode=ROC_MODE):
    if mode not in (ROC_MODE, BEAM_MODE):
        raise ValueError(f'Unknown stencil feature mode: {mode!r}')
    return ROC_NAMES if mode == ROC_MODE else BEAM_NAMES


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()


def make_feature_config(base_kat=None):
    if base_kat is None:
        from utils.finesse_base import gnn_base_kat
        base_kat = gnn_base_kat
    template = base_kat.deepcopy()
    template.ITM.Rc, template.ETM.Rc = -1934., 2245.
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        script = template.unparse()
    # Finesse regeneration can move blank lines around its operations block
    # between processes. Formatting/comments are not part of the optical model.
    script = '\n'.join(line.strip() for line in script.splitlines()
                       if line.strip() and not line.lstrip().startswith('#'))
    return {
        'recipe_version': 1, 'feature_mode': BEAM_MODE,
        'feature_names': list(BEAM_NAMES), 'radius_nodes': ['ITM.p2.o', 'ETM.p1.i'],
        'input_q_node': 'ITM.p1.i', 'axis': 'qx', 'radius_units': 'm',
        'log_reference_m': 1., 'beam_policy': 'unforced_nominal_cavity_eigenmode',
        'wavelength_m': float(template.lambda0), 'cavity_length_m': float(template.CAV.L),
        'perturbation_fraction': .0033, 'stability_policy': 'all_five',
        'finesse_version': finesse.__version__,
        'optical_template_sha256': hashlib.sha256(script.encode()).hexdigest(),
    }


def validate_feature_config(config, base_kat=None):
    if not isinstance(config, dict):
        raise ValueError('Beam checkpoint requires a feature configuration.')
    # The v1 recipe has one exact convention; changing any setting requires a new recipe.
    expected = make_feature_config(base_kat)
    if config != expected:
        raise ValueError('Beam feature configuration differs from the supported/live optical model.')
    return config


def trace_nominal_features(kat):
    """Return q, two radii and diagnostic using exactly one unforced trace."""
    try:
        if not kat.cavArm.is_stable:
            raise ValueError('Nominal geometry is unstable.')
        trace = kat.beam_trace()
        q = complex(trace.get('ITM.p1.i').qx)
        radii = []
        for node in ('ITM.p2.o', 'ETM.p1.i'):
            beam = trace.get(node)
            wx, wy = float(beam.qx.w), float(beam.qy.w)
            if not np.isfinite([wx, wy]).all() or min(wx, wy) <= 0:
                raise ValueError(f'Invalid beam radius at {node}.')
            if not np.isclose(wx, wy, rtol=1e-9, atol=1e-12):
                raise ValueError(f'Beam recipe requires axisymmetry at {node}.')
            radii.append(wx)
        if not np.isfinite([q.real, q.imag]).all() or q.imag <= 0:
            raise ValueError('Invalid nominal input q.')
        return q, np.asarray(radii, dtype=np.float64), None
    except Exception as exc:
        return 0j, np.full(2, np.nan), str(exc)


def encode_inputs(raw_rocs, radii=None, *, feature_mode=ROC_MODE):
    rocs = np.asarray(raw_rocs, dtype=np.float64)
    if rocs.ndim != 2 or rocs.shape[1] != 2 or not np.isfinite(rocs).all():
        raise ValueError('Feature encoding requires finite ROC[N,2].')
    feature_names(feature_mode)
    if feature_mode == ROC_MODE:
        return rocs.copy()
    radii = np.asarray(radii, dtype=np.float64)
    if radii.shape != rocs.shape or not np.isfinite(radii).all() or (radii <= 0).any():
        raise ValueError('Beam encoding requires finite positive radii[N,2].')
    return np.column_stack((rocs, np.log(radii)))


@dataclass
class FeatureBatch:
    inputs: np.ndarray
    nominal_q: np.ndarray
    radii: np.ndarray
    valid: np.ndarray
    diagnostics: list


def build_feature_batch(raw_rocs, base_kat=None, *, feature_mode=BEAM_MODE,
                        feature_config=None, cache=None):
    feature_names(feature_mode)
    rocs = encode_inputs(raw_rocs)
    if feature_mode == ROC_MODE:
        return FeatureBatch(rocs, np.zeros(len(rocs), dtype=complex),
                            np.full_like(rocs, np.nan), np.ones(len(rocs), dtype=bool), [None]*len(rocs))
    if base_kat is None:
        from utils.finesse_base import gnn_base_kat
        base_kat = gnn_base_kat
    config = make_feature_config(base_kat) if feature_config is None else validate_feature_config(feature_config, base_kat)
    key_prefix = config_hash(config)
    valid = stable_stencil_mask(rocs, config['perturbation_fraction'], config['cavity_length_m'])
    q, radii = np.zeros(len(rocs), dtype=np.complex128), np.full_like(rocs, np.nan)
    diagnostics = ['Excluded by all-five geometry policy.' if not v else None for v in valid]
    kat = None
    for i in np.flatnonzero(valid):
        key = (key_prefix, rocs[i].tobytes())
        entry = None if cache is None else cache.get(key)
        if entry is None:
            if kat is None:
                kat = base_kat.deepcopy()
            kat.ITM.Rc, kat.ETM.Rc = map(float, rocs[i])
            entry = trace_nominal_features(kat)
            if entry[2] is None and cache is not None:
                cache[key] = (entry[0], entry[1].copy(), None)
        q[i], radii[i], diagnostics[i] = entry
        valid[i] = diagnostics[i] is None
    inputs = np.full((len(rocs), 4), np.nan, dtype=np.float64)
    if valid.any():
        inputs[valid] = encode_inputs(rocs[valid], radii[valid], feature_mode=BEAM_MODE)
    return FeatureBatch(inputs, q, radii, valid, diagnostics)


def cohort_features(raw_rocs, ids, roles, config, *, path=None, source_hashes=None):
    """Read/create an immutable numeric cohort cache, or trace read-only."""
    rocs = encode_inputs(raw_rocs)
    identity = {'feature_config': config, 'feature_config_sha256': config_hash(config),
                'design_ids': list(ids), 'roles': list(roles), 'source_sha256': source_hashes or {}}
    validate_feature_config(config)
    if len(ids) != len(rocs) or len(roles) != len(rocs):
        raise ValueError('Feature cache roles/IDs must match geometry rows.')
    path = None if path is None else Path(path)
    sidecar = None if path is None else path.with_suffix('.json')
    if path is not None and (path.exists() or sidecar.exists()):
        if not path.is_file() or not sidecar.is_file():
            raise ValueError('Incomplete feature cache.')
        meta = json.loads(sidecar.read_text())
        if any(meta.get(k) != v for k, v in identity.items()) or meta.get('npz_sha256') != sha256(path):
            raise ValueError('Stale or corrupted feature cache provenance.')
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != {'rocs', 'inputs', 'radii', 'nominal_q'}:
                raise ValueError('Unexpected feature cache arrays.')
            arrays = {k: data[k].copy() for k in data.files}
        if (not np.array_equal(arrays['rocs'], rocs) or arrays['rocs'].dtype != np.float64
                or arrays['inputs'].dtype != np.float64 or arrays['radii'].dtype != np.float64
                or arrays['nominal_q'].dtype != np.complex128
                or arrays['inputs'].shape != (len(rocs), 4) or arrays['radii'].shape != rocs.shape
                or arrays['nominal_q'].shape != (len(rocs),)
                or not all(np.isfinite(v).all() for v in arrays.values())
                or (arrays['nominal_q'].imag <= 0).any()
                or not np.array_equal(arrays['inputs'], encode_inputs(rocs, arrays['radii'], feature_mode=BEAM_MODE))):
            raise ValueError('Invalid feature cache values.')
        return arrays['inputs'], {'path': str(path.resolve()), 'sha256': sha256(path),
                                  'sidecar_sha256': sha256(sidecar)}
    batch = build_feature_batch(rocs, feature_config=config)
    if not batch.valid.all():
        invalid = [(ids[i], rocs[i].tolist(), batch.diagnostics[i]) for i in np.flatnonzero(~batch.valid)]
        raise ValueError(f'Required cohort beam features failed: {invalid}')
    record = None
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as f:
            np.savez_compressed(f, rocs=rocs, inputs=batch.inputs, radii=batch.radii, nominal_q=batch.nominal_q)
        with sidecar.open('x') as f:
            json.dump({**identity, 'npz_sha256': sha256(path)}, f, indent=2, allow_nan=False)
        record = {'path': str(path.resolve()), 'sha256': sha256(path), 'sidecar_sha256': sha256(sidecar)}
    return batch.inputs, record
