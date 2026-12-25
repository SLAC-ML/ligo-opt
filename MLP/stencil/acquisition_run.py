"""Frozen run8 controls, exact base initialization, and Finesse incumbents.

This module does not alter the physical objective.  Incumbents use only saved
Finesse powers from eligible initial training designs and new run8 feedback.
"""

from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import torch

from .dropout_run import MODEL_CONFIG, build_plan as dropout_plan
from .evaluation import objective_costs
from .features import ROC_MODE, sha256
from .width_run import BASE_TRAINING, FINETUNE_TRAINING, RUN_CONTROLS


ACQUISITION_SETTINGS = {
    'method': 'local_mc_dropout_uncertainty_bonus',
    'cost_mode': 'full', 'samples': 64, 'seed': 271828,
    'seed_rule': 'seed + selection_round',
    'kappa_schedule': [0.0, 0.0, 0.0, 0.25],
    'local_half_width_m': [270.0, 250.0],
    'global_bounds_m': [[-4134.0, -1434.0], [1745.0, 4245.0]],
    'duplicate_tolerance_m': 0.1,
    'invalid_draw_policy': 'reject_candidate_if_any_cost_draw_invalid',
    'base_initialization': 'exact_run7_base_weights_and_frozen_preprocessing',
}


def kappa_for_round(selection_round):
    if (isinstance(selection_round, bool) or not isinstance(selection_round, int)
            or not 1 <= selection_round <= RUN_CONTROLS['TOTAL_ROUNDS']):
        raise ValueError('selection_round must be an integer in [1,40].')
    schedule = ACQUISITION_SETTINGS['kappa_schedule']
    return schedule[(selection_round - 1) % len(schedule)]


def _validate_base_payload(payload):
    config = {**payload.get('model_config', {})}
    config.setdefault('feature_mode', ROC_MODE)
    if config != MODEL_CONFIG or payload.get('detector') != RUN_CONTROLS['DETECTOR']:
        raise ValueError('Run8 requires the two-ROC 64-by-64 run7 dropout base checkpoint.')
    metadata = payload.get('training_metadata', {})
    if metadata.get('current_round') != 0 or metadata.get('round_data_sha256'):
        raise ValueError('Run8 initialization must use a base checkpoint without feedback.')
    return metadata


def build_plan(repo_root):
    """Freeze labels and comparison evidence; no run7 feedback enters fitting."""
    root = Path(repo_root)
    plan = deepcopy(dropout_plan(root))
    source = root / 'MLP/stencil/models/run7/base_500_stencil.pt'
    payload = torch.load(source, map_location='cpu', weights_only=True)
    metadata = _validate_base_payload(payload)
    if (metadata.get('training_group_count') != 80
            or metadata.get('validation_group_count') != 15):
        raise ValueError('Run7 base must retain the prepared 80/15 training/validation cohorts.')
    plan['source_files'][str(source.resolve())] = sha256(source)
    for stage, name in [('base', 'base_500_stencil.pt'),
                        ('final', 'stencil_predictor_finetuned_round40.pt')]:
        path = root / 'MLP/stencil/models/run7' / name
        plan['comparison_checkpoint_sha256'][f'stencil_run7_{stage}'] = sha256(path)
    plan.update({
        'experiment': 'stencil_run8_local_mc_dropout_acquisition',
        'primary_baseline': 'stencil_run7',
        'acquisition': deepcopy(ACQUISITION_SETTINGS),
        'base_initialization': {
            'source_checkpoint': str(source.resolve()),
            'source_checkpoint_sha256': sha256(source),
            'weights_and_normalization': 'exact_tensor_copy',
            'new_base_optimizer_updates': 0,
            'run7_feedback_used_for_training_or_incumbent': False,
        },
        'incumbent_initialization': 'eligible_initial_training_63_plus_supplemental_training_17_only',
        'planned_total_optimizer_updates': 12940,
    })
    # Run8's selection settings replace run7's deterministic-PSO statement.
    plan['uncertainty'] = {**plan['uncertainty'],
                           'pso_prediction_mode': 'fixed_shared_dropout_masks_per_search',
                           'report_sample_source': 'saved_original_online_acquisition_draws'}
    plan['uncertainty'].pop('diagnostic_samples', None)
    plan['uncertainty'].pop('diagnostic_seed_rule', None)
    return plan


def validate_sources(repo_root):
    root = Path(repo_root)
    prepared = json.loads((root / 'MLP/stencil/experiments/run8/manifest.json').read_text())
    if prepared != build_plan(root):
        raise ValueError('Run8 sources or controls differ from the prepared manifest.')
    return prepared


def validate_driver(driver):
    """Reject drift before production directories or labels are created."""
    if ((driver['SURROGATE_TYPE'], driver['MLP_VARIANT'], driver['RUN_NUMBER'])
            != ('MLP', 'stencil', 8)):
        raise ValueError('Driver must select the prepared stencil run8.')
    if (not driver['STENCIL_ACQUISITION_ENABLED']
            or any(driver[name] for name in ('STENCIL_WIDTH_ENABLED', 'STENCIL_DROPOUT_ENABLED',
                                            'STENCIL_BEAM_ENABLED', 'STENCIL_REPLENISHMENT_ENABLED'))):
        raise ValueError('Run8 must use its dedicated two-ROC acquisition workflow.')
    if driver['STENCIL_ACQUISITION_SETTINGS'] != ACQUISITION_SETTINGS:
        raise ValueError('Run8 acquisition settings differ from the prepared plan.')
    base, finetune, config = driver['_active_training_settings']()
    if config != MODEL_CONFIG:
        raise ValueError('Run8 requires the prepared two-input dropout model configuration.')
    root = Path(driver['REPO_ROOT'])
    reference = str(root / 'MLP/stencil/models/run2/base_500_stencil.pt')
    extra = str(driver['SUPPLEMENTAL_TRAINING_PATH'])
    for name, actual, expected in [('base', base, BASE_TRAINING),
                                   ('finetune', finetune, FINETUNE_TRAINING)]:
        if actual != {**expected, 'reference_checkpoint': reference,
                      'supplemental_training_data': extra}:
            raise ValueError(f'Run8 {name} training controls differ from the prepared plan.')
    for key, value in RUN_CONTROLS.items():
        if driver[key] != value:
            raise ValueError(f'Run8 control changed: {key}.')
    if driver['INITIAL_DATA_REUSE_SOURCE'] != 'MLP/stencil/data/run4/base_500.h5':
        raise ValueError('Run8 must reuse the exact run4 base dataset.')
    if driver['STENCIL_REPLENISHMENT_MANIFEST'] != root / 'MLP/stencil/experiments/run4/manifest.json':
        raise ValueError('Run8 must retain run4 supplemental design roles.')
    if driver['perturbation'].roc_perturbation_percent != 0.0033:
        raise ValueError('Run8 perturbation fraction changed.')
    if driver['PSOoptimizer'].EVALUATION_MODE != 'perturbed':
        raise ValueError('Run8 must retain perturbed evaluation mode.')
    if (driver['calc'].COST_MODE != 'full'
            or driver['calc'].FULL_POWER_WEIGHT != 0.5
            or driver['calc'].FULL_PERTURBATION_WEIGHT != 0.5):
        raise ValueError('Run8 must retain the full physical objective with equal weights.')


def prepare_base_checkpoint(source, destination, data_dir):
    """Clone tensors exactly, relocating only run-local data provenance.

    The destination base and supplemental HDF5 files must already be exact
    copies.  The run2 preprocessing reference and run4 role manifest stay
    frozen at their original locations.
    """
    source, destination, data_dir = Path(source), Path(destination), Path(data_dir).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    before = sha256(source)
    payload = torch.load(source, map_location='cpu', weights_only=True)
    metadata = _validate_base_payload(payload)
    metadata = deepcopy(metadata)
    filename = metadata.get('base_data_filename')
    if not isinstance(filename, str) or Path(filename).name != filename:
        raise ValueError('Source checkpoint lacks a valid base_data_filename.')
    base = data_dir / filename
    extra_source = metadata.get('supplemental_training_data')
    if not isinstance(extra_source, str) or not extra_source:
        raise ValueError('Run8 source checkpoint lacks supplemental training provenance.')
    extra = data_dir / Path(extra_source).name
    for path, digest in [(base, metadata.get('base_data_sha256')),
                         (extra, metadata.get('supplemental_training_sha256'))]:
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'Run8 local data does not match the base checkpoint: {path}')
    for prefix in ('eligible_train', 'eligible_validation', 'excluded_train', 'excluded_validation'):
        key = f'{prefix}_group_indices'
        if key in metadata:
            metadata[f'{prefix}_group_ids'] = [f'{base}:design_{i}' for i in metadata[key]]
    count = metadata.get('supplemental_training_group_count')
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError('Run8 source checkpoint lacks its supplemental group count.')
    metadata['supplemental_training_data'] = str(extra)
    metadata['supplemental_training_group_ids'] = [f'{extra}:design_{i}' for i in range(count)]
    metadata.setdefault('hyperparams', {})['supplemental_training_data'] = str(extra)
    metadata['run8_base_initialization'] = {
        'source_checkpoint': str(source.resolve()), 'source_checkpoint_sha256': before,
        'source_current_round': 0, 'weights_and_normalization': 'exact_tensor_copy',
        'new_base_optimizer_updates': 0, 'run7_feedback_used': False,
    }
    payload = {**payload, 'training_metadata': metadata}
    if sha256(source) != before:
        raise ValueError('Run8 source checkpoint changed while being copied.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('xb') as stream:
        torch.save(payload, stream)
    return str(destination)


class LocalSearchState:
    """A search center controlled exclusively by Finesse reference costs."""

    def __init__(self, params, finesse_reference_cost, evaluated_params, *,
                 global_bounds=None, half_width=None, duplicate_tolerance_m=None,
                 source='initial_training', selection_round=0, history=None):
        self.global_bounds = np.asarray(ACQUISITION_SETTINGS['global_bounds_m']
                                        if global_bounds is None else global_bounds, dtype=float)
        self.half_width = np.asarray(ACQUISITION_SETTINGS['local_half_width_m']
                                    if half_width is None else half_width, dtype=float)
        self.duplicate_tolerance_m = (ACQUISITION_SETTINGS['duplicate_tolerance_m']
                                     if duplicate_tolerance_m is None else duplicate_tolerance_m)
        if (self.global_bounds.shape != (2, 2) or not np.isfinite(self.global_bounds).all()
                or (self.global_bounds[:, 0] >= self.global_bounds[:, 1]).any()
                or self.half_width.shape != (2,) or not np.isfinite(self.half_width).all()
                or (self.half_width <= 0).any()
                or isinstance(self.duplicate_tolerance_m, bool)
                or not isinstance(self.duplicate_tolerance_m, (int, float))
                or not math.isfinite(self.duplicate_tolerance_m) or self.duplicate_tolerance_m < 0):
            raise ValueError('Invalid local-search bounds, half widths, or duplicate tolerance.')
        self.params = self._coordinates(params)
        self.finesse_reference_cost = float(finesse_reference_cost)
        if not math.isfinite(self.finesse_reference_cost):
            raise ValueError('The initial Finesse reference cost must be finite.')
        if (self.params < self.global_bounds[:, 0]).any() or (self.params > self.global_bounds[:, 1]).any():
            raise ValueError('The incumbent must lie inside the global bounds.')
        visited = np.asarray(evaluated_params, dtype=float)
        if visited.size == 0:
            visited = np.empty((0, 2), dtype=float)
        if visited.ndim != 2 or visited.shape[1] != 2 or not np.isfinite(visited).all():
            raise ValueError('Evaluated coordinates must be finite [N,2] values.')
        self.evaluated_params = visited.copy()
        self.source, self.selection_round = str(source), int(selection_round)
        self.history = [] if history is None else deepcopy(history)

    @staticmethod
    def _coordinates(params):
        value = np.asarray(params, dtype=float)
        if value.shape != (2,) or not np.isfinite(value).all():
            raise ValueError('Coordinates must be a finite two-ROC vector.')
        return value.copy()

    @classmethod
    def from_initial_data(cls, data_dir, checkpoint_path, **settings):
        from .data import StencilDataset

        data_dir = Path(data_dir).resolve()
        payload = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        metadata = _validate_base_payload(payload)
        base = data_dir / metadata['base_data_filename']
        extra = data_dir / Path(metadata['supplemental_training_data']).name
        for path, key in [(base, 'base_data_sha256'), (extra, 'supplemental_training_sha256')]:
            if not path.is_file() or sha256(path) != metadata.get(key):
                raise ValueError(f'Initial Finesse data differs from the base checkpoint: {path}')
        options = {'detector': payload['detector'],
                   'perturbation_fraction': payload['perturbation_fraction']}
        initial, supplemental = StencilDataset(base, **options), StencilDataset(extra, **options)
        indices = metadata.get('eligible_train_group_indices')
        if (not isinstance(indices, list) or not indices or len(set(indices)) != len(indices)
                or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(initial) for i in indices)
                or set(indices) & set(metadata.get('validation_group_indices', []))
                or not set(indices) <= set(metadata.get('train_group_indices', []))):
            raise ValueError('Initial incumbent requires valid eligible training indices, excluding validation.')
        if len(supplemental) != metadata.get('supplemental_training_group_count'):
            raise ValueError('Supplemental initial training group count changed.')
        params = np.concatenate([initial.x[indices].numpy(), supplemental.x.numpy()])
        powers = np.concatenate([torch.stack([initial.row_powers[i] for i in indices]).numpy(),
                                 torch.stack(supplemental.row_powers).numpy()])
        steps = np.concatenate([initial.step_sizes[indices].numpy(), supplemental.step_sizes.numpy()])
        costs = objective_costs(powers, steps)
        bounds = np.asarray(settings.get('global_bounds', ACQUISITION_SETTINGS['global_bounds_m']))
        usable = (np.isfinite(costs) & (params >= bounds[:, 0]).all(1)
                  & (params <= bounds[:, 1]).all(1))
        if not usable.any():
            raise ValueError('Initial training labels contain no finite Finesse reference cost inside bounds.')
        index = int(np.argmin(np.where(usable, costs, np.inf)))
        source = ('initial_eligible_base_training' if index < len(indices)
                  else 'initial_supplemental_training')
        return cls(params[index], costs[index], params, source=source, **settings)

    @property
    def incumbent(self):
        return {'params': self.params.tolist(),
                'finesse_reference_cost': self.finesse_reference_cost,
                'source': self.source, 'selection_round': self.selection_round}

    def bounds(self):
        return (np.maximum(self.global_bounds[:, 0], self.params - self.half_width),
                np.minimum(self.global_bounds[:, 1], self.params + self.half_width))

    def duplicate_mask(self, params):
        values = np.asarray(params, dtype=float)
        if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
            raise ValueError('Duplicate filtering requires finite [N,2] coordinates.')
        if not len(self.evaluated_params):
            return np.zeros(len(values), dtype=bool)
        return (np.abs(values[:, None] - self.evaluated_params[None]).max(2)
                <= self.duplicate_tolerance_m).any(1)

    def is_duplicate(self, params):
        return bool(self.duplicate_mask(self._coordinates(params)[None])[0])

    def update_finesse(self, params, finesse_reference_cost, round_number=None):
        value = self._coordinates(params)
        if round_number is None:
            round_number = len(self.history) + 1
        if isinstance(round_number, bool) or not isinstance(round_number, int) or round_number < 1:
            raise ValueError('Finesse feedback round must be a positive integer.')
        if self.is_duplicate(value):
            raise ValueError('Finesse coordinates duplicate an already evaluated training design.')
        if (value < self.global_bounds[:, 0]).any() or (value > self.global_bounds[:, 1]).any():
            raise ValueError('Finesse feedback lies outside the global search bounds.')
        cost = float(finesse_reference_cost)
        improved = math.isfinite(cost) and cost < self.finesse_reference_cost
        self.evaluated_params = np.concatenate([self.evaluated_params, value[None]])
        if improved:
            self.params, self.finesse_reference_cost = value, cost
            self.source, self.selection_round = 'run8_finesse_feedback', round_number
        self.history.append({'params': value.tolist(),
                             'finesse_reference_cost': cost if math.isfinite(cost) else None,
                             'selection_round': round_number, 'improved': bool(improved),
                             'incumbent': self.incumbent})
        return bool(improved)

    def to_dict(self):
        return {'schema_version': 1, **self.incumbent,
                'global_bounds_m': self.global_bounds.tolist(),
                'local_half_width_m': self.half_width.tolist(),
                'duplicate_tolerance_m': self.duplicate_tolerance_m,
                'evaluated_params': self.evaluated_params.tolist(),
                'history': deepcopy(self.history)}

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as stream:
            json.dump(self.to_dict(), stream, indent=2, allow_nan=False)
            stream.write('\n')
        return str(path)

    @classmethod
    def load(cls, path):
        record = json.loads(Path(path).read_text())
        if record.get('schema_version') != 1:
            raise ValueError('Unsupported local-search state schema.')
        return cls(record['params'], record['finesse_reference_cost'], record['evaluated_params'],
                   global_bounds=record['global_bounds_m'], half_width=record['local_half_width_m'],
                   duplicate_tolerance_m=record['duplicate_tolerance_m'], source=record['source'],
                   selection_round=record['selection_round'], history=record['history'])
