"""Joint MC dropout samples in physical units, with isolated inference RNGs."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .evaluation import objective_costs
from .features import ROC_MODE
from .model import decode_outputs


INTERVAL_LEVELS = (0.025, 0.975)


def json_value(value):
    """Strict JSON uses null for unavailable summaries; NPZ retains raw values."""
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def distribution_stats(samples):
    """Unconditional moments/quantiles, unavailable if any draw is nonfinite."""
    values = np.asarray(samples)
    shape = values.shape[1:]
    result = {key: np.full(shape, np.nan) for key in ('mean', 'std', 'lower', 'upper')}
    valid = np.isfinite(values).all(axis=0)
    if valid.any():
        accepted = values[:, valid]
        result['mean'][valid] = accepted.mean(axis=0)
        result['std'][valid] = accepted.std(axis=0, ddof=1)
        result['lower'][valid], result['upper'][valid] = np.quantile(accepted, INTERVAL_LEVELS, axis=0)
    return result


def covariance(samples):
    values = np.asarray(samples)
    result = np.full((values.shape[1], values.shape[2], values.shape[2]), np.nan)
    valid = np.isfinite(values).all(axis=(0, 2))
    if valid.any():
        selected = values[:, valid]
        centered = selected - selected.mean(axis=0)
        result[valid] = np.einsum('tni,tnj->nij', centered, centered) / (len(values) - 1)
    return result


@dataclass(frozen=True)
class StencilUncertainty:
    nominal_rocs: np.ndarray
    deterministic_powers: np.ndarray
    native_valid_flags: np.ndarray
    power_samples: np.ndarray
    delta_samples: np.ndarray
    cost_samples: np.ndarray
    seed: int
    dropout_p: float

    @property
    def n_samples(self):
        return self.power_samples.shape[0]

    @property
    def cost_valid(self):
        return np.isfinite(self.cost_samples)

    def summary(self):
        power = distribution_stats(self.power_samples)
        delta = distribution_stats(self.delta_samples)
        cost = distribution_stats(self.cost_samples)
        power_covariance, delta_covariance = covariance(self.power_samples), covariance(self.delta_samples)
        records = []
        for index, rocs in enumerate(self.nominal_rocs):
            native = bool(self.native_valid_flags[index].all())
            draws = self.power_samples[:, index]
            valid_count = int(self.cost_valid[:, index].sum())
            records.append({
                'nominal_rocs': rocs, 'native_valid_flags': self.native_valid_flags[index],
                'deterministic_powers_w': self.deterministic_powers[index],
                'power_w': {key: value[index] for key, value in power.items()},
                'delta_w': {key: value[index] for key, value in delta.items()},
                'power_covariance_w2': power_covariance[index], 'delta_covariance_w2': delta_covariance[index],
                'cost': {key: value[index] for key, value in cost.items()},
                'valid_cost_samples': valid_count,
                'invalid_cost_samples': self.n_samples - valid_count,
                'invalid_cost_fraction': 1 - valid_count / self.n_samples,
                'cost_summary_status': 'available' if valid_count == self.n_samples else 'unavailable_invalid_draws',
                'failure_counts': {
                    'native_guard_failed': self.n_samples if not native else 0,
                    'nonfinite_network_power': int((~np.isfinite(draws).all(axis=1)).sum()) if native else 0,
                    'negative_reconstructed_power': int((draws < 0).any(axis=1).sum()) if native else 0,
                    'nonpositive_nominal_power': int((draws[:, 0] <= 0).sum()) if native else 0,
                    'nonfinite_or_invalid_cost': self.n_samples - valid_count if native else 0,
                },
            })
        return json_value({
            'method': 'mc_dropout', 'n_samples': self.n_samples, 'seed': self.seed,
            'dropout_p': self.dropout_p, 'interval_quantile_levels': INTERVAL_LEVELS,
            'std_definition': 'sample_standard_deviation_ddof_1_not_standard_error',
            'uncertainty_interpretation': 'approximate_model_spread_not_calibrated_observation_noise',
            'invalid_cost_policy': 'any_invalid_draw_makes_unconditional_cost_moments_and_interval_unavailable',
            'power_order': ['nominal', 'ITM_plus', 'ITM_minus', 'ETM_plus', 'ETM_minus'],
            'delta_order': ['ITM_plus', 'ITM_minus', 'ETM_plus', 'ETM_minus'],
            'designs': records,
        })


class FrozenDropoutSampler:
    """A fixed, shared bank of dropout subnetworks for one PSO search.

    Each draw applies the same two masks to every candidate. A candidate has
    the same draws when evaluated again, reordered, or in another batch. The
    inverted dropout scaling matches training. Sharing masks across candidates
    gives PSO a fixed function to optimize instead of fresh sampling noise.

    Run8 inference is CPU float64 with a trained 64/64 two-ROC model. Construct
    a new sampler for each fine-tuned checkpoint. No modules are replaced and
    all model training flags are restored on exit.
    """

    def __init__(self, predictor, *, n_samples=64, seed=271828):
        if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 2:
            raise ValueError('n_samples must be an integer >= 2.')
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
            raise ValueError('MC seed must be an integer in [0, 2**63).')
        self.predictor = predictor
        self.n_samples, self.seed = n_samples, seed
        self._validate_model()
        self.dropout_p = float(predictor.model.dropout_p)
        # This private generator neither consumes nor reseeds training/PSO RNGs.
        generator = torch.Generator(device='cpu').manual_seed(seed)
        self._masks = tuple(
            (torch.rand((n_samples, 64), dtype=torch.float64, generator=generator)
             >= self.dropout_p).to(dtype=torch.float64) / (1.0 - self.dropout_p)
            for _ in range(2)
        )
        digest = hashlib.sha256()
        for mask in self._masks:
            digest.update(mask.numpy().astype('<f8', copy=False).tobytes(order='C'))
        self.mask_sha256 = digest.hexdigest()

    @property
    def masks(self):
        """Copies of the [draw, neuron] inverted-dropout masks, by layer."""
        return tuple(mask.clone() for mask in self._masks)

    def _validate_model(self):
        from .model import StencilMLP
        model = self.predictor.model
        if (type(model) is not StencilMLP or model.feature_mode != ROC_MODE
                or model.config['hidden_sizes'] != [64, 64] or model.dropout_p <= 0):
            raise ValueError('Fixed dropout requires the trained two-ROC 64/64 StencilMLP with positive dropout_p.')
        if any(parameter.device.type != 'cpu' or parameter.dtype != torch.float64
               for parameter in model.parameters()):
            raise ValueError('Fixed dropout acquisition inference requires CPU float64 weights.')
        expected = ((nn.Linear, (2, 64)), (nn.SiLU, None),
                    (nn.Linear, (64, 64)), (nn.SiLU, None))
        if len(model.backbone) != len(expected):
            raise ValueError('Fixed dropout requires the standard Linear/SiLU 64/64 backbone.')
        for layer, (kind, dimensions) in zip(model.backbone, expected):
            if type(layer) is not kind or (dimensions is not None and
                    (layer.in_features, layer.out_features) != dimensions):
                raise ValueError('Fixed dropout requires the standard Linear/SiLU 64/64 backbone.')
        if (len(model.hidden_dropout) != 2 or any(type(layer) is not nn.Dropout
                or layer.p != model.dropout_p for layer in model.hidden_dropout)
                or type(model.nominal_head) is not nn.Linear
                or (model.nominal_head.in_features, model.nominal_head.out_features) != (64, 1)
                or type(model.response_head) is not nn.Linear
                or (model.response_head.in_features, model.response_head.out_features) != (64, 4)):
            raise ValueError('Fixed dropout requires the standard dropout modules and five output heads.')
        if hasattr(self, 'dropout_p') and model.dropout_p != self.dropout_p:
            raise ValueError('The trained dropout probability changed; construct a new fixed sampler.')

    def sample(self, params_matrix, base_kat):
        self._validate_model()
        params = np.array(params_matrix, dtype=np.float64, copy=True)
        if params.ndim != 2 or params.shape[1] != 2 or not np.isfinite(params).all():
            raise ValueError('MC prediction requires finite nominal ROCs[N,2].')
        model = self.predictor.model
        flags_before = [(module, module.training) for module in model.modules()]
        try:
            with torch.random.fork_rng(devices=[]), torch.inference_mode():
                model.eval()
                deterministic = self.predictor.predict_stencil_batch(params, base_kat)
                if len(deterministic) != len(params):
                    raise ValueError('The predictor returned an unexpected number of designs.')
                flags = np.asarray([row.valid_flags for row in deterministic], dtype=bool).reshape(-1, 5)
                deterministic_powers = np.asarray([row.powers for row in deterministic], dtype=np.float64).reshape(-1, 5)
                selected = flags.all(axis=1)
                powers = np.full((self.n_samples, len(params), 5), np.nan)
                deltas = np.full((self.n_samples, len(params), 4), np.nan)
                if selected.any():
                    inputs = torch.as_tensor(params[selected], dtype=torch.float64)
                    # [draw, candidate, neuron]; masks broadcast over candidates.
                    hidden = ((inputs - model.input_mean) / model.input_scale).unsqueeze(0)
                    hidden = hidden.expand(self.n_samples, -1, -1)
                    for index, mask in enumerate(self._masks):
                        hidden = model.backbone[index * 2](hidden)
                        hidden = model.backbone[index * 2 + 1](hidden) * mask[:, None, :]
                    outputs = torch.cat((torch.nn.functional.softplus(model.nominal_head(hidden)),
                                         model.response_head(hidden)), dim=2)
                    log_power, response = decode_outputs(outputs.reshape(-1, 5))
                    nominal = log_power.expm1()
                    powers[:, selected] = torch.cat((nominal, nominal + response), dim=1).reshape(
                        self.n_samples, int(selected.sum()), 5).numpy()
                    deltas[:, selected] = response.reshape(self.n_samples, int(selected.sum()), 4).numpy()
                steps = np.tile(abs(params) * self.predictor.perturbation_fraction, (self.n_samples, 1))
                costs = objective_costs(powers.reshape(-1, 5), steps).reshape(self.n_samples, len(params))
                costs[:, ~selected] = np.inf
                return StencilUncertainty(params, deterministic_powers, flags, powers, deltas,
                                          costs, self.seed, self.dropout_p)
        finally:
            for module, flag in flags_before:
                module.training = flag


def sample_stencil_uncertainty(predictor, params_matrix, base_kat, *, n_samples=64, seed=271828):
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 2:
        raise ValueError('n_samples must be an integer >= 2.')
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError('MC seed must be an integer in [0, 2**63).')
    model = predictor.model
    if model.feature_mode != ROC_MODE or model.dropout_p <= 0:
        raise ValueError('MC dropout requires a two-ROC checkpoint trained with positive dropout_p.')
    params = np.array(params_matrix, dtype=np.float64, copy=True)
    if params.ndim != 2 or params.shape[1] != 2 or not np.isfinite(params).all():
        raise ValueError('MC prediction requires finite nominal ROCs[N,2].')
    flags_before = [(module, module.training) for module in model.modules()]
    device = next(model.parameters()).device
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    try:
        # The native geometry/fixed-q guard is evaluated once per design.
        model.eval()
        deterministic = predictor.predict_stencil_batch(params, base_kat)
        flags = np.asarray([p.valid_flags for p in deterministic], dtype=bool).reshape(-1, 5)
        deterministic_powers = np.asarray([p.powers for p in deterministic], dtype=np.float64).reshape(-1, 5)
        selected = flags.all(axis=1)
        powers = np.full((n_samples, len(params), 5), np.nan)
        deltas = np.full((n_samples, len(params), 4), np.nan)
        if selected.any():
            inputs = torch.as_tensor(params[selected], dtype=torch.float64, device=device)
            with torch.random.fork_rng(devices=cuda_devices), torch.inference_mode():
                # Seed only generators whose states fork_rng has captured.
                torch.default_generator.manual_seed(seed)
                if cuda_devices:
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(seed)
                for module in model.modules():
                    if isinstance(module, nn.Dropout):
                        module.train(True)
                for sample in range(n_samples):
                    log_power, response = decode_outputs(model(inputs))
                    nominal = log_power.expm1()
                    powers[sample, selected] = torch.cat((nominal, nominal + response), dim=1).cpu().numpy()
                    deltas[sample, selected] = response.cpu().numpy()
        costs = objective_costs(powers.reshape(-1, 5), np.tile(abs(params) * predictor.perturbation_fraction, (n_samples, 1)))
        costs = costs.reshape(n_samples, len(params))
        costs[:, ~selected] = np.inf
        return StencilUncertainty(params, deterministic_powers, flags, powers, deltas, costs, seed, model.dropout_p)
    finally:
        for module, prior_flag in flags_before:
            module.training = prior_flag


def save_uncertainty(prefix, result, *, metadata=None):
    prefix = Path(prefix)
    raw_path, summary_path = prefix.with_suffix('.npz'), prefix.with_suffix('.json')
    if raw_path.exists() or summary_path.exists():
        raise FileExistsError(f'Uncertainty artifact already exists: {prefix}')
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with raw_path.open('xb') as stream:
        np.savez_compressed(stream, nominal_rocs=result.nominal_rocs,
                            deterministic_powers=result.deterministic_powers,
                            native_valid_flags=result.native_valid_flags,
                            power_samples=result.power_samples, delta_samples=result.delta_samples,
                            cost_samples=result.cost_samples, cost_valid=result.cost_valid)
    summary = result.summary()
    summary.update(metadata=json_value(metadata or {}), raw_samples_file=raw_path.name,
                   raw_samples_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest())
    with summary_path.open('x') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return {'summary_path': str(summary_path), 'samples_path': str(raw_path),
            'summary_sha256': hashlib.sha256(summary_path.read_bytes()).hexdigest(),
            'samples_sha256': summary['raw_samples_sha256']}
