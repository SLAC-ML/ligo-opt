"""Run7 real-data mocked launch and seeded dropout checks; never starts a run."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .checkpoint import load_checkpoint, save_checkpoint
from .dropout_run import record_selected_uncertainty
from .evaluation import objective_costs
from .predictor import StencilPowerPredictor
from .preflight_width_run import run_preflight as preflight_reused_labels


def inspect_dropout(model, train, validation, checkpoint, settings, metadata):
    from utils.finesse_base import gnn_base_kat
    modules = list(model.hidden_dropout)
    if len(modules) != 2 or any(module.p != .1 for module in modules):
        raise ValueError('Run7 must mask 10% of activations after both hidden layers.')
    root = Path(__file__).resolve().parents[2]
    inputs = train['x'][:3]
    # Strict old-checkpoint loading and exact historical forward arithmetic.
    for number in (4, 6):
        with torch.random.fork_rng(devices=[]):
            old, _ = load_checkpoint(root / f'MLP/stencil/models/run{number}/base_500_stencil.pt', device='cpu')
        normalized = (inputs - old.input_mean) / old.input_scale
        hidden = old.backbone(normalized)
        expected = torch.cat((F.softplus(old.nominal_head(hidden)), old.response_head(hidden)), dim=1)
        torch.testing.assert_close(old(inputs), expected, rtol=0, atol=0)
    scratch = Path(checkpoint).parent.parent / 'dropout_probe.pt'
    save_checkpoint(scratch, model, 'p_ITM_p2_i', training_metadata={
        'current_round': 0, 'stability_policy': 'all_five', 'cavity_length_m': 3994.47,
    })
    before = torch.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]):
        predictor = StencilPowerPredictor(scratch, device='cpu')
        rocs = inputs[:1].numpy()
        deterministic = predictor.predict_stencil_batch(rocs, gnn_base_kat)[0]
        first = predictor.predict_stencil_uncertainty_batch(rocs, gnn_base_kat, n_samples=64, seed=271829)
        second = predictor.predict_stencil_uncertainty_batch(rocs, gnn_base_kat, n_samples=64, seed=271829)
        np.testing.assert_array_equal(first.power_samples, second.power_samples)
        if not (first.power_samples.std(axis=0) > 0).any():
            raise ValueError('Dropout masks did not produce stochastic variation.')
        repeated = predictor.predict_stencil_batch(rocs, gnn_base_kat)[0]
        np.testing.assert_array_equal(repeated.powers, deterministic.powers)
    record = {
        'powers': dict(zip(('nominal', 'ITM_plus', 'ITM_minus', 'ETM_plus', 'ETM_minus'), deterministic.powers)),
        'cost': float(objective_costs(np.asarray([deterministic.powers]), abs(rocs) * .0033)[0]),
    }
    captured = record_selected_uncertainty(scratch, rocs[0], record,
                                          Path(checkpoint).parent.parent / 'probe_uncertainty', 1)
    with np.load(captured['samples_path'], allow_pickle=False) as raw:
        if raw['power_samples'].shape != (64, 1, 5) or raw['delta_samples'].shape != (64, 1, 4):
            raise ValueError('Online uncertainty records have incorrect sample shapes.')
    torch.testing.assert_close(before, torch.get_rng_state(), rtol=0, atol=0)
    return {
        'dropout_p': .1, 'mc_samples': 64, 'mc_reproducible': True,
        'mc_nonzero_variation': True, 'mc_preserves_rng_and_deterministic_predictions': True,
        'historical_forward_outputs_exact': True, 'online_uncertainty_artifacts_verified': True,
    }


def run_preflight():
    return preflight_reused_labels(run_number=7, inspect_extra=inspect_dropout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = run_preflight()
    text = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            stream.write(text)
    print(text)


if __name__ == '__main__':
    main()
