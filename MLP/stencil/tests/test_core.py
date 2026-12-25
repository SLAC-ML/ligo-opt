"""Behavioral checks for fixed-step grouping, direct supervision, and isolation."""

import math
from pathlib import Path
import pickle
import tempfile
import unittest

import h5py
import networkx as nx
import numpy as np
import torch

from MLP.checkpoint import load_checkpoint as load_scalar_checkpoint
from MLP.checkpoint import save_checkpoint as save_scalar_checkpoint
from MLP.losses import PowerPredictionLoss, signed_delta_losses
from MLP.model import build_power_predictor
from MLP.stencil.checkpoint import load_checkpoint, save_checkpoint
from MLP.stencil.data import StencilDataset, initial_delta_scale
from MLP.stencil.losses import GroupedStencilLoss
from MLP.stencil.model import build_stencil_predictor, decode_outputs, encode_deltas


DETECTOR = "p_ITM_p2_i"


def write_design(path, *, group_size=5, fraction=.0033, wrong_q=False,
                 failed_nominal=False, failed_partner=False, powers=None,
                 declared_group_size=True, offset=0.):
    r_i, r_e = -1934.123456789 + offset, 2245.987654321 + offset
    s_i, s_e = abs(fraction * r_i), abs(fraction * r_e)
    geometry = ((r_i, r_e), (r_i + s_i, r_e), (r_i - s_i, r_e),
                (r_i, r_e + s_e), (r_i, r_e - s_e))
    if powers is None:
        powers = [282.09, 282.0891, 282.0888, 282.0882, 282.0894]
    with h5py.File(path, "w") as handle:
        if declared_group_size:
            handle.attrs["design_group_size"] = group_size
        for index in reversed(range(group_size)):
            q = (0., 0.) if failed_nominal and index == 0 else (-1000., 400.)
            if failed_partner and index == 2:
                q = (0., 0.)
            if wrong_q and index == 3:
                q = (-999., 400.)
            graph = nx.DiGraph()
            graph.add_node("ITM.p1.i", Rc=geometry[index][0], q_re=q[0], q_im=q[1])
            graph.add_node("ETM.p1.i", Rc=geometry[index][1])
            graph.add_node("ITM.p2.i", pd=powers[index])
            handle.create_dataset(f"sim_{index}", data=np.void(pickle.dumps(graph)))
    return r_i, r_e


class StencilCoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_grouped_targets_preserve_full_precision_and_provenance(self):
        path = self.root / "base.h5"
        rocs = write_design(path)
        data = StencilDataset(path, DETECTOR)
        self.assertEqual(len(data), 1)
        self.assertEqual(data.raw_row_count, 5)
        self.assertEqual(data.x.dtype, torch.float64)
        self.assertEqual(data.y.dtype, torch.float64)
        self.assertEqual(data.x[0].tolist(), list(rocs))
        self.assertNotEqual(data.x[0, 0].item(), data.x[0, 0].float().item())
        torch.testing.assert_close(data.deltas, torch.tensor([
            [-.0009, -.0012, -.0018, -.0006]], dtype=torch.float64), atol=1e-12, rtol=0)
        self.assertEqual(data.delta_mask.tolist(), [[True] * 4])
        self.assertEqual(data.row_indices, [(0, 1, 2, 3, 4)])
        self.assertEqual(data.provenance[0]["row_keys"], [f"sim_{i}" for i in range(5)])
        self.assertTrue(data.nominal_q_valid.all())
        self.assertTrue(data.fixed_q_valid.all())
        self.assertEqual(initial_delta_scale(data.deltas, data.delta_mask), 1.)

    def test_nominal_only_feedback_has_no_invented_response_and_preserves_failed_labels(self):
        path = self.root / "round1.h5"
        write_design(path, group_size=1, declared_group_size=False,
                     failed_nominal=True, powers=[0.])
        data = StencilDataset(path)
        self.assertEqual(data.group_sizes.tolist(), [1])
        self.assertEqual(data.y.item(), 0.)
        self.assertFalse(data.delta_mask.any())
        self.assertFalse(data.fixed_q_valid.any())
        with self.assertRaisesRegex(ValueError, "requires initial training perturbations"):
            initial_delta_scale(data.deltas, data.delta_mask)

    def test_zero_nominal_and_failed_partner_groups_retain_old_response_labels(self):
        p0 = self.root / "fallback.h5"
        p1 = self.root / "failed_partner.h5"
        write_design(p0, failed_nominal=True, powers=[0., 20., 0., 0., 0.])
        write_design(p1, failed_partner=True, powers=[282., 281., 0., 280., 281.])
        data = StencilDataset([p0, p1])
        self.assertEqual(data.raw_row_count, 10)
        self.assertEqual(data.nominal_q_valid.tolist(), [False, True])
        self.assertTrue(data.delta_mask.all())
        self.assertEqual(data.deltas[0].tolist(), [20., 0., 0., 0.])
        self.assertEqual(data.fixed_q_valid[1].tolist(), [True, False, True, True])
        self.assertEqual(data.row_indices[1], (5, 6, 7, 8, 9))
        expected = data.deltas.square().mean().sqrt().item()
        self.assertEqual(initial_delta_scale(data.deltas, data.delta_mask), expected)

    def test_rejects_wrong_steps_and_nonfixed_nonzero_q(self):
        for name, settings, message in (
            ("wrong_step", {"fraction": .004}, "fixed ROC perturbation fraction"),
            ("wrong_q", {"wrong_q": True}, "partner q must equal"),
        ):
            with self.subTest(name=name):
                path = self.root / f"{name}.h5"
                write_design(path, **settings)
                with self.assertRaisesRegex(ValueError, message):
                    StencilDataset(path)

    def test_nominal_only_file_with_missing_q_and_positive_power_is_rejected(self):
        path = self.root / "bad.h5"
        write_design(path, group_size=1, failed_nominal=True)
        with self.assertRaisesRegex(ValueError, "zero-q simulation must have zero power"):
            StencilDataset(path)

    def test_odd_even_decoding_is_exact_and_can_represent_two_negative_responses(self):
        deltas = torch.tensor([[-.004, -.001, .1, -.2]], dtype=torch.float64)
        output = torch.cat((torch.tensor([[math.log1p(282.)]], dtype=torch.float64),
                            encode_deltas(deltas)), dim=1)
        nominal, decoded = decode_outputs(output)
        torch.testing.assert_close(decoded, deltas, atol=1e-16, rtol=0)
        self.assertEqual(nominal.item(), output[0, 0].item())

    def test_group_loss_matches_scalar_five_row_objective(self):
        config = {"supervision": "nominal_delta", "delta_weight": 10.}
        truth = torch.tensor([[282.09, 282.08, 282.07, 282.06, 282.05]], dtype=torch.float64)
        prediction = torch.tensor([[282.089, 282.075, 282.068, 282.055, 282.051]], dtype=torch.float64)
        target_deltas = truth[:, 1:] - truth[:, :1]
        predicted_deltas = prediction[:, 1:] - prediction[:, :1]
        outputs = torch.cat((prediction[:, :1].log1p(), encode_deltas(predicted_deltas)), dim=1)
        criterion = GroupedStencilLoss(config, delta_scale_w=8.92519708813148)
        actual = criterion(outputs, truth[:, :1].log1p(), target_deltas,
                           torch.ones_like(target_deltas, dtype=torch.bool))
        nominal = PowerPredictionLoss(config)(prediction[:, :1].log1p(), truth[:, :1].log1p())
        delta = signed_delta_losses(
            prediction[:, 1:].reshape(-1, 1).log1p(),
            truth[:, 1:].reshape(-1, 1).log1p(),
            prediction[:, :1].expand(-1, 4).reshape(-1, 1).log1p(),
            truth[:, :1].expand(-1, 4).reshape(-1, 1).log1p(),
            8.92519708813148,
        ).mean()
        torch.testing.assert_close(actual, nominal + 10. * delta, atol=1e-13, rtol=1e-10)

    def test_response_loss_does_not_depend_on_nominal_output_and_masks_remove_gradients(self):
        outputs = torch.tensor([[1., .1, .2, .3, .4], [1., .1, .2, .3, .4]],
                               dtype=torch.float64, requires_grad=True)
        targets = outputs[:, :1].detach().clone()
        deltas = torch.zeros((2, 4), dtype=torch.float64)
        mask = torch.tensor([[True] * 4, [False] * 4])
        criterion = GroupedStencilLoss({"mode": "log_smooth_l1"}, delta_scale_w=1.)
        criterion(outputs, targets, deltas, mask).sum().backward()
        self.assertEqual(outputs.grad[0, 0].item(), 0.)
        self.assertTrue((outputs.grad[0, 1:] != 0).all())
        self.assertTrue((outputs.grad[1] == 0).all())

    def test_model_is_float64_positive_nominal_and_checkpoint_roundtrip_isolated(self):
        model = build_stencil_predictor({"hidden_sizes": [8, 8]})
        inputs = torch.tensor([[-2000., 2500.], [-3000., 3500.]], dtype=torch.float64)
        model.set_normalization(inputs)
        before = model(inputs)
        self.assertEqual(before.dtype, torch.float64)
        self.assertEqual(before.shape, (2, 5))
        self.assertTrue((before[:, 0] > 0).all())
        self.assertTrue(all(value.dtype == torch.float64 for value in model.state_dict().values()))
        path = self.root / "stencil.pt"
        save_checkpoint(path, model, DETECTOR, {"delta_scale_w": 8.92519708813148})
        loaded, payload = load_checkpoint(path, device="cpu")
        torch.testing.assert_close(loaded(inputs), before, atol=0, rtol=0)
        self.assertEqual(payload["model_kind"], "stencil")
        self.assertEqual(payload["response_units"], "W")
        self.assertEqual(payload["perturbation_fraction"], .0033)
        with self.assertRaises(ValueError):
            load_scalar_checkpoint(path, device="cpu")
        scalar_path = self.root / "scalar.pt"
        save_scalar_checkpoint(scalar_path, build_power_predictor(), DETECTOR)
        with self.assertRaisesRegex(ValueError, "Unsupported stencil checkpoint"):
            load_checkpoint(scalar_path, device="cpu")

    def test_checkpoint_rejects_corrupt_precision_or_fraction_contract(self):
        path = self.root / "stencil.pt"
        save_checkpoint(path, build_stencil_predictor(), DETECTOR)
        payload = torch.load(path, weights_only=True)
        payload["perturbation_fraction"] = .004
        torch.save(payload, path)
        with self.assertRaisesRegex(ValueError, "inconsistent perturbation fractions"):
            load_checkpoint(path, device="cpu")
        with self.assertRaisesRegex(ValueError, "must all use float64"):
            save_checkpoint(path, build_stencil_predictor().float(), DETECTOR)


if __name__ == "__main__":
    unittest.main()
