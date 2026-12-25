"""Synthetic regressions for beam-radius BAX scoring and fixed draws."""

import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from MLP.stencil import beam_bax_run
from MLP.stencil.beam_bax import score_queries
from MLP.stencil.beam_bax_search import BeamDropoutBank
from MLP.stencil.model import BEAM_RADII_OUTPUT_MODE, build_stencil_predictor


MINIMA = np.array([[-2706., 2810.], [-2702., 2819.], [-2645., 2880.], [-2635., 2887.]])
FANTASY_NOISE = np.array([[0., 0.], [.2, -.1], [-.4, .3]])


class BeamBaxScoringTests(unittest.TestCase):
    def test_joint_radii_can_discriminate_bins_with_equal_marginals(self):
        low, high = np.log([.03, .08])
        predictions = np.array([
            [[low, low], [low, low], [low, low]],
            [[high, high], [high, high], [low, high]],
            [[low, high], [low, low], [high, low]],
            [[high, low], [high, high], [high, high]],
        ])
        scores = score_queries(MINIMA, predictions, radius_error_scale=[.05, .05],
                              fantasy_noise=FANTASY_NOISE)
        self.assertAlmostEqual(scores[0], math.log(2.0), places=12)
        self.assertEqual(scores[1], 0.0)
        self.assertAlmostEqual(scores[2], math.log(2.0), places=12)

    def test_score_matches_direct_gaussian_mixture_entropy(self):
        predictions = np.array([[-3., -3.2], [-3.1, -3.], [-2.6, -2.7]])
        scale = np.array([.16, .21])
        prior = np.array([2 / 3, 1 / 3])
        posterior_entropies = []
        for generating_mean in predictions:
            for noise in FANTASY_NOISE:
                observation = generating_mean + noise * scale
                squared_distance = np.square((observation - predictions) / scale).sum(axis=1)
                weights = np.exp(-.5 * squared_distance)
                bins = np.array([weights[:2].sum(), weights[2]]) / weights.sum()
                posterior_entropies.append(-np.sum(bins * np.log(bins)))
        expected = -np.sum(prior * np.log(prior)) - np.mean(posterior_entropies)
        actual = score_queries(MINIMA[[0, 1, 2]], predictions[:, None, :],
                               radius_error_scale=scale, fantasy_noise=FANTASY_NOISE)
        np.testing.assert_allclose(actual, [expected], rtol=1e-12, atol=1e-14)

    def test_signed_coordinates_use_floor_and_one_bin_has_zero_information(self):
        predictions = np.log(np.array([[[.03, .03]], [[.08, .08]]]))
        options = {"radius_error_scale": [.05, .05], "fantasy_noise": FANTASY_NOISE}
        same_bin = score_queries([[-24., 1.], [-.2, 10.]], predictions, **options)
        across_zero = score_queries([[-.2, 1.], [.2, 10.]], predictions, **options)
        np.testing.assert_array_equal(same_bin, [0.0])
        self.assertAlmostEqual(across_zero[0], math.log(2.0), places=12)

    def test_draw_order_candidate_order_and_chunking_preserve_scores(self):
        rng = np.random.default_rng(18)
        predictions = rng.normal(-3., .1, size=(4, 5, 2))
        options = {"radius_error_scale": [.10, .13], "seed": 140, "n_fantasies": 8}
        first = score_queries(MINIMA, predictions, chunk_size=5, **options)
        draws = [2, 1, 3, 0]
        candidates = [2, 4, 1, 0, 3]
        reordered = score_queries(MINIMA[draws], predictions[draws][:, candidates],
                                  chunk_size=2, **options)
        np.testing.assert_allclose(reordered, first[candidates], rtol=1e-12, atol=1e-14)
        self.assertTrue(((0 <= first) & (first <= math.log(2.0))).all())

    def test_invalid_predictions_or_log_radius_scale_are_rejected(self):
        valid = np.zeros((len(MINIMA), 1, 2))
        invalid = valid.copy()
        invalid[0, 0, 1] = np.nan
        for predictions, radius_scale in (
            (valid[:, :, :1], [.1, .1]), (invalid, [.1, .1]),
            (valid, [.0, .1]), (valid, [.1, np.inf]),
        ):
            with self.subTest(radius_scale=radius_scale, shape=predictions.shape):
                with self.assertRaises(ValueError):
                    score_queries(MINIMA, predictions, radius_error_scale=radius_scale)


class BeamDropoutBankTests(unittest.TestCase):
    def test_masks_are_fixed_across_calls_and_do_not_advance_torch_rng(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            model = build_stencil_predictor({
                "output_mode": BEAM_RADII_OUTPUT_MODE, "output_size": 2, "dropout_p": .10,
            })
        model.set_normalization(torch.from_numpy(MINIMA))
        before = torch.get_rng_state().clone()
        bank = BeamDropoutBank(model, n_samples=8, seed=42)
        same_seed = BeamDropoutBank(model, n_samples=8, seed=42)
        other_seed = BeamDropoutBank(model, n_samples=8, seed=43)
        draws = bank.predict_log_radii(MINIMA)
        torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)
        self.assertEqual(draws.shape, (8, len(MINIMA), 2))
        self.assertEqual(draws.dtype, np.float64)
        self.assertTrue((draws.std(axis=0) > 0).all())
        self.assertEqual(bank.mask_sha256, same_seed.mask_sha256)
        self.assertNotEqual(bank.mask_sha256, other_seed.mask_sha256)
        np.testing.assert_array_equal(draws, same_seed.predict_log_radii(MINIMA))
        order = [2, 3, 1, 0]
        np.testing.assert_allclose(bank.predict_log_radii(MINIMA[order]), draws[:, order],
                                   rtol=1e-13, atol=1e-13)
        batched = np.concatenate([bank.predict_log_radii(chunk) for chunk in np.array_split(MINIMA, 2)],
                                 axis=1)
        np.testing.assert_allclose(batched, draws, rtol=1e-13, atol=1e-13)


class BeamBaxRunnerTests(unittest.TestCase):
    def test_proposal_can_query_a_design_outside_the_pso_minima(self):
        minima = np.array([[-2103., 2111.], [-2109., 2113.], [-2190., 2206.], [-2193., 2208.]])
        informative = np.array([-2140., 2160.])
        candidates = np.array([[-2153., 2178.], informative])

        def predict(points):
            logs = np.full((4, len(points), 2), np.log(.055))
            at_informative = (points == informative).all(axis=1)
            logs[:2, at_informative, 0] = np.log(.045)
            logs[2:, at_informative, 0] = np.log(.065)
            return logs

        with (
            patch.object(beam_bax_run, "BeamDropoutBank") as bank,
            patch.object(beam_bax_run, "find_minima", return_value=minima),
        ):
            bank.return_value.predict_log_radii.side_effect = predict
            bank.return_value.mask_sha256 = "synthetic-mask"
            proposal = beam_bax_run._propose(
                object(), candidates, np.empty((0, 2)), 3994.47, [.01, .01], round_number=1,
            )
        np.testing.assert_array_equal(proposal["rocs_m"], informative)
        self.assertAlmostEqual(proposal["information_gain_nats"], math.log(2))
        self.assertEqual(proposal["candidate_count"], len(candidates) + len(minima))

    def test_saved_observation_is_replayed_after_interrupted_fit(self):
        rocs = np.array([[-2175., 2206.], [-2300., 2250.], [-2360., 2270.]])
        radii = np.array([[.050, .060], [.047, .050], [.045, .051]])
        train = np.array([True, True, False])
        provenance = {"feature_config": {"cavity_length_m": 3994.47}}
        queries = [{"rocs_m": [-2109., 2112.]}, {"rocs_m": [-2117., 2122.]}]
        observations = [
            {"radii_m": [.054, .054], "cost": .51, "error": None},
            {"radii_m": None, "cost": None, "error": "synthetic trace failure"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "fixture.npz"
            reference.write_bytes(b"synthetic reference")
            arguments = {"data_dir": root / "data", "model_dir": root / "models"}
            with torch.random.fork_rng(devices=[]):
                model = build_stencil_predictor(beam_bax_run.BEAM_MODEL_CONFIG)
            model.set_normalization(rocs[train])
            with (
                patch.object(beam_bax_run, "TOTAL_ROUNDS", 2),
                patch.object(beam_bax_run, "DEFAULT_REFERENCE_GRID", reference),
                patch.object(beam_bax_run, "_load_training_cache", return_value=(rocs, radii, train, provenance)),
                patch.object(beam_bax_run, "_query_bank", return_value=np.empty((0, 2))),
                patch.object(beam_bax_run, "_fit", return_value=(model, {})) as fit,
                patch.object(beam_bax_run, "_propose", side_effect=queries) as propose,
                patch.object(beam_bax_run, "_observe", side_effect=observations) as observe,
                patch.object(beam_bax_run, "_fine_tune", side_effect=[RuntimeError("interrupted"), None]) as tune,
                patch.object(beam_bax_run, "_evaluate_grid", return_value=({}, root / "grid.npz")),
            ):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    beam_bax_run.run_experiment(**arguments)
                saved = beam_bax_run._read_record(root / "data/rounds/round01.json")
                self.assertEqual(saved["observation"], observations[0])
                self.assertEqual(observe.call_count, 1)

                summary = beam_bax_run.run_experiment(**arguments, resume=True)
                self.assertEqual(summary["completed_rounds"], 2)
                self.assertEqual(summary["successful_traces"], 1)
                self.assertEqual(summary["best_verified"]["round"], 1)
                self.assertEqual(fit.call_count, 1)
                self.assertEqual(propose.call_count, 2)
                self.assertEqual(observe.call_count, 2)
                self.assertEqual(tune.call_count, 2)
                np.testing.assert_array_equal(tune.call_args.args[1][-1], queries[0]["rocs_m"])
                np.testing.assert_array_equal(tune.call_args.args[2][-1], observations[0]["radii_m"])

                self.assertEqual(beam_bax_run.run_experiment(**arguments, resume=True), summary)
                self.assertEqual(observe.call_count, 2)
                self.assertEqual(propose.call_count, 2)


if __name__ == "__main__":
    unittest.main()
