"""Exercise the driver's recorded seeds with small, real particle swarms.

Optical evaluation is replaced with a bounded quadratic objective. Swarm
initialization and every PSO step use the installed optimizer implementation.
"""

from contextlib import nullcontext
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from MLP.tests.test_run_selection import load_driver


class PsoSeedingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.driver = load_driver(Path(self.directory.name), "MLP")
        self.original_rng_state = np.random.get_state()
        self.addCleanup(np.random.set_state, self.original_rng_state)

    def assert_rng_equal(self, first, second):
        self.assertEqual(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        self.assertEqual(first[2:], second[2:])

    def search(self, round_number=1, target=(-2., -1.), fail_step=False):
        """Call the production loop, retaining actual swarms and random draws."""
        driver = self.driver
        instances = []
        random_draws = []
        original_rand = np.random.rand

        def record_rand(*shape):
            values = original_rand(*shape)
            random_draws.append(values.copy())
            return values

        class CapturedPSO(driver.SteppablePSO):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.initial_x = self.X.copy()
                self.initial_v = self.V.copy()
                self.positions = []
                instances.append(self)

            def step(self):
                if fail_step:
                    np.random.rand(3)
                    raise RuntimeError("synthetic PSO step failure")
                result = super().step()
                self.positions.append(self.X.copy())
                return result

        def objective(position):
            return float(np.sum((position - np.asarray(target)) ** 2))

        outside_state = np.random.get_state()

        def feedback(position):
            # PSO randomness must be restored before optical feedback begins.
            self.assert_rng_equal(outside_state, np.random.get_state())
            return objective(position)

        feedback_cost = Mock(side_effect=feedback)
        recorder = Mock()
        recorder.verified_record.return_value = {"powers": {"nominal": 1.}}
        with (
            patch.object(driver, "PSO_SETTINGS", dict(pop=6, max_iter=4, w=.5,
                                                       c1=.8, c2=.9, verbose=False)),
            patch.object(driver, "main_wrapper_PSO", side_effect=[feedback_cost, objective]),
            patch.object(driver, "SteppablePSO", CapturedPSO),
            patch.object(driver, "PowerEvaluationRecorder", return_value=recorder),
            patch.object(driver, "tqdm", side_effect=lambda iterable, **kwargs: nullcontext(iterable)),
            patch.object(np.random, "rand", side_effect=record_rand),
        ):
            result = driver._full_gnn_loop(round_number, driver.DETECTOR, -3., 4., -2., 5.)
        self.assert_rng_equal(outside_state, np.random.get_state())
        feedback_cost.assert_called_once()
        return instances[0], random_draws, result

    def test_recorded_round_seed_replays_swarm_despite_unrelated_numpy_draws(self):
        metadata = self.driver._pso_metadata()
        np.random.seed(21)
        first, first_draws, first_result = self.search(round_number=2)
        np.random.seed(907)
        np.random.rand(137)
        repeated, repeated_draws, repeated_result = self.search(round_number=2)
        generator = np.random.RandomState(metadata["round_seeds"][1])
        np.testing.assert_array_equal(first.initial_x,
                                      generator.uniform([-3., -2.], [4., 5.], size=(6, 2)))
        np.testing.assert_array_equal(first.initial_v,
                                      generator.uniform([-7., -7.], [7., 7.], size=(6, 2)))
        for left, right in zip(
            [first.initial_x, first.initial_v, *first.positions, *first_draws],
            [repeated.initial_x, repeated.initial_v, *repeated.positions, *repeated_draws],
        ):
            np.testing.assert_array_equal(left, right)
        self.assertEqual(len(first_draws), 8)  # Two movement coefficient arrays per step.
        np.testing.assert_array_equal(first_result[0], repeated_result[0])
        np.testing.assert_array_equal(first_result[1], repeated_result[1])

    def test_matched_objectives_share_randomness_but_can_follow_different_paths(self):
        first, first_draws, _ = self.search(target=(-2., -1.))
        other, other_draws, _ = self.search(target=(3., 4.))
        np.testing.assert_array_equal(first.initial_x, other.initial_x)
        np.testing.assert_array_equal(first.initial_v, other.initial_v)
        self.assertEqual(len(first_draws), len(other_draws))
        for left, right in zip(first_draws, other_draws):
            np.testing.assert_array_equal(left, right)
        self.assertTrue(any(not np.array_equal(left, right)
                            for left, right in zip(first.positions, other.positions)))
        next_round, _, _ = self.search(round_number=2)
        self.assertFalse(np.array_equal(first.initial_x, next_round.initial_x))

    def test_failed_swarm_construction_or_step_restores_numpy_state(self):
        outside_state = np.random.get_state()
        with self.assertRaisesRegex(RuntimeError, "PSO step failure"):
            self.search(fail_step=True)
        self.assert_rng_equal(outside_state, np.random.get_state())

        def failed_constructor(**kwargs):
            np.random.rand(11)
            raise RuntimeError("synthetic constructor failure")

        with (
            patch.object(self.driver, "main_wrapper_PSO", return_value=Mock()),
            patch.object(self.driver, "SteppablePSO", side_effect=failed_constructor),
            self.assertRaisesRegex(RuntimeError, "constructor failure"),
        ):
            self.driver._full_gnn_loop(1, self.driver.DETECTOR, -3., 4., -2., 5.)
        self.assert_rng_equal(outside_state, np.random.get_state())

    def test_seed_schedule_validates_uint32_bounds_and_round_count_before_writes(self):
        for values in (
            {"PSO_SEED": -1}, {"PSO_SEED": 2**32}, {"PSO_SEED": 1.5},
            {"PSO_SEED": True}, {"PSO_SEED": None}, {"TOTAL_ROUNDS": 0},
            {"TOTAL_ROUNDS": -1}, {"TOTAL_ROUNDS": 1.5}, {"TOTAL_ROUNDS": True},
            {"PSO_SEED": 2**32 - 2, "TOTAL_ROUNDS": 2},
        ):
            with (
                self.subTest(values=values),
                patch.multiple(self.driver, **values),
                patch.object(self.driver, "generate_initial_data") as generate,
                patch.object(self.driver, "write_run_metadata") as metadata,
                self.assertRaises((TypeError, ValueError)),
            ):
                self.driver._prepare_new_run()
            generate.assert_not_called()
            metadata.assert_not_called()
            self.assertFalse(self.driver.DATA_DIR.exists())
            self.assertFalse(self.driver.MODEL_DIR.exists())
        with patch.multiple(self.driver, PSO_SEED=2**32 - 3, TOTAL_ROUNDS=2):
            self.assertEqual(self.driver._pso_round_seeds(), [2**32 - 2, 2**32 - 1])
        with patch.multiple(self.driver, PSO_SEED=0, TOTAL_ROUNDS=1):
            self.assertEqual(self.driver._pso_round_seeds(), [1])

    def test_invalid_round_is_rejected_before_swarm_creation(self):
        for round_number in (0, -1, 3, True, 1.5):
            with (
                self.subTest(round_number=round_number),
                patch.object(self.driver, "main_wrapper_PSO", return_value=Mock()),
                patch.object(self.driver, "SteppablePSO") as swarm,
                self.assertRaises((TypeError, ValueError)),
            ):
                self.driver._full_gnn_loop(round_number, self.driver.DETECTOR, -3., 4., -2., 5.)
            swarm.assert_not_called()


if __name__ == "__main__":
    unittest.main()
