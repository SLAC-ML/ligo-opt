"""Small BAX checks independent of saved campaign files."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import run
from MLP.abbot.method_comparison import compare


class AbbotWorkflowTests(unittest.TestCase):
    def test_baseline_is_only_needed_for_comparison(self):
        with TemporaryDirectory() as folder, patch.object(compare, "GREEDY", Path(folder)):
            compare.baseline_config.cache_clear()
            self.addCleanup(compare.baseline_config.cache_clear)
            with self.assertRaisesRegex(FileNotFoundError, "greedy baseline"):
                compare.baseline_config()
            (Path(folder) / "config.json").write_text(json.dumps({"delta_scale_w": 0.01}))
            (Path(folder) / "measurements.csv").touch()
            labels = np.array([[0.01, -0.02, 0., 0.03, 0.04, 0.05]])
            np.testing.assert_allclose(compare.decode(compare.encode(labels)), labels)

    def test_reference_and_bounds(self):
        points = run.initial_points(5, seed=0)
        np.testing.assert_array_equal(points[0], run.REFERENCE)
        self.assertTrue(run.stable(points).all())
        self.assertTrue(((points >= run.LOWER) & (points <= run.UPPER)).all())

    def test_nominal_trace_preserves_template(self):
        template = run.base_kat.deepcopy()
        model = run.kat_manipulation(*run.REFERENCE, template, include_aperture_maps=False)
        self.assertIsNot(model, template)
        q, radii, error = run.trace_nominal_features(model)
        self.assertIsNone(error)
        self.assertGreater(q.imag, 0)
        self.assertTrue((radii > 0).all())
