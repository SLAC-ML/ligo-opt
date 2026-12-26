"""Report contracts: no fitting, preserved sources, truthful plug-in labels."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from archive.GP.stencil.data import StencilData, decode_targets
from archive.GP.stencil.model import GPStencilModel
from archive.GP.stencil.report import write_report
from utils.cavity_stability import stable_stencil_mask


class GPReportTests(unittest.TestCase):
    def setUp(self):
        x = np.array([[-2700., 2600.], [-2800., 2600.], [-2700., 2700.],
                      [-2800., 2700.], [-2750., 2650.]])
        target = np.column_stack((np.full(5, np.log1p(200.)), np.zeros((5, 4))))
        powers = decode_targets(target)
        self.data = StencilData(x, target, np.ones((5, 5), dtype=bool), powers,
                                np.abs(x) * .0033, tuple(f"d{i}" for i in range(5)))
        self.model = GPStencilModel(config={"n_restarts": 0, "maxiter": 2}, device="cpu")
        self.model.fit(x, target, refit=False)

    def test_report_uses_existing_predictions_without_fitting(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "report"
            original_mean = self.model.target_mean.copy()
            with patch.object(self.model, "fit", side_effect=AssertionError("Report must not fit")):
                summary = write_report(self.model, self.data, self.data, destination)
            self.assertEqual(summary["prediction_kind"], "decoded_raw_target_posterior_mean_plugin")
            self.assertEqual(summary["validation"]["design_count"], 5)
            self.assertEqual(summary["grid"]["design_count"], 2500)
            self.assertIsNone(summary["grid"]["benchmark"])
            np.testing.assert_array_equal(self.model.target_mean, original_mean)
            self.assertTrue((destination / "figures" / "target_uncertainty_maps.png").exists())
            document = (destination / "report.html").read_text()
            self.assertIn("not posterior expected", document)
            self.assertIn("data:image/png;base64,", document)
            saved = json.loads((destination / "summary.json").read_text())
            self.assertEqual(saved["prediction_kind"], summary["prediction_kind"])
            with self.assertRaises(FileExistsError):
                write_report(self.model, self.data, self.data, destination)

    def test_optional_cached_grid_is_read_only_development_benchmark(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "grid.npz"
            itm, etm = np.array([-2800., -2700.]), np.array([2600., 2700.])
            ix, ey = np.meshgrid(itm, etm, indexing="ij")
            mask = stable_stencil_mask(np.column_stack((ix.ravel(), ey.ravel()))).reshape(2, 2)
            np.savez(source, ITM_ROC_List=itm, ETM_ROC_List=etm,
                     cached_finesse_cost_grid=np.full((2, 2), .0025), all_five_stable_grid=mask)
            original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
            summary = write_report(self.model, self.data, self.data, Path(temporary) / "report", grid_path=source)
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), original_hash)
            self.assertEqual(summary["grid"]["benchmark"]["benchmark_role"], "previously_examined_development_grid")
            self.assertEqual(summary["grid"]["shape"]["eligible_design_count"], 4)

    def test_interrupted_plotting_does_not_publish_partial_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "report"
            with patch("archive.GP.stencil.report._plots", side_effect=RuntimeError("Interrupted plotting")):
                with self.assertRaisesRegex(RuntimeError, "Interrupted plotting"):
                    write_report(self.model, self.data, self.data, destination)
            self.assertFalse(destination.exists())
            self.assertEqual(list(Path(temporary).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
