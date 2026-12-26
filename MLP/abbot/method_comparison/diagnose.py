"""Compare final surrogate predictions on the same near-minimum notebook cells."""

import json

import numpy as np
import torch

import run
from MLP.abbot.method_comparison import compare, report


def main():
    x, y, surface = report.reference_map()
    near = surface <= 1.01 * np.nanmin(surface)
    i, j = np.nonzero(near)
    query = np.column_stack((x[i], y[j]))
    truth = surface[near]
    rows = {}
    for name in ("greedy", "ensemble", "info"):
        folder = compare.ROOT / name
        device = torch.device(json.loads((folder / "config.json").read_text())["device"])
        if device.type == "cuda":
            torch.cuda.set_device(device)
        history = compare.read_rows(compare.GREEDY if name == "greedy" else folder)
        assert len(history) == compare.BUDGET
        points, labels = compare.data(history)
        score, _ = run.make_objective(labels[0], compare.WEIGHT, .5)
        rec = json.loads((folder / "summary.json").read_text())["extra_recommendation"]
        all_points = np.vstack([query, [rec["itm_roc_m"], rec["etm_roc_m"]]])
        if name == "greedy":
            predict, _ = run.fit(points, labels, compare.baseline_config()["delta_scale_w"], device, compare.BUDGET - compare.N_INIT)
            outputs = predict(all_points)[None]
        else:
            _, predict = compare.ensemble(points, labels, device)
            outputs = predict(all_points)
        predicted = score(all_points, outputs.mean(0))["cost"]
        np.testing.assert_allclose(predicted[-1], rec["predicted_cost"], rtol=1e-4)
        costs = np.array([score(query, sample[:-1])["cost"] for sample in outputs])
        rows[name] = dict(cells=len(query), median_error=float(np.median(abs(predicted[:-1]/truth-1))*100),
                          reference_prediction=float(predicted[truth.argmin()]),
                          median_spread=float(np.median(costs.std(0))) if len(costs)>1 else None)
        print(name, rows[name], flush=True)
    run.write_json(compare.ROOT / "near_minimum.json", rows)


if __name__ == "__main__":
    main()

