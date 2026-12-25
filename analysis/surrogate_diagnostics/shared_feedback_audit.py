"""Evaluate saved base/final checkpoints on both runs' saved feedback cohorts.

No retraining or optical power solve is performed. Own-final cohort results
measure replay fit; cross-run results remain adaptively selected geometries.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from .compare_runs import _flat_summary, _objective, _read_run, _write_evaluation
from .dataset import DIRECTIONS, fingerprints, load_groups, repo_path, write_csv, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=int, required=True)
    parser.add_argument("--reference-run", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sign-threshold", type=float, default=0.1)
    args = parser.parse_args()
    if args.run < 1 or args.reference_run < 1 or args.run == args.reference_run:
        raise ValueError("Choose distinct positive run numbers.")
    if not np.isfinite(args.sign_threshold) or args.sign_threshold < 0:
        raise ValueError("Sign threshold must be finite and nonnegative.")
    torch.set_num_threads(1)
    runs = [_read_run(number) for number in (args.reference_run, args.run)]
    output = repo_path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    summary, metrics, source_paths = [], {}, [Path(__file__).resolve()]
    for cohort in runs:
        count = len(cohort["result"]["data"])
        selection = {"rounds": list(range(1, count + 1))}
        config = {"data_dir": str(cohort["root"]),
                  "detector": cohort["metadata"]["settings"]["objective"]["detector"],
                  "splits": {"feedback": selection}}
        groups = load_groups(config, selection)
        if len(groups) != count:
            raise ValueError("Expected one saved group per feedback round.")
        deltas = {f"round:{number}:0": tuple(record["delta"])
                  for number, record in enumerate(cohort["result"]["evaluations_finesse"], 1)}
        for group, record in zip(groups, cohort["result"]["evaluations_finesse"]):
            if not np.allclose(group.y.double().expm1().flatten().numpy(),
                               [record["powers"][key] for key in DIRECTIONS],
                               rtol=1e-10, atol=1e-8):
                raise ValueError("Saved feedback labels disagree with original powers.")
        source_paths.extend([cohort["metadata_path"], cohort["result_path"]])
        source_paths.extend(group.source for group in groups)
        for run in runs:
            last = len(run["result"]["data"])
            paths = (("base", run["metadata"]["files"]["base_checkpoint"]),
                     (f"round{last}", run["metadata"]["files"]["finetune_checkpoint_template"].format(last)))
            for stage, checkpoint in paths:
                checkpoint = repo_path(checkpoint)
                label = f"run{run['number']}_{stage}_on_run{cohort['number']}_feedback"
                replay = run["number"] == cohort["number"] and stage != "base"
                exposure = ("Own feedback labels were replayed during training; measures fit."
                            if replay else "These feedback labels were not used to update this checkpoint.")
                note = ("Models evaluated on identical saved cohort geometries. " + exposure
                        + " Each cohort was adaptively selected; cross-run accuracy is not an independent test.")
                evaluated, _ = _write_evaluation(
                    output, label, run, checkpoint, {"feedback": groups}, config,
                    args.sign_threshold, _objective(cohort), {"feedback": note},
                    {"feedback": exposure}, deltas)
                metrics[label] = evaluated["feedback"]
                summary.append({"feedback_cohort_run": cohort["number"],
                                "own_feedback_replay": replay,
                                **_flat_summary("both_saved_feedback_cohorts", run["number"],
                                                stage, "feedback", metrics[label], note)})
                source_paths.append(checkpoint)
    write_csv(output / "shared_feedback_cohorts.csv", summary)
    write_json(output / "shared_feedback_cohorts.json", {
        "target_run": args.run, "reference_run": args.reference_run,
        "sign_threshold_w": args.sign_threshold, "metrics": metrics,
        "source_sha256": fingerprints(source_paths),
        "notes": ["No model training or optical power solve was performed.",
                  "Saved exact ROC steps define both cohort objective costs.",
                  "Own final checkpoints have seen their own feedback labels; those rows measure replay fit.",
                  "Both cohorts were adaptively selected and are not independent random test sets."],
    })
    print(output / "shared_feedback_cohorts.csv")


if __name__ == "__main__":
    main()
