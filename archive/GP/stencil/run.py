"""Run an independent five-output GP experiment; full Finesse runs are explicit.

Usage: /home/xuesi.ma/.conda/envs/ligoopt/bin/python -m archive.GP.stencil.run
Preparation and --base-only never call a Finesse power simulation.
"""

import os

# Set defaults before NumPy/SciPy load; explicit user settings retain priority.
for _thread_setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_thread_setting, "1")

import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pickle
import platform
import tempfile

import numpy as np
import scipy

from .acquisition import StencilExpectedImprovement
from .checkpoint import load_checkpoint, save_checkpoint
from .data import concatenate_data, load_feedback, prepare_initial_data
from .evaluation import evaluate_model
from .model import resolve_device, validate_config
from .predictor import GPStencilPredictor, full_costs
from .training import fit_model
from utils.cavity_stability import stable_stencil_mask
from utils.detectors import POWER_DETECTOR
from utils.progress import progress_bar, write


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = Path(__file__).with_name("configs") / "run1.json"


def json_safe(value):
    """JSON uses null for undefined/infinite diagnostics; never a finite penalty."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(json_safe(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.",
                                     delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate_run_config(config):
    config = deepcopy(config)
    allowed = {"version", "run_name", "sources", "expected_sha256", "input_bounds", "gp",
               "acquisition", "pso", "seeds", "total_rounds", "physics", "paths", "notes", "runtime"}
    if set(config) - allowed:
        raise ValueError(f"Unknown run configuration keys: {sorted(set(config) - allowed)}")
    if config.get("version") != 1:
        raise ValueError("Expected GP run configuration version 1.")
    if not isinstance(config.get("run_name"), str) or not config["run_name"]:
        raise ValueError("A nonempty GP run name is required.")
    bounds = np.asarray(config.get("input_bounds"), dtype=float)
    if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError("Input bounds must contain increasing ITM/ETM pairs.")
    validate_config(config.get("gp"))
    runtime = config.get("runtime", {"device": "auto"})
    if not isinstance(runtime, dict) or set(runtime) != {"device"}:
        raise ValueError("Runtime settings must contain only a device selection.")
    if not isinstance(runtime["device"], str) or not runtime["device"]:
        raise ValueError("Runtime device must be 'auto', 'cpu', or 'cuda:N'.")
    rounds = config.get("total_rounds")
    if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 0:
        raise ValueError("total_rounds must be a nonnegative integer.")
    seeds = config.get("seeds", {})
    if set(seeds) != {"fit", "pso", "mc"}:
        raise ValueError("Separate fit, PSO, and Monte Carlo seeds are required.")
    for name, seed in seeds.items():
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**32 - 1 - rounds:
            raise ValueError(f"Invalid {name} seed or round seed overflow.")
    physics = config.get("physics", {})
    if (physics.get("detector") != POWER_DETECTOR or physics.get("stability_policy") != "all_five"
            or physics.get("cost_mode") != "full" or physics.get("perturbation_fraction") != .0033
            or physics.get("cavity_length_m") != 3994.47
            or physics.get("power_weight") != .5 or physics.get("perturbation_weight") != .5):
        raise ValueError("Run1 must use the fixed run4 detector, all-five geometry, perturbation, and full cost.")
    acquisition = config.get("acquisition", {})
    if set(acquisition) != {"method", "samples", "min_separation_m", "fallback_grid_n"}:
        raise ValueError("Unexpected or missing acquisition settings.")
    if acquisition["method"] != "mc_expected_improvement":
        raise ValueError("Only mc_expected_improvement is supported.")
    samples = acquisition["samples"]
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 2 or samples & (samples - 1):
        raise ValueError("Acquisition sample count must be a power of two.")
    if not np.isfinite(acquisition["min_separation_m"]) or acquisition["min_separation_m"] < 0:
        raise ValueError("Invalid acquisition separation.")
    if (isinstance(acquisition["fallback_grid_n"], bool)
            or not isinstance(acquisition["fallback_grid_n"], int) or acquisition["fallback_grid_n"] < 2):
        raise ValueError("Fallback grid size must be an integer >=2.")
    pso = config.get("pso", {})
    if set(pso) != {"pop", "max_iter", "w", "c1", "c2"}:
        raise ValueError("Unexpected or missing PSO settings.")
    for name in ("pop", "max_iter"):
        if isinstance(pso[name], bool) or not isinstance(pso[name], int) or pso[name] < 1:
            raise ValueError(f"Invalid PSO {name}.")
    if not all(np.isfinite(pso[name]) and pso[name] >= 0 for name in ("w", "c1", "c2")):
        raise ValueError("Invalid PSO coefficients.")
    if set(config.get("paths", {})) != {"data_dir", "models_dir", "output_dir", "grid"}:
        raise ValueError("Expected separate data, model, output, and diagnostic-grid paths.")
    return config


def run_paths(config, root=REPO_ROOT):
    paths = {key: (root / value).resolve() for key, value in config["paths"].items()}
    output_paths = [paths[key] for key in ("data_dir", "models_dir", "output_dir")]
    for key in ("data_dir", "models_dir"):
        expected = (root / "archive/GP/stencil" / ("data" if key == "data_dir" else "models")).resolve()
        if not paths[key].is_relative_to(expected):
            raise ValueError(f"GP {key} must be under {expected}.")
    for i, path in enumerate(output_paths):
        if not path.is_relative_to(root.resolve()) or path == root.resolve():
            raise ValueError("GP artifacts must stay inside this repository.")
        if any(path == other or path.is_relative_to(other) or other.is_relative_to(path)
               for other in output_paths[i + 1:]):
            raise ValueError("GP data, model and report directories must be separate.")
    return paths


@contextmanager
def seeded_numpy(seed):
    previous = np.random.get_state()
    try:
        np.random.seed(seed)
        yield
    finally:
        np.random.set_state(previous)


def select_candidate(model, training, attempted, incumbent, config, round_number, *, validation_inputs=None):
    from .pso import load_pso_class

    SteppablePSO = load_pso_class()

    physics = config["physics"]
    predictor = GPStencilPredictor(model, fraction=physics["perturbation_fraction"],
                                  length_m=physics["cavity_length_m"])
    excluded = [training.x, np.asarray(attempted).reshape(-1, 2)]
    if validation_inputs is not None:
        excluded.append(np.asarray(validation_inputs).reshape(-1, 2))
    acquisition = StencilExpectedImprovement(
        predictor, incumbent["cost"], seed=config["seeds"]["mc"] + round_number,
        samples=config["acquisition"]["samples"],
        excluded_inputs=np.vstack(excluded),
        min_separation_m=config["acquisition"]["min_separation_m"])
    bounds = np.asarray(config["input_bounds"])
    pso_seed = config["seeds"]["pso"] + round_number
    with seeded_numpy(pso_seed):
        pso = SteppablePSO(func=acquisition, n_dim=2, lb=bounds[:, 0], ub=bounds[:, 1],
                           **config["pso"], verbose=False)
        pso.update_pbest()
        pso.update_gbest()
        for _ in progress_bar(range(config["pso"]["max_iter"]), desc=f"GP PSO round {round_number}", leave=False):
            pso.step()
    value = float(np.asarray(pso.gbest_y).item())
    if not np.isfinite(value) or value == 0:
        params, record = acquisition.fallback(bounds, config["acquisition"]["fallback_grid_n"])
    else:
        params = pso.gbest_x.copy()
        record = acquisition.selected_record(params)
        if record["acquisition_score"] != value:
            raise RuntimeError("PSO acquisition winner does not match the captured score.")
        record["selection_rule"] = "mc_expected_improvement"
    record.update(round=round_number, pso_seed=pso_seed,
                  fit_seed=config["seeds"]["fit"] + round_number,
                  scored_candidate_count=len(acquisition.records))
    return params, record


def _feedback_record(path, params, config):
    """Recover the physical record from a complete saved H5, without simulation."""
    from MLP.stencil.data import StencilDataset
    from utils.power_results import reconstruct_cost

    data = StencilDataset(path, detector=config["physics"]["detector"])
    if len(data) != 1 or int(data.group_sizes[0]) != 5 or not np.array_equal(data.x[0].numpy(), params):
        raise RuntimeError("Feedback is incomplete or belongs to another proposed geometry.")
    values = data.row_powers[0].numpy()
    record = {"params": np.asarray(params).tolist(),
              "powers": dict(zip(("nominal", "ITM_plus", "ITM_minus", "ETM_plus", "ETM_minus"), values.tolist())),
              "delta": (np.abs(params) * .0033).tolist(), "pd_name": config["physics"]["detector"],
              "model_path": None, "evaluation_mode": "perturbed", "cost_mode": "full",
              "power_weight": .5, "perturbation_weight": .5}
    record["cost"] = reconstruct_cost(record)
    return record


def _validate_physical_record(record, path, params, config):
    recovered = _feedback_record(path, params, config)
    if json_safe(record) != json_safe(recovered):
        raise ValueError("Saved physical record disagrees with its Finesse H5 powers, geometry, or cost.")
    return recovered


def evaluate_finesse(params, path, config):
    """One actual fixed-q stencil. Existing/partial files are never appended."""
    import PSOoptimizer
    import perturbation
    from utils import calc
    from utils.finesse_base import base_kat
    from utils.power_results import PowerEvaluationRecorder

    physics = config["physics"]
    if (PSOoptimizer.EVALUATION_MODE != "perturbed" or calc.COST_MODE != "full"
            or calc.FULL_POWER_WEIGHT != physics["power_weight"]
            or calc.FULL_PERTURBATION_WEIGHT != physics["perturbation_weight"]
            or perturbation.roc_perturbation_percent != physics["perturbation_fraction"]):
        raise ValueError("Current Finesse objective settings differ from the saved GP configuration.")
    if not stable_stencil_mask(np.asarray(params).reshape(1, 2), .0033, 3994.47)[0]:
        raise ValueError("Selected stencil fails the all-five geometry guard.")
    if Path(path).exists():
        raise FileExistsError(f"Refusing to append to existing Finesse feedback: {path}")
    recorder = PowerEvaluationRecorder()
    objective = PSOoptimizer.main_wrapper_PSO(
        base_kat, physics["detector"], model_path=None, finetune_data_path=path,
        evaluation_recorder=recorder, stability_policy="all_five", cavity_length_m=3994.47)
    previous_csv = calc.FULL_COST_CSV
    try:
        calc.FULL_COST_CSV = Path(path).parent / "full_cost_records.csv"
        cost = objective(np.asarray(params))
    finally:
        calc.FULL_COST_CSV = previous_csv
    record = recorder.verified_record(np.asarray(params), cost)
    _validate_physical_record(record, path, params, config)
    return record


def _incumbent(training):
    costs = full_costs(training.powers, training.steps)
    if not np.isfinite(costs).any():
        raise ValueError("No finite initial training incumbent is available.")
    index = int(np.argmin(costs))
    return {"params": training.x[index].tolist(), "cost": float(costs[index]),
            "powers": training.powers[index].tolist(), "source": "initial_training",
            "design_id": training.ids[index], "round": 0}


def _checkpoint_metadata(config, manifest, digest, round_number, source_hash=None):
    return {"run_name": config["run_name"], "config_sha256": digest, "round": round_number,
            "physics": config["physics"], "initial_manifest_sha256": config_hash(manifest),
            "previous_checkpoint_sha256": source_hash,
            "fit_policy": "all_accumulated_successful_training_stencils; frozen_initial_target_stats",
            "validation_is_conditioning_data": False}


def execution_metadata(model, requested_device):
    import torch

    metadata = {"python": platform.python_version(), "numpy": np.__version__,
                "scipy": scipy.__version__, **model.backend_metadata,
                "requested_device": str(requested_device), "cuda_build": torch.version.cuda,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "cuda_device_name": None}
    if model.device.type == "cuda":
        metadata["cuda_device_name"] = torch.cuda.get_device_name(model.device)
    return metadata


def execute(config, *, prepare_only=False, base_only=False, resume=False,
            repo_root=REPO_ROOT, oracle=None, make_reports=True, device=None):
    """Prepare/run the experiment. oracle injection supports simulation-free tests."""
    config = validate_run_config(config)
    paths, digest = run_paths(config, repo_root), config_hash(config)
    data_dir, model_dir = paths["data_dir"], paths["models_dir"]
    config_path = data_dir / "run_config.json"
    if config_path.exists():
        if config_hash(json.loads(config_path.read_text())) != digest:
            raise ValueError("Existing run configuration differs; choose a new GP run directory.")
    else:
        for key in ("data_dir", "models_dir", "output_dir"):
            if paths[key].exists() and any(paths[key].iterdir()):
                raise FileExistsError(f"Refusing an existing nonempty GP run directory: {paths[key]}")
    base_path = model_dir / "base_gp.npz"
    if not resume and (base_path.exists() or (data_dir / "rounds").exists()):
        raise FileExistsError("This GP run has started. Use --resume or configure a new run.")
    training, validation, manifest = prepare_initial_data(config, repo_root=repo_root)
    if not config_path.exists():
        from .data import save_prepared_data
        data_dir.mkdir(parents=True, exist_ok=True)
        save_prepared_data(data_dir, training, validation, manifest)
        atomic_json(config_path, config)
    else:
        if json.loads((data_dir / "manifest.json").read_text()) != json_safe(manifest):
            raise ValueError("Prepared initial data provenance changed.")
    write(f"{config['run_name']}: {len(training)} training and {len(validation)} validation designs.")
    if prepare_only:
        return {"prepared": True, "training_designs": len(training), "validation_designs": len(validation)}
    requested_device = config.get("runtime", {}).get("device", "auto") if device is None else device
    selected_device = resolve_device(requested_device)
    write(f"GPyTorch float64 exact GPs on {selected_device}; automatic selection uses logical CUDA 0 when available.")
    model_dir.mkdir(parents=True, exist_ok=True)
    if base_path.exists():
        model, metadata = load_checkpoint(base_path, device=selected_device)
        if metadata.get("config_sha256") != digest or metadata.get("round") != 0:
            raise ValueError("Base GP checkpoint does not match this experiment.")
        if not (np.array_equal(model.X, training.x) and np.array_equal(model.Y, training.targets)
                and np.array_equal(model.mask, training.mask)):
            raise ValueError("Base checkpoint conditioning observations differ from the initial cohort.")
    else:
        write("Fitting five base GPs to the initial training labels...")
        model, summary = fit_model(training.x, training.targets, training.mask,
                                   input_bounds=config["input_bounds"], config=config.get("gp"),
                                   seed=config["seeds"]["fit"], device=selected_device)
        metadata = _checkpoint_metadata(config, manifest, digest, 0)
        metadata["runtime"] = execution_metadata(model, requested_device)
        save_checkpoint(base_path, model, metadata)
        atomic_json(model_dir / "base_fit.json", summary)
    atomic_json(data_dir / "runtime.json", execution_metadata(model, requested_device))
    atomic_json(data_dir / "base_validation.json", evaluate_model(model, validation))
    if make_reports and not (paths["output_dir"] / "base" / "summary.json").exists():
        from .report import write_report
        write_report(model, training, validation, paths["output_dir"] / "base",
                     grid_path=paths["grid"] if paths["grid"].is_file() else None)
    if base_only:
        return {"base_checkpoint": str(base_path), "validation": evaluate_model(model, validation)}

    incumbent, best_online, attempted, rounds = _incumbent(training), None, [], []
    previous_path = base_path
    oracle = evaluate_finesse if oracle is None else oracle
    for number in progress_bar(range(1, config["total_rounds"] + 1), desc="GP feedback rounds"):
        prefix = data_dir / "rounds" / f"round{number}"
        proposal_path, evaluation_path = Path(f"{prefix}_proposal.json"), Path(f"{prefix}_evaluation.json")
        completed_path, checkpoint_path = Path(f"{prefix}.json"), model_dir / f"round{number}_gp.npz"
        feedback_path, pending_path = data_dir / f"round{number}.h5", data_dir / f"round{number}.pending.h5"
        if proposal_path.exists():
            proposal = json.loads(proposal_path.read_text())
            if proposal.get("source_checkpoint_sha256") != file_hash(previous_path):
                raise ValueError("Saved GP proposal does not match the previous checkpoint.")
            params = np.asarray(proposal["params"], dtype=float)
        else:
            if any(path.exists() for path in (feedback_path, pending_path, evaluation_path, completed_path, checkpoint_path)):
                raise RuntimeError("Orphan GP round artifacts exist without a proposal; refusing to replay.")
            params, proposal = select_candidate(model, training, attempted, incumbent, config, number,
                                                validation_inputs=validation.x)
            proposal["source_checkpoint_sha256"] = file_hash(previous_path)
            atomic_json(proposal_path, proposal)
        if completed_path.exists():
            record = json.loads(completed_path.read_text())
            if record.get("round") != number or record.get("proposal") != json_safe(proposal):
                raise ValueError("Completed GP round does not match its saved proposal.")
            if not checkpoint_path.is_file() or record["checkpoint_sha256"] != file_hash(checkpoint_path):
                raise ValueError("Completed GP round checkpoint is missing or changed.")
            if not feedback_path.is_file() or record["feedback_sha256"] != file_hash(feedback_path):
                raise ValueError("Completed Finesse feedback is missing or changed.")
            feedback, _ = load_feedback(feedback_path)
            _validate_physical_record(record["physical_record"], feedback_path, params, config)
            if record.get("accepted_for_training") != bool(len(feedback)):
                raise ValueError("Completed GP round label acceptance disagrees with saved Finesse feedback.")
            if len(feedback):
                training = concatenate_data((training, feedback))
            model, saved_metadata = load_checkpoint(checkpoint_path, device=selected_device)
            if saved_metadata.get("config_sha256") != digest or saved_metadata.get("round") != number:
                raise ValueError("Completed GP checkpoint contract changed.")
            expected = training.targets
            if not (np.array_equal(model.X, training.x) and np.array_equal(model.mask, training.mask)
                    and np.array_equal(model.Y, expected, equal_nan=True)):
                raise ValueError("Round GP conditioning observations disagree with saved feedback.")
        else:
            write(f"GP round {number}: {proposal['selection_rule']}; ROCs {params.tolist()}; acquisition {proposal['acquisition_score']:.6g}")
            if not evaluation_path.exists():
                if feedback_path.exists() or pending_path.exists():
                    recovery_path = feedback_path if feedback_path.exists() else pending_path
                    try:
                        physical_record = _feedback_record(recovery_path, params, config)
                    except Exception as exc:
                        raise RuntimeError(
                            f"Interrupted feedback is incomplete at {recovery_path}. Preserved without appending; "
                            "inspect this attempt before retrying the run.") from exc
                else:
                    physical_record = oracle(params, pending_path, config)
                # Validate complete feedback before committing it; failed solves
                # are recorded but never turned into response training labels.
                if not feedback_path.exists():
                    _feedback_record(pending_path, params, config)
                    pending_path.rename(feedback_path)
                _validate_physical_record(physical_record, feedback_path, params, config)
                atomic_json(evaluation_path, {"physical_record": physical_record,
                                             "feedback_sha256": file_hash(feedback_path)})
            evaluation = json.loads(evaluation_path.read_text())
            if evaluation["feedback_sha256"] != file_hash(feedback_path):
                raise ValueError("Saved Finesse evaluation file changed.")
            _validate_physical_record(evaluation["physical_record"], feedback_path, params, config)
            feedback, feedback_manifest = load_feedback(feedback_path)
            accepted = bool(len(feedback))
            if accepted:
                training = concatenate_data((training, feedback))
            if checkpoint_path.exists():
                model, saved_metadata = load_checkpoint(checkpoint_path, device=selected_device)
                if (saved_metadata.get("config_sha256") != digest or saved_metadata.get("round") != number
                        or not np.array_equal(model.X, training.x)
                        or not np.array_equal(model.Y, training.targets, equal_nan=True)
                        or not np.array_equal(model.mask, training.mask)):
                    raise ValueError("Pending checkpoint does not match completed feedback.")
            else:
                if accepted:
                    model, summary = fit_model(training.x, training.targets, training.mask, model=model,
                                               config=config.get("gp"), input_bounds=config["input_bounds"],
                                               seed=config["seeds"]["fit"] + number, device=selected_device)
                    atomic_json(model_dir / f"round{number}_fit.json", summary)
                metadata = _checkpoint_metadata(config, manifest, digest, number, file_hash(previous_path))
                metadata["runtime"] = execution_metadata(model, requested_device)
                save_checkpoint(checkpoint_path, model, metadata)
            record = {"round": number, "proposal": proposal, "physical_record": evaluation["physical_record"],
                      "accepted_for_training": accepted, "feedback": feedback_manifest,
                      "training_designs": len(training), "feedback_sha256": file_hash(feedback_path),
                      "checkpoint_sha256": file_hash(checkpoint_path),
                      "validation": evaluate_model(model, validation)}
        attempted.append(params.tolist())
        physical_cost = record["physical_record"]["cost"]
        if record["accepted_for_training"] and physical_cost is not None and np.isfinite(physical_cost):
            candidate = {"params": params.tolist(), "cost": float(physical_cost),
                         "powers": record["physical_record"]["powers"], "source": "online", "round": number}
            if best_online is None or candidate["cost"] < best_online["cost"]:
                best_online = candidate
            if candidate["cost"] < incumbent["cost"]:
                incumbent = candidate
        record["best_verified"] = deepcopy(incumbent)
        record["best_online"] = deepcopy(best_online)
        atomic_json(completed_path, record)
        rounds.append(record)
        previous_path = checkpoint_path
        atomic_json(data_dir / "state.json", {"completed_round": number, "config_sha256": digest,
                                              "best_verified": incumbent, "best_online": best_online})
        write(f"GP round {number}: Finesse cost {physical_cost}; usable labels {record['accepted_for_training']}; best verified {incumbent['cost']:.8g}")

    result = {"schema_version": 1, "surrogate_type": "GP", "surrogate_variant": "stencil",
              "run_name": config["run_name"], "config_sha256": digest,
              "runtime": execution_metadata(model, requested_device),
              "rounds": rounds, "best_verified": incumbent, "best_online": best_online,
              "final_checkpoint": str(previous_path), "physics": config["physics"]}
    atomic_json(data_dir / "final_result.json", result)
    with tempfile.NamedTemporaryFile(dir=data_dir, prefix=".final_result.", delete=False) as stream:
        temporary = Path(stream.name)
        pickle.dump(json_safe(result), stream)
    os.replace(temporary, data_dir / "final_result.pkl")
    if make_reports and not (paths["output_dir"] / "final" / "summary.json").exists():
        from .report import write_report
        write_report(model, training, validation, paths["output_dir"] / "final",
                     grid_path=paths["grid"] if paths["grid"].is_file() else None)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--device", default=None,
                        help="Override configured device: auto, cpu, cuda or cuda:N. Auto uses CUDA 0 if available; it does not search for an idle GPU.")
    parser.add_argument("--prepare-only", action="store_true", help="Validate and prepare labels; no GP fit or Finesse.")
    parser.add_argument("--base-only", action="store_true", help="Fit/evaluate initial GPs; no online Finesse.")
    parser.add_argument("--resume", action="store_true", help="Continue this exact saved experiment without replaying evaluations.")
    parser.add_argument("--no-reports", action="store_true", help="Skip plotting; numeric validation is still saved.")
    args = parser.parse_args(argv)
    if args.prepare_only and args.base_only:
        parser.error("Choose either --prepare-only or --base-only.")
    config = json.loads(args.config.read_text())
    result = execute(config, prepare_only=args.prepare_only, base_only=args.base_only,
                     resume=args.resume, make_reports=not args.no_reports, device=args.device)
    write(f"GP experiment ready: {result.get('run_name', config['run_name'])}")
    return result


if __name__ == "__main__":
    main()
