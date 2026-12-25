"""Read-only audit of stencil run4 replenishment and its reserved test cohort.

Original split/normalization/scale/update controls stay separate from the new
training-only labels. No fitting, PSO, optical power solves or production writes.
"""

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch

from MLP.stencil.checkpoint import load_checkpoint
from MLP.stencil.features import BEAM_MODE, build_feature_batch, cohort_features
from MLP.stencil.data import initial_delta_scale
from MLP.stencil.evaluation import summarize_predictions
from MLP.stencil.predictor import StencilPowerPredictor
from MLP.stencil.replenishment import validate_generated_dataset, validate_manifest
from utils.training_groups import split_design_indices
from . import stencil_checkpoint_audit as reference
from . import stencil_scaling_checkpoint_audit as scaling
from . import stencil_stability_checkpoint_audit as stable
from .dataset import repo_path, write_csv, write_json

VARIANTS = ("stencil1", "stencil2", "stencil3", "stencil4")
CONTRACT_KEYS = stable.CONTRACT_KEYS
group_stability = stable.group_stability


def supplemental_checks(current, base, supplemental, path, manifest_path):
    """Independently verify the immutable training-only extension contract."""
    return {
        "supplemental_training_path_matches": Path(current["supplemental_training_data"]).resolve() == path.resolve(),
        "supplemental_training_hash_matches": current["supplemental_training_sha256"] == reference.sha256(path),
        "supplemental_manifest_path_matches": Path(current["supplemental_manifest_path"]).resolve() == manifest_path.resolve(),
        "supplemental_manifest_hash_matches": current["supplemental_manifest_sha256"] == reference.sha256(manifest_path),
        "supplemental_group_count_matches": current["supplemental_training_group_count"] == len(supplemental) == 17,
        "supplemental_row_count_matches": current["supplemental_training_row_count"] == len(supplemental) * 5 == 85,
        "supplemental_rocs_match": np.array_equal(np.asarray(current["supplemental_training_nominal_rocs"]), np.stack([g.features[0,:2] for g in supplemental])),
        "supplemental_membership_frozen": all(current[key] == base[key] for key in (
            "supplemental_training_data", "supplemental_training_sha256", "supplemental_training_group_count",
            "supplemental_training_row_count", "supplemental_training_group_ids", "supplemental_training_nominal_rocs",
            "supplemental_manifest_path", "supplemental_manifest_sha256")),
        "supplemental_all_five_stable": bool(group_stability(supplemental).all()),
    }


def audit_replenished_checkpoints(metadata, groups, feedback, variant, supplemental):
    """Audit every saved model using its actual training/selection population."""
    base_path = repo_path(metadata["files"]["base_checkpoint"])
    base = torch.load(base_path, map_location="cpu", weights_only=True)
    base_meta = base["training_metadata"]
    original_train, original_validation = split_design_indices(500, seed=9302, group_size=5)
    train = [row // 5 for row in original_train[::5]]
    validation = [row // 5 for row in original_validation[::5]]
    stable = group_stability(groups)
    strict = True
    eligible_train = [index for index in train if stable[index] or not strict]
    eligible_validation = [index for index in validation if stable[index] or not strict]
    selected_groups = [groups[index] for index in eligible_validation]
    original_x = torch.tensor(np.stack([groups[i].features[0, :2] for i in train]), dtype=torch.float64)
    beam = base['model_config'].get('feature_mode') == BEAM_MODE
    if beam:
        training_groups = [groups[i] for i in eligible_train] + supplemental
        features = build_feature_batch(np.stack([g.features[0, :2] for g in training_groups]),
                                       feature_config=base_meta['feature_config'])
        if not features.valid.all():
            raise ValueError('Required training beam features are unavailable.')
        beam_x = torch.tensor(features.inputs[:, 2:], dtype=torch.float64)
        beam_std = beam_x.std(0, unbiased=False)
        beam_std = torch.where(beam_std > 0, beam_std, torch.ones_like(beam_std))
    original_delta = torch.tensor(np.stack([groups[i].deltas for i in train]), dtype=torch.float64)
    scale_rms = initial_delta_scale(original_delta, torch.ones_like(original_delta, dtype=torch.bool),
                                    floor_w=base_meta["loss_config"]["delta_scale_floor_w"])
    reference_path = repo_path("MLP/stencil/models/run2/base_500_stencil.pt")
    reference_payload = torch.load(reference_path, map_location="cpu", weights_only=True)
    reference_hash = reference.sha256(reference_path)
    data_hash = reference.sha256(repo_path(metadata["files"]["base_data"]))
    base_hash = reference.sha256(base_path)
    feedback_stability = group_stability(feedback)
    feedback_hashes = {str(i): reference.sha256(repo_path(metadata["files"]["round_data_template"].format(i)))
                       for i in range(1, 41)}
    records, histories, models, failures = [], [], {}, []
    for number in range(41):
        path = base_path if number == 0 else repo_path(metadata["files"]["finetune_checkpoint_template"].format(number))
        model, payload = load_checkpoint(path, device="cpu")
        current = payload["training_metadata"]
        expected_training_groups = len(eligible_train) + len(supplemental) + sum(feedback_stability[:number] if strict
                                                           else np.ones(number, dtype=bool))
        expected_reference_rows = 400 + 5 * number
        expected_updates = math.ceil(expected_reference_rows / 32)
        expected_params = copy.deepcopy(metadata["settings"]["training"]["base" if number == 0 else "finetune"])
        actual_params = copy.deepcopy(current["hyperparams"])
        # Legacy run1 predates the explicit multiplier parameter.
        expected_params.setdefault("delta_scale_multiplier", 1.0)
        actual_params.setdefault("delta_scale_multiplier", 1.0)
        components = scaling.selection_components(model, current, selected_groups)
        score = components["nominal_loss"] + current["loss_config"]["delta_weight"] * components["delta_loss"]
        minimum = current["selection_rule_minima"]["nominal_delta_loss"]
        checks = {
            "round_matches": current["current_round"] == number,
            "base_data_hash_matches": current["base_data_sha256"] == data_hash,
            "original_train_split_matches": current["train_indices"] == original_train,
            "original_validation_split_matches": current["validation_indices"] == original_validation,
            "original_group_splits_match": current["train_group_indices"] == train
                and current["validation_group_indices"] == validation,
            "split_seed_matches": current["split_seed"] == 9302,
            "training_rows_match_eligible_population": current["training_row_count"] == int(expected_training_groups * 5),
            "training_groups_match_eligible_population": current["training_group_count"] == int(expected_training_groups),
            "validation_rows_match_selection_population": current["validation_row_count"] == len(eligible_validation) * 5,
            "validation_groups_match_selection_population": current["validation_group_count"] == len(eligible_validation),
            "normalization_frozen_from_base": all(torch.equal(payload["state_dict"][key], base["state_dict"][key])
                                                   for key in ("input_mean", "input_scale")),
            "normalization_mean_matches_original_unfiltered_train": torch.allclose(model.input_mean[:2], original_x.mean(0), rtol=0, atol=1e-10),
            "normalization_scale_matches_original_unfiltered_train": torch.allclose(model.input_scale[:2], original_x.std(0, unbiased=False), rtol=0, atol=1e-10),
            "reference_scale_matches_original_unfiltered_train": math.isclose(current.get("delta_scale_reference_w", current["delta_scale_w"]), scale_rms, rel_tol=1e-12),
            "hyperparams_match_run_metadata": actual_params == expected_params,
            "model_contract_matches_base": all(payload[key] == base[key] for key in CONTRACT_KEYS),
            "loss_configuration_frozen": current["loss_config"] == base_meta["loss_config"],
            "selection_rule_matches": current["checkpoint_selection"] == "nominal_delta_loss",
            "saved_best_epoch_matches_minimum": current["best_epoch"] == minimum["epoch"],
            "saved_best_score_matches_minimum": current["best_selection_score"] == minimum["score"],
            "saved_weights_reconstruct_selection_score": math.isclose(score, current["best_selection_score"], rel_tol=0, abs_tol=1e-10),
            "saved_weights_reconstruct_nominal_component": math.isclose(components["nominal_loss"], current["best_validation_scores"]["validation_nominal_loss"], rel_tol=0, abs_tol=1e-10),
            "saved_weights_reconstruct_delta_component": math.isclose(components["delta_loss"], current["best_validation_scores"]["validation_delta_loss"], rel_tol=0, abs_tol=1e-10),
            "dtype_matches": all(tensor.dtype == torch.float64 for tensor in payload["state_dict"].values()),
            "optimizer_updates_per_epoch_match_reference_budget": current["optimizer_updates_per_epoch"] == expected_updates,
            "optimizer_update_count_matches_reference_budget": current["optimizer_update_count"] == expected_updates * current["hyperparams"]["n_epochs"],
            **scaling.scale_provenance_checks(current, base_meta, base_meta.get("delta_scale_multiplier", 1.0)),
        }
        if strict:
            checks.update({
                "strict_stability_policy_matches": current["stability_policy"] == "all_five" and current["cavity_length_m"] == 3994.47,
                "base_geometry_mask_matches": current["base_stability_mask"] == stable.tolist(),
                "eligible_training_indices_match": current["eligible_train_group_indices"] == eligible_train,
                "eligible_validation_indices_match": current["eligible_validation_group_indices"] == eligible_validation,
                "excluded_training_indices_match": current["excluded_train_group_indices"] == [i for i in train if not stable[i]],
                "excluded_validation_indices_match": current["excluded_validation_group_indices"] == [i for i in validation if not stable[i]],
                "reference_checkpoint_hash_matches": current["reference_checkpoint_sha256"] == reference_hash,
                "reference_checkpoint_path_matches": Path(current["reference_checkpoint"]).resolve() == reference_path.resolve(),
                "reference_normalization_copied_exactly": all(torch.equal(payload["state_dict"][key][:2], reference_payload["state_dict"][key])
                                                              for key in ("input_mean", "input_scale")),
                "reference_response_scale_copied_exactly": current["delta_scale_w"] == reference_payload["training_metadata"]["delta_scale_w"],
                "reference_training_row_count_matches": current["reference_training_row_count"] == expected_reference_rows,
                "reference_validation_row_count_matches": current["reference_validation_row_count"] == 100,
                "normalization_policy_matches": current["normalization_policy"] == "frozen_reference_checkpoint_original_unfiltered_training_split",
            })
        supplement_path = repo_path(metadata["files"]["supplemental_training_data"])
        manifest_path = repo_path(metadata["files"]["replenishment_manifest"])
        checks.update(supplemental_checks(current, base_meta, supplemental, supplement_path, manifest_path))
        if beam:
            checks.update({
                'beam_mean_matches_training_only': torch.allclose(model.input_mean[2:], beam_x.mean(0), rtol=0, atol=1e-12),
                'beam_scale_matches_training_only': torch.allclose(model.input_scale[2:], beam_std, rtol=0, atol=1e-12),
                'feature_contract_frozen': current['feature_config'] == base_meta['feature_config'],
                'feature_cache_count_matches': len(current['feature_cache_records']) == number + 1,
            })
            for cache in current['feature_cache_records'].values():
                path_cache = Path(cache['path'])
                sidecar = path_cache.with_suffix('.json')
                info = json.loads(sidecar.read_text())
                with np.load(path_cache, allow_pickle=False) as saved_cache:
                    geometry = saved_cache['rocs'].copy()
                _, actual_cache = cohort_features(geometry, info['design_ids'], info['roles'],
                    current['feature_config'], path=path_cache, source_hashes=info['source_sha256'])
                if actual_cache != cache:
                    raise ValueError(f'Changed feature cache: {path_cache}')
        if number:
            expected_previous = base_path.name if number == 1 else Path(metadata["files"]["finetune_checkpoint_template"].format(number - 1)).name
            checks.update({
                "base_checkpoint_hash_matches": current["base_checkpoint_sha256"] == base_hash,
                "previous_checkpoint_filename_matches": current["previous_checkpoint_filename"] == expected_previous,
                "replay_rounds_match": current["replay_rounds"] == list(range(1, number)),
                "newest_feedback_weight_matches": current["newest_round_weight"] == 100,
                "newest_feedback_group_count_matches": current["newest_round_group_count"] == 1 and current["newest_round_count"] == 5,
                "feedback_hashes_match": current["round_data_sha256"] == {str(i): feedback_hashes[str(i)] for i in range(1, number + 1)},
                "feedback_raw_counts_match": current["round_data_counts"] == {str(i): 5 for i in range(1, number + 1)},
            })
            if strict:
                checks.update({
                    "feedback_eligible_counts_match": current["round_eligible_data_counts"] == {str(i): 5 * int(feedback_stability[i - 1]) for i in range(1, number + 1)},
                    "feedback_eligible_group_counts_match": current["round_eligible_group_counts"] == {str(i): int(feedback_stability[i - 1]) for i in range(1, number + 1)},
                    "feedback_geometry_masks_match": all(current["round_stability_eligibility"][str(i)]["stability_mask"] == [bool(feedback_stability[i - 1])]
                                                         for i in range(1, number + 1)),
                })
        record = {"variant": variant, "round": number, "model_label": f"{variant}_round{number}",
                  "checkpoint": str(path), "checkpoint_sha256": reference.sha256(path),
                  "best_epoch": current["best_epoch"], "best_selection_score": current["best_selection_score"],
                  "recomputed_selection_score": score, "selection_score_residual": score - current["best_selection_score"],
                  "selected_nominal_loss": components["nominal_loss"], "selected_delta_loss": components["delta_loss"],
                  "selected_weighted_delta_loss": current["loss_config"]["delta_weight"] * components["delta_loss"],
                  "selected_delta_fraction": current["loss_config"]["delta_weight"] * components["delta_loss"] / score if score else None,
                  "selected_nominal_power_mae": current["best_power_metrics"]["nominal_power_mae"],
                  "selected_fixed_q_delta_mae": current["best_power_metrics"]["fixed_q_delta_mae"],
                  "training_rows": current["training_row_count"], "training_groups": current["training_group_count"],
                  "validation_groups": current["validation_group_count"], "reference_training_rows": expected_reference_rows,
                  "epochs": current["hyperparams"]["n_epochs"], "optimizer_updates_per_epoch": current["optimizer_updates_per_epoch"],
                  "optimizer_updates_planned": current["optimizer_update_count"],
                  "optimizer_updates_through_selected_epoch": expected_updates * current["best_epoch"],
                  "newest_weight": current.get("newest_round_weight", 1), "delta_scale_w": current["delta_scale_w"],
                  "delta_scale_reference_w": current.get("delta_scale_reference_w", scale_rms),
                  "delta_scale_multiplier": current.get("delta_scale_multiplier", 1.0),
                  "all_row_power_minimum_epoch": current["selection_rule_minima"]["all_row_power_loss"]["epoch"],
                  "selection_changes_epoch_vs_power": current["best_epoch"] != current["selection_rule_minima"]["all_row_power_loss"]["epoch"],
                  **checks}
        records.append(record)
        histories.extend({"variant": variant, "round": number, "model_label": f"{variant}_round{number}", **row} for row in current["history"])
        models[number] = model
        if not all(checks.values()):
            failures.append({"round": number, "failed": [key for key, value in checks.items() if not value]})
    controls = {"all_checks_pass": not failures, "failed_checks": failures,
                "train_group_indices": train, "validation_group_indices": validation,
                "eligible_train_group_indices": eligible_train, "eligible_validation_group_indices": eligible_validation,
                "delta_scale_reference_recomputed_w": scale_rms,
                "max_selection_score_absolute_residual": max(abs(row["selection_score_residual"]) for row in records),
                "optimizer_updates_planned_total": sum(row["optimizer_updates_planned"] for row in records),
                "base_training_groups": len(eligible_train) + len(supplemental),
                "original_eligible_base_training_groups": len(eligible_train), "validation_groups": len(eligible_validation),
                "final_training_groups": records[-1]["training_groups"],
                "feedback_all_five_stable_groups": int(feedback_stability.sum())}
    return records, histories, models, controls


def cohort_exposure(variant, stage, cohort):
    if cohort == 'reserved_test':
        return 'reserved_unseen_evaluation_never_fit_or_selected'
    if cohort == 'supplemental_training':
        return 'initial_supplemental_training_fit' if variant == 'stencil4' else 'supplemental_labels_not_trained_by_this_checkpoint'
    if 'validation' in cohort:
        if 'excluded' in cohort and variant in ('stencil3', 'stencil4'):
            return 'excluded_geometry_extrapolation'
        return 'checkpoint_selection_holdout'
    if stage == 'final' and cohort == f'{variant}_feedback':
        return 'own_feedback_replay_fit'
    if cohort.endswith('_feedback'):
        return 'adaptive_feedback_labels_not_trained_by_this_checkpoint'
    return 'initial_training_fit' if 'train' in cohort else 'mixed_initial_training_and_selection_holdout'


def evaluate_cohort(model, groups, variant, stage, cohort, policy, traced, flags):
    policy_variant = 'stencil3' if variant == 'stencil4' else variant
    row, group_rows, delta_rows = stable.evaluate_cohort(model, groups, policy_variant, stage, cohort, policy, traced, flags)
    exposure = cohort_exposure(variant, stage, cohort)
    for record in [row, *group_rows, *delta_rows]:
        record['model_label'] = f'{variant}_{stage}'
        record['exposure'] = exposure
    return row, group_rows, delta_rows


def compare_replenishment_controls(metadata):
    a = copy.deepcopy(metadata['stencil4']['settings'])
    b = copy.deepcopy(metadata['stencil3']['settings'])
    for item in (a, b):
        item.pop('stencil', None)
        item['experiment'].pop('run_number', None)
        item['experiment'].pop('notes', None)
        item['sampling'].pop('initial_data_reuse', None)
        item['training'].pop('finetune_weight', None)
        item['training'].pop('finetune_weight_mode', None)
        for role in ('base', 'finetune'):
            item['training'][role].pop('supplemental_training_data', None)
    bases = {variant: torch.load(repo_path(meta['files']['base_checkpoint']), map_location='cpu', weights_only=True)
             for variant, meta in metadata.items()}
    t3, t4 = [bases[v]['training_metadata'] for v in ('stencil3', 'stencil4')]
    checks = {
        'run4_run3_non_replenishment_settings_match': a == b,
        'initial_data_identical_all_runs': len({reference.sha256(repo_path(m['files']['base_data'])) for m in metadata.values()}) == 1,
        'initial_samples_identical_all_runs': len({reference.sha256(repo_path(m['files']['initial_samples'])) for m in metadata.values()}) == 1,
        'same_original_split_and_eligible_validation': all(t3[key] == t4[key] for key in (
            'train_indices', 'validation_indices', 'eligible_train_group_indices', 'eligible_validation_group_indices')),
        'all_model_contracts_match': all(all(payload[key] == bases['stencil3'][key] for key in CONTRACT_KEYS) for payload in bases.values()),
        'all_input_normalization_matches': all(all(torch.equal(payload['state_dict'][key], bases['stencil3']['state_dict'][key])
                                                   for key in ('input_mean', 'input_scale')) for payload in bases.values()),
        'run4_run3_effective_reference_scales_and_loss_match': all(t3[key] == t4[key] for key in (
            'delta_scale_w', 'delta_scale_reference_w', 'delta_scale_multiplier', 'loss_config')),
        'run4_explicit_feedback_weight_matches_previous_actual': metadata['stencil4']['settings']['training']['finetune_weight'] == 100,
    }
    return {'all_checks_pass': all(checks.values()), 'checks': checks,
            'interpretation': 'Training coverage/count changes; original stable validation, preprocessing and update budget stay fixed. Adaptive feedback paths can differ.',
            'software': {v: m['software'] for v, m in metadata.items()}}


def assert_unseen_rocs(reserved, fitted):
    test = np.stack([g.features[0, :2] for g in reserved])
    known = np.stack([g.features[0, :2] for g in fitted])
    if np.isclose(test[:, None, :], known[None, :, :], rtol=0, atol=1e-8).all(2).any():
        raise ValueError('Reserved test design overlaps an initial, supplemental or feedback design.')
    return True


def data_distributions(cohorts):
    """Describe saved label scales; these are not gradient measurements."""
    from utils.cavity_stability import cavity_g
    result, design_rows = {}, []
    for name in ('initial_train_stable', 'initial_validation_stable', 'supplemental_training', 'reserved_test'):
        groups = cohorts[name]
        powers = np.stack([g.powers for g in groups])
        delta = powers[:, 1:] - powers[:, :1]
        g_values = np.stack([cavity_g(g.features[:, 0], g.features[:, 1]) for g in groups])
        result[name] = {'design_count': len(groups), 'power_rows': int(powers.size),
            'zero_power_rows': int((powers == 0).sum()),
            'nominal_power_min_w': float(powers[:, 0].min()), 'nominal_power_max_w': float(powers[:, 0].max()),
            'nominal_power_median_w': float(np.median(powers[:, 0])),
            'delta_abs_mean_w': float(np.abs(delta).mean()), 'delta_abs_median_w': float(np.median(np.abs(delta))),
            'delta_rms_w': float(np.sqrt(np.mean(delta ** 2))), 'delta_abs_max_w': float(np.abs(delta).max()),
            'response_count': int(delta.size), 'response_abs_above_1w_count': int((np.abs(delta) > 1).sum()),
            'response_abs_above_effective_scale_count': int((np.abs(delta) > .892519708813148).sum()),
            'nominal_g_min': float(g_values[:, 0].min()), 'nominal_g_max': float(g_values[:, 0].max()),
            'all_five_g_min': float(g_values.min()), 'all_five_g_max': float(g_values.max())}
        for index, group in enumerate(groups):
            design_rows.append({'cohort': name, 'group_index': index, 'group_id': group.group_id,
                'itm_roc': float(group.features[0, 0]), 'etm_roc': float(group.features[0, 1]),
                'nominal_power_w': float(group.powers[0]), 'zero_power_rows': int((group.powers == 0).sum()),
                'mean_abs_delta_w': float(np.abs(group.deltas).mean()),
                'max_abs_delta_w': float(np.abs(group.deltas).max()), 'delta_rms_w': float(np.sqrt(np.mean(group.deltas ** 2))),
                'nominal_g': float(g_values[index, 0]), 'all_five_g_min': float(g_values[index].min()),
                'all_five_g_max': float(g_values[index].max())})
    return result, design_rows


def reserved_error_concentration(group_rows):
    """Report every test design and the largest share of each model's error."""
    rows = [r for r in group_rows if r['cohort'] == 'reserved_test' and r['policy'] == 'production']
    concentration = {}
    for label in dict.fromkeys(r['model_label'] for r in rows):
        current = [r for r in rows if r['model_label'] == label]
        result = {}
        for name in ('nominal_power_error', 'delta_mae', 'cost_error'):
            finite = [(r, abs(float(r[name]))) for r in current if r[name] is not None and math.isfinite(float(r[name]))]
            total = sum(value for _, value in finite)
            largest = max(finite, key=lambda item: item[1]) if finite else (None, None)
            result[name] = {'largest_absolute_error': largest[1],
                           'largest_error_design_index': largest[0]['group_index'] if largest[0] else None,
                           'largest_share_of_sum_absolute_errors': largest[1] / total if total else None,
                           'finite_design_count': len(finite)}
        concentration[label] = result
    return concentration, rows


def audit_reserved_results(metadata, reserved, output):
    """Recompute production saved-test metrics on independent native inference."""
    from utils.finesse_base import gnn_base_kat
    meta = metadata['stencil4']
    saved_path = repo_path(meta['files']['reserved_evaluation_directory']) / 'summary.json'
    saved = json.loads(saved_path.read_text())
    for name, expected in saved['source_sha256'].items():
        if reference.sha256(name) != expected:
            raise ValueError(f'Production evaluation source changed: {name}')
    truth = np.stack([g.powers for g in reserved])
    steps = np.stack([g.steps for g in reserved])
    rocs = np.stack([g.features[0, :2] for g in reserved])
    rows, checks = [], []
    for row in saved['metrics']:
        predictor = StencilPowerPredictor(row['checkpoint'], device='cpu')
        predicted = predictor.predict_stencil_batch(rocs, gnn_base_kat)
        powers = np.asarray([p.powers for p in predicted])
        native = np.asarray([all(p.valid_flags) for p in predicted])
        metrics, _, _ = summarize_predictions(truth, powers, steps, native)
        differences = []
        for key, value in metrics.items():
            expected = row[key]
            matches = (expected is None if value is None else
                       expected is not None and math.isclose(value, expected, rel_tol=1e-10, abs_tol=1e-10))
            differences.append(matches)
            checks.append({'model_label': row['model_label'], 'metric': key, 'saved': expected,
                           'recomputed': value, 'matches': matches,
                           'absolute_difference': None if expected is None or value is None else abs(value - expected)})
        if not all(differences):
            raise ValueError(f'Reserved test metrics do not reconstruct for {row["model_label"]}')
        rows.append({'model_label': row['model_label'], **metrics})
    write_csv(output / 'reserved_test_recomputed.csv', rows)
    write_csv(output / 'reserved_test_checks.csv', checks)
    return {'all_saved_metrics_reconstruct': True, 'model_count': len(rows),
            'design_count': len(reserved), 'source_summary': str(saved_path),
            'largest_numeric_residual': max((r['absolute_difference'] or 0) for r in checks),
            'evaluation_sources_still_match_recorded_hashes': True,
            'saved_exposure_checks': saved['exposure_checks']}


def make_plots(output, metrics, records, evolution):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ('#6c5ce7', '#e67e22', '#009688', '#c0392b')
    for cohort, title, filename in (
        ('initial_validation_stable', 'Same 15 stable selection-holdout designs', 'shared_validation_metrics.png'),
        ('reserved_test', 'Five reserved evaluation designs: never fitted or selected', 'reserved_test_metrics.png'),
        ('supplemental_training', '17 new training designs: run4 has fitting exposure', 'supplemental_training_metrics.png')):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
        for ax, field, label in zip(axes, ('nominal_power_mae', 'delta_mae', 'full_cost_mae'),
                                    ('Nominal power MAE [W]', 'Signed response MAE [W]', 'Full cost MAE')):
            for index, variant in enumerate(VARIANTS):
                selected = [next(r for r in metrics if r['cohort'] == cohort and r['policy'] == 'production'
                                 and r['model_label'] == f'{variant}_{stage}') for stage in ('base', 'final')]
                ax.bar(np.arange(2) + (index - 1.5) * .2, [r[field] for r in selected], width=.2, color=colors[index], label=variant)
            ax.set_xticks([0, 1], ['Base', 'Final'])
            ax.set_title(label)
            ax.grid(axis='y', alpha=.2)
            if field == 'delta_mae':
                ax.axhline(selected[0]['zero_delta_mae'], color='black', ls=':', label='Zero response')
        axes[0].legend(fontsize=8)
        axes[1].legend(fontsize=8)
        fig.suptitle(title)
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for index, variant in enumerate(VARIANTS):
        current = [r for r in records if r['variant'] == variant]
        axes[0].plot([r['round'] for r in current], [r['selected_nominal_power_mae'] for r in current], color=colors[index], label=variant)
        axes[1].plot([r['round'] for r in current], [r['selected_fixed_q_delta_mae'] for r in current], color=colors[index], label=variant)
        for stage, style in (('pre', '--'), ('post', '-')):
            selected = [r for r in evolution if r['variant'] == variant and r['stage'] == stage]
            axes[2].plot([r['round'] for r in selected], [r['delta_mae'] for r in selected], color=colors[index], ls=style, label=f'{variant} {stage}')
    for ax, title in zip(axes, ('Selected nominal MAE on own validation [W]', 'Selected response MAE on own validation [W]', 'Newest feedback response MAE pre/post [W]')):
        ax.set(title=title, xlabel='Feedback round', yscale='log')
        ax.grid(alpha=.2)
        ax.legend(fontsize=6)
    fig.suptitle('Runs3/4 select on the same 15 designs; runs1/2 selected on the original 20')
    fig.savefig(output / 'checkpoint_and_feedback_evolution.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='analysis/surrogate_diagnostics/outputs/stencil_run4_checkpoints')
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = repo_path(args.output)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite completed analysis: {output}')
    metadata = {v: json.loads(repo_path(f'MLP/stencil/data/run{n}/metadata.json').read_text())
                for n, v in enumerate(VARIANTS, 1)}
    files = metadata['stencil4']['files']
    manifest_path = repo_path(files['replenishment_manifest'])
    supplement_path = repo_path(files['supplemental_training_data'])
    test_path = repo_path(files['reserved_evaluation_data'])
    eval_dir = repo_path(files['reserved_evaluation_directory'])
    source_paths = scaling.source_files(metadata) + [Path(__file__).resolve(), manifest_path,
        supplement_path, test_path, *sorted(eval_dir.glob('*')),
        supplement_path.with_name(supplement_path.stem + '_samples.csv'),
        test_path.with_name(test_path.stem + '_samples.csv')]
    source_paths = list(dict.fromkeys(source_paths))
    before = {str(p): reference.sha256(p) for p in source_paths if p.is_file()}
    manifest = validate_manifest(manifest_path)
    supplemental_validation = validate_generated_dataset(supplement_path, manifest_path, 'training')
    test_validation = validate_generated_dataset(test_path, manifest_path, 'evaluation')
    detector = metadata['stencil4']['settings']['objective']['detector']
    initial = reference.load_saved_groups(repo_path(files['base_data']), detector)
    supplemental = reference.load_saved_groups(supplement_path, detector)
    reserved = reference.load_saved_groups(test_path, detector)
    feedback = {v: [g for n in range(1, 41) for g in reference.load_saved_groups(
        repo_path(m['files']['round_data_template'].format(n)), detector, round_number=n)] for v, m in metadata.items()}
    assert_unseen_rocs(reserved, [*initial, *supplemental, *[g for groups in feedback.values() for g in groups]])
    controls, records, history, models = {}, [], [], {}
    for variant, meta in metadata.items():
        result = (audit_replenished_checkpoints(meta, initial, feedback[variant], variant, supplemental)
                  if variant == 'stencil4' else stable.audit_checkpoints(meta, initial, feedback[variant], variant))
        audit_rows, histories, current_models, current_controls = result
        records.extend(audit_rows)
        history.extend(histories)
        models[variant], controls[variant] = current_models, current_controls
    train, validation = controls['stencil4']['train_group_indices'], controls['stencil4']['validation_group_indices']
    mask = group_stability(initial)
    cohorts = {
        'initial_all': initial,
        'initial_train_stable': [initial[i] for i in train if mask[i]],
        'initial_validation_stable': [initial[i] for i in validation if mask[i]],
        'initial_validation_excluded': [initial[i] for i in validation if not mask[i]],
        'supplemental_training': supplemental, 'reserved_test': reserved,
        **{f'{variant}_feedback': groups for variant, groups in feedback.items()},
    }
    traces_by_id = {}
    for groups in [initial, supplemental, reserved, *feedback.values()]:
        traces, flags = reference.trace_production_features(groups)
        traces_by_id.update({g.group_id: (t, f) for g, t, f in zip(groups, traces, flags)})
    metric_rows, group_rows, delta_rows, support_rows = [], [], [], []
    for variant in VARIANTS:
        norm = models[variant][0]
        for name, groups in cohorts.items():
            traces = np.stack([traces_by_id[g.group_id][0] for g in groups])
            flags = np.stack([traces_by_id[g.group_id][1] for g in groups])
            for stage, n in (('base', 0), ('final', 40)):
                for policy in ('raw', 'production'):
                    row, group_result, delta_result = evaluate_cohort(models[variant][n], groups, variant, stage, name, policy, traces, flags)
                    metric_rows.append(row)
                    group_rows.extend(group_result)
                    delta_rows.extend(delta_result)
            normalized = (np.stack([g.features[0, :2] for g in groups]) - norm.input_mean.numpy()) / norm.input_scale.numpy()
            support_rows.append({'variant': variant, 'cohort': name, 'groups': len(groups),
                                 'max_abs_normalized_input': float(np.abs(normalized).max())})
    evolution, transfer = [], []
    for variant, groups in feedback.items():
        traces = np.stack([traces_by_id[g.group_id][0] for g in groups])
        flags = np.stack([traces_by_id[g.group_id][1] for g in groups])
        e, f = stable.feedback_evolution('stencil3' if variant == 'stencil4' else variant, models[variant], groups, traces, flags)
        for row in e + f:
            row['variant'] = variant
        evolution.extend(e)
        transfer.extend(f)
    data_counts, trace_summary = {}, {}
    for name, groups in cohorts.items():
        flags = np.stack([traces_by_id[g.group_id][1] for g in groups])
        data_counts[name] = {'groups': len(groups), 'rows': len(groups) * 5,
            'all_five_stable_groups': int(group_stability(groups).sum()),
            'fixed_q_groups': sum(g.valid_fixed_q for g in groups),
            'zero_power_rows': sum(int((g.powers == 0).sum()) for g in groups)}
        trace_summary[name] = {'valid_nominal_traces': int(flags[:, 0].sum()), 'valid_all_five_traces': int(flags.all(1).sum())}
    distributions, distribution_rows = data_distributions(cohorts)
    concentration, reserved_rows = reserved_error_concentration(group_rows)
    output.mkdir(parents=True)
    reserved_audit = audit_reserved_results(metadata, reserved, output)
    after = {str(p): reference.sha256(p) for p in source_paths if p.is_file()}
    if before != after:
        raise RuntimeError('An input source changed during checkpoint analysis.')
    comparison = compare_replenishment_controls(metadata)
    summary = {'schema_version': 1, 'controls': controls, 'comparison_controls': comparison,
        'checkpoint_count_per_variant': {v: len(m) for v, m in models.items()},
        'primary_shared_validation_cohort': 'initial_validation_stable',
        'reserved_test_audit': reserved_audit, 'supplemental_dataset_validation': supplemental_validation,
        'reserved_dataset_validation': test_validation, 'data_counts': data_counts,
        'label_distributions': distributions, 'reserved_error_concentration': concentration,
        'trace_summary': trace_summary, 'cohort_metrics': metric_rows,
        'source_sha256': before, 'source_hashes_before_and_after_equal': True,
        'notes': ['No fitting, PSO or optical power solves; all production files remain unchanged.',
            'The same 15 stable validation designs selected runs3/4 checkpoints and are not an untouched test.',
            'Run4 has fitting exposure to its 17 supplemental designs and its own feedback; other saved runs do not.',
            'The five reserved test designs were generated after training and used for neither fitting nor checkpoint selection; five designs are a small cohort.',
            'Production rejected groups are excluded explicitly; zero placeholders are never scored as correct power predictions.',
            'Same seed schedule permits different adaptive trajectories; one saved schedule does not establish repeatability.']}
    write_json(output / 'summary.json', summary)
    write_json(output / 'label_distributions.json', distributions)
    write_json(output / 'reserved_error_concentration.json', concentration)
    write_csv(output / 'label_distributions_by_design.csv', distribution_rows)
    write_csv(output / 'reserved_test_by_design.csv', reserved_rows)
    for name, rows in (('checkpoint_audit', records), ('training_history', history), ('cohort_metrics', metric_rows),
                       ('cohort_groups', group_rows), ('cohort_deltas', delta_rows), ('feedback_pre_post', evolution),
                       ('feedback_transfer', transfer), ('support', support_rows)):
        write_csv(output / f'{name}.csv', rows)
    make_plots(output, metric_rows, records, evolution)
    print(json.dumps({'output': str(output), 'controls_pass': {v: c['all_checks_pass'] for v, c in controls.items()},
                      'comparison_controls_pass': comparison['all_checks_pass'], 'reserved_audit': reserved_audit,
                      'data_counts': data_counts}))


if __name__ == '__main__':
    main()


