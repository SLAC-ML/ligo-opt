import os

from utils.calc import COST_MODE, calc_cost
from oracles import finesse_sim
from archive.GNN.GNN_run import GNNPowerPredictor
from archive.GNN.GNN_utils import model_to_nx_port, append_graph_to_h5, kat_manipulation
from perturbation import calc_perturbed_params, roc_perturbation_percent
from utils.cavity_stability import (
    DEFAULT_CAVITY_LENGTH_M, stable_stencil_mask, validate_stability_policy,
)
import numpy as np


# Controls how many cavity evaluations are performed for each objective call.
#
# "nominal":   run only the design point D (1 archive/GNN/Finesse evaluation). This mode
#              is valid only with utils.calc.COST_MODE == "design_power".
# "perturbed": run D plus ITM +/- Delta and ETM +/- Delta (5 evaluations total),
#              retaining the data needed by perturbation/full cost modes.
EVALUATION_MODE = "perturbed"

VALID_EVALUATION_MODES = {"nominal", "perturbed"}


class _ReusableGNNKats:
    """Private beam-trace models for one sequential surrogate objective wrapper.

    ``update`` returns a borrowed mutable model. Convert it to independent feature
    tensors before calling ``update`` again; never collect its results in a list
    of KATs or share this helper between concurrent evaluations.
    """

    def __init__(self, base_kat):
        self._base_kat = base_kat
        self._unforced = base_kat.deepcopy()
        self._fixed = None

    def update(self, itm_roc, etm_roc, q_value=None):
        if q_value is None or q_value == 0:
            kat = self._unforced
        else:
            if self._fixed is None:
                # Copy the original template, never a previously traced model.
                kat = self._base_kat.deepcopy()
                kat.parse(f"gauss fixed_q_value ITM.p1.i q={q_value}")
                self._fixed = kat
            else:
                kat = self._fixed
                kat.fixed_q_value.qx = q_value
                kat.fixed_q_value.qy = q_value

        # Set both radii so no previous candidate's geometry carries over.
        kat.ITM.Rc = itm_roc
        kat.ETM.Rc = etm_roc
        return kat


def _power_output(ITM_Roc, ETM_Roc, q_value, kat, model_path=None, finetune_data_path=None, predictor_GNN=None):
    """Run the cavity (ITM_Roc, ETM_Roc) and return (names, powers, q_at_ITM).

    Builds a deep-copied KAT with the given ITM/ETM ROC and, when q_value is
    not None, forces the input beam's complex beam parameter to that fixed
    value via a `gauss fixed_q_value` command.

    q_at_ITM is the complex beam parameter q at the ITM input node ("ITM.p1.i")
    reported by finesse_sim:
      - For the nominal run (q_value=None) this is the cavity's own
        self-consistent eigenmode q — cost_fn grabs it here and re-applies it
        as the fixed q for the perturbed runs, avoiding a separate eigenmode
        solve.
      - For perturbed runs (fixed q_value) it is the forced q.
      - In the GNN surrogate path the predictor itself does not return q, so we
        pull the complex beam parameter at "ITM.p1.i" from the same beam-trace
        helper GNNPowerPredictor uses to build its node features
        (predictor_GNN._beam_q_values). That q is the design point's eigenmode q
        and is re-applied as the fixed q for the perturbed runs — reproducing the
        same q-mismatch the Finesse path and the training data (fabry_perot.py)
        encode.
    """
    run_kat = kat_manipulation(
        ITM_Roc, ETM_Roc, kat, nominal_q_value=q_value,
        include_aperture_maps=model_path is None,
    )

    if model_path is None:
        pd_names, pd_powers, q_names, q_values = finesse_sim(run_kat)
        if finetune_data_path is not None:
            append_graph_to_h5(model_to_nx_port(run_kat, pd_names, pd_powers, q_names, q_values), finetune_data_path)
        # finesse_sim labels the q detector on node "ITM.p1.i" as "q_ITM_p1_i".
        idx = q_names.index('q_ITM_p1_i')
        return pd_names, pd_powers, q_values[idx]
    else:
        names, powers = predictor_GNN.run(run_kat)
        # Mirror the finesse path: return the beam-trace q at the ITM input node so
        # the perturbed runs get a fixed q equal to the design point's eigenmode q.
        # Without this the perturbed GNN runs would use their own (mode-matched)
        # eigenmode q and the surrogate's gain cost would miss the q-mismatch
        # sensitivity that the Finesse path and the training data encode.
        # (For an unstable cavity _beam_q_values returns q = 0 everywhere, and
        # kat_manipulation treats a zero q the same as None — identical to the
        # finesse path's behaviour there.)
        qtrace_names, qtrace_values = predictor_GNN._beam_q_values(run_kat)
        qtrace_idx = qtrace_names.index('q_ITM_p1_i')
        return names, powers, qtrace_values[qtrace_idx]


def main_wrapper_PSO(base_kat, pd_name, model_path=None, finetune_data_path=None, overwrite=False, evaluation_recorder=None, *, surrogate_type="GNN", surrogate_variant="pointwise", stability_policy=None, cavity_length_m=DEFAULT_CAVITY_LENGTH_M):
    """
    Closure factory: bakes in the fixed simulation parameters (base_kat,
    pd_name, model_path) so the returned cost_fn only
    needs the PSO particle vector `params`. This is what gets passed to
    PSO(func=...) / pso.set_func(...).

    surrogate_type : {"GNN", "MLP"}, default "GNN"
        Select the neural network when model_path is supplied. Both predictors
        return detector names, powers, and the input beam q, so the same cost and
        fixed-q perturbation logic works for either network. With model_path=None
        this function still uses real Finesse, independent of surrogate_type.
    surrogate_variant : {"pointwise", "stencil"}, default "pointwise"
        The MLP stencil predicts one nominal power and four fixed-q responses
        jointly from nominal ROCs. It uses the same objective and recorder.
    stability_policy : {None, "legacy", "all_five"}, optional
        None uses a stencil checkpoint's saved policy, or legacy behavior for
        other paths. all_five rejects nominal or partner instability before
        tracing, inference, or power simulation. A saved all_five policy cannot
        be disabled. cavity_length_m uses the repository's signed-ROC geometry.
    evaluation_recorder : PowerEvaluationRecorder, optional
        Retain powers from the original evaluations without further inference or
        simulation. For an unconstrained PSO, strict improvement in particle order
        selects the same historical best as PSO (including its initial swarm).
    finetune_data_path : str, optional
        Only takes effect when model_path is None (i.e. cost_fn actually runs
        Finesse instead of the GNN surrogate). If given, every finesse_sim() result
        is also converted to a graph and appended to this h5 file, in the same
        format fabry_perot.py writes -- so it can be used directly as fine-tune
        round data (see finetune_power_predictor.py). In EVALUATION_MODE="nominal",
        each cost_fn call appends one design-point graph. In "perturbed" mode it
        appends 5 graphs: D, ITM +/- Delta, and ETM +/- Delta. Appending happens
        across every cost_fn call made with the
        cost_fn returned from this one main_wrapper_PSO call (e.g. every particle,
        every PSO iteration) -- that's intentional, it's how one PSO run's worth of
        data accumulates into a single round file.
    overwrite : bool, default False
        Only checked once, here, when the wrapper (and thus finetune_data_path) is
        set up -- not on every cost_fn call. If finetune_data_path already exists,
        raises FileExistsError instead of silently appending to it, since that file
        could be leftover from an earlier, unrelated run. Pass True to delete it and
        start fresh.
    """
    if stability_policy is not None:
        validate_stability_policy(stability_policy)
    # Validate cavity length before any overwrite or model loading.
    stable_stencil_mask(np.empty((0, 2)), length_m=cavity_length_m)
    if surrogate_type not in {"GNN", "MLP"}:
        raise ValueError(f'Unknown surrogate_type {surrogate_type!r}; expected "GNN" or "MLP".')
    if surrogate_variant not in {"pointwise", "stencil"}:
        raise ValueError(f"Unknown surrogate_variant {surrogate_variant!r}.")
    if surrogate_variant == "stencil" and surrogate_type != "MLP":
        raise ValueError("The stencil variant requires surrogate_type='MLP'.")
    if EVALUATION_MODE not in VALID_EVALUATION_MODES:
        raise ValueError(
            f'Unknown EVALUATION_MODE {EVALUATION_MODE!r}; expected one of '
            f'{sorted(VALID_EVALUATION_MODES)}.'
        )
    if EVALUATION_MODE == "nominal" and COST_MODE != "design_power":
        raise ValueError(
            f'EVALUATION_MODE="nominal" cannot supply the perturbed powers required '
            f'by utils.calc.COST_MODE={COST_MODE!r}. Set EVALUATION_MODE="perturbed" '
            f'or COST_MODE="design_power".'
        )

    if finetune_data_path is not None and os.path.exists(finetune_data_path):
        if overwrite:
            os.remove(finetune_data_path)
        else:
            raise FileExistsError(
                f'{finetune_data_path} already exists. Pass overwrite=True to main_wrapper_PSO '
                f'to delete it and start fresh, otherwise cost_fn would silently append to '
                f'whatever is already in it.'
            )

    if model_path is not None:
        if surrogate_type == "MLP":
            # Import only when selected. The MLP predicts one detector, whose name
            # travels with its checkpoint; another detector requires retraining.
            if surrogate_variant == "stencil":
                from MLP.stencil.predictor import StencilPowerPredictor
                predictor = StencilPowerPredictor(model_path)
            else:
                from MLP.predictor import MLPPowerPredictor
                predictor = MLPPowerPredictor(model_path)
            if predictor.detector != pd_name:
                raise ValueError(
                    f'MLP checkpoint predicts {predictor.detector!r}, '
                    f'but the objective requests {pd_name!r}.'
                )
        else:
            predictor = GNNPowerPredictor(model_path)
    else:
        predictor = None

    saved_policy = (
        getattr(predictor, "stability_policy", "legacy")
        if model_path is not None and surrogate_variant == "stencil" else "legacy"
    )
    effective_policy = validate_stability_policy(
        saved_policy if stability_policy is None else stability_policy
    )
    if saved_policy == "all_five":
        if effective_policy != "all_five":
            raise ValueError("A checkpoint's saved all_five stability policy cannot be disabled.")
        saved_length = getattr(predictor, "cavity_length_m", DEFAULT_CAVITY_LENGTH_M)
        if float(cavity_length_m) != float(saved_length):
            raise ValueError("Objective cavity length differs from the all_five checkpoint's saved length.")

    def eligible(params_matrix):
        return stable_stencil_mask(
            params_matrix, perturbation_fraction=roc_perturbation_percent,
            length_m=cavity_length_m,
        )

    def geometry_kwargs(params):
        if effective_policy == "legacy":
            return {}
        return {"stability_policy": effective_policy, "nominal_rocs": params,
                "cavity_length_m": cavity_length_m,
                "perturbation_fraction": roc_perturbation_percent}

    def record(params, cost, itm_powers, etm_powers, itm_names, etm_names, delta):
        if evaluation_recorder is not None:
            evaluation_recorder.capture(
                params, cost, itm_powers, etm_powers, itm_names, etm_names,
                delta, pd_name, model_path, EVALUATION_MODE,
            )

    def cost_fn(params):
        # PSO calls this with a single particle's position vector.
        # n_dim=2 -> unpack into the two design variables being optimized.
        ITM_Roc, ETM_Roc = params
        if effective_policy == "all_five" and not eligible([[ITM_Roc, ETM_Roc]])[0]:
            return np.inf

        # Nominal D run at the design point (ITM_Roc, ETM_Roc), solved as the
        # cavity's own eigenmode (no fixed q). finesse_sim returns the q at
        # ITM.p1.i for free, so grab it here and re-apply it as the fixed q
        # for the perturbed runs — no separate q-finding simulation needed.
        D_names, D_powers, q_value = _power_output(ITM_Roc, ETM_Roc, None, base_kat, model_path=model_path, finetune_data_path=finetune_data_path, predictor_GNN=predictor)

        if EVALUATION_MODE == "nominal":
            # calc_cost's existing interface expects three-entry ITM/ETM lists.
            # Repeating D is only an adapter: design_power reads the middle entry,
            # and the compatibility guard above prevents perturbation/full cost from
            # consuming these placeholders. No additional simulation is performed.
            nominal_power_list = [D_powers, D_powers, D_powers]
            nominal_name_list = [D_names, D_names, D_names]
            cost = calc_cost(
                None,
                nominal_power_list, nominal_power_list,
                nominal_name_list, nominal_name_list,
                (0.0, 0.0), pd_name,
                **geometry_kwargs(params),
            )
            record(params, cost, nominal_power_list, nominal_power_list,
                   nominal_name_list, nominal_name_list, (0.0, 0.0))
            return cost

        # Generate perturbed ROC values around the current (ITM_Roc, ETM_Roc)
        # point, used for finite-difference-style sensitivity/gradient info.
        ITM_ROC_perturbed, ETM_ROC_perturbed, Delta = calc_perturbed_params(ITM_Roc, ETM_Roc)
        ITM_ROC_perturbed_pos, ITM_ROC_perturbed_neg = ITM_ROC_perturbed
        ETM_ROC_perturbed_pos, ETM_ROC_perturbed_neg = ETM_ROC_perturbed

        # ITM perturbed powers: only the ITM ROC moves (ETM stays at ETM_Roc),
        # with the fixed q_value from the nominal D run.
        ITM_names_p_pos, ITM_powers_p_pos, _ = _power_output(ITM_ROC_perturbed_pos, ETM_Roc, q_value, base_kat, model_path=model_path, finetune_data_path=finetune_data_path, predictor_GNN=predictor)
        ITM_names_p_neg, ITM_powers_p_neg, _ = _power_output(ITM_ROC_perturbed_neg, ETM_Roc, q_value, base_kat, model_path=model_path, finetune_data_path=finetune_data_path, predictor_GNN=predictor)

        # ETM perturbed powers: only the ETM ROC moves (ITM stays at ITM_Roc),
        # with the fixed q_value from the nominal D run.
        ETM_names_p_pos, ETM_powers_p_pos, _ = _power_output(ITM_Roc, ETM_ROC_perturbed_pos, q_value, base_kat, model_path=model_path, finetune_data_path=finetune_data_path, predictor_GNN=predictor)
        ETM_names_p_neg, ETM_powers_p_neg, _ = _power_output(ITM_Roc, ETM_ROC_perturbed_neg, q_value, base_kat, model_path=model_path, finetune_data_path=finetune_data_path, predictor_GNN=predictor)

        ITM_power_list = [ITM_powers_p_pos, D_powers, ITM_powers_p_neg]
        ITM_name_list = [ITM_names_p_pos, D_names, ITM_names_p_neg]
        ETM_power_list = [ETM_powers_p_pos, D_powers, ETM_powers_p_neg]
        ETM_name_list = [ETM_names_p_pos, D_names, ETM_names_p_neg]

        # Reuse a kat built at the design point D for the stability check
        # inside calc_cost — its cavity g-factor depends only on the mirror
        # geometry (Rc), not on the beam parameter, so the fixed-q model is
        # fine for that.
        find_q_kat = kat_manipulation(
            ITM_Roc, ETM_Roc, base_kat, nominal_q_value=q_value,
            include_aperture_maps=model_path is None,
        )

        cost = calc_cost(
            find_q_kat,
            ITM_power_list, ETM_power_list,
            ITM_name_list, ETM_name_list,
            Delta, pd_name, **geometry_kwargs(params),
        )

        record(params, cost, ITM_power_list, ETM_power_list,
               ITM_name_list, ETM_name_list, Delta)
        return cost

    # Both surrogate types use this vectorized path. Finesse feedback remains a
    # scalar five-simulation evaluation so it continues to append exactly one round
    # of real graphs at the selected PSO optimum.
    if model_path is None:
        return cost_fn

    if surrogate_variant == "stencil":
        from MLP.stencil.predictor import stencil_cost

        def stencil_cost_fn(params_matrix):
            """Infer each whole five-point neighborhood in a single model pass."""
            params_matrix = np.asarray(params_matrix, dtype=float)
            if params_matrix.ndim != 2 or params_matrix.shape[1] != 2:
                raise ValueError("Batched PSO objective requires shape (n_particles, 2).")
            permitted = eligible(params_matrix) if effective_policy == "all_five" else np.ones(len(params_matrix), dtype=bool)
            costs = np.full(len(params_matrix), np.inf)
            if not permitted.any():
                return costs
            selected_params = params_matrix[permitted]
            predictions = predictor.predict_stencil_batch(
                selected_params, base_kat, evaluation_mode=EVALUATION_MODE,
            )
            for index, params, prediction in zip(np.flatnonzero(permitted), selected_params, predictions):
                nominal_only = EVALUATION_MODE == "nominal"
                cost = (
                    np.inf if effective_policy == "all_five" and not all(prediction.valid_flags)
                    else stencil_cost(prediction, pd_name, nominal_only=nominal_only)
                )
                itm_powers, etm_powers, itm_names, etm_names, delta = prediction.cost_arguments(
                    nominal_only=nominal_only,
                )
                record(params, cost, itm_powers, etm_powers, itm_names, etm_names, delta)
                costs[index] = cost
            return costs

        stencil_cost_fn.mode = "vectorization"
        return stencil_cost_fn

    working_models = _ReusableGNNKats(base_kat)

    def batched_cost_fn(params_matrix):
        """Evaluate one PSO swarm in two neural-network batches.

        ``params_matrix`` has shape ``(n_particles, 2)``. First the nominal KAT for
        every particle is converted to features and inferred as one batch. Its individual q is
        then used for that particle's four perturbations, inferred in a second
        batch. Working KATs are reused sequentially; run_batch snapshots each into
        independent tensors before requesting the next model state.
        """
        params_matrix = np.asarray(params_matrix, dtype=float)
        if params_matrix.ndim != 2 or params_matrix.shape[1] != 2:
            raise ValueError(
                'Batched PSO objective requires params with shape (n_particles, 2); '
                f'got {params_matrix.shape}.'
            )
        if len(params_matrix) == 0:
            return np.empty(0, dtype=float)

        # Keep this lazy: a list would contain repeated references to the same
        # KAT, all with the last candidate's values by the time run_batch reads it.
        nominal_kats = (
            working_models.update(itm_roc, etm_roc)
            for itm_roc, etm_roc in params_matrix
        )
        nominal_results = predictor.run_batch(nominal_kats)

        if EVALUATION_MODE == "nominal":
            costs = []
            for index, (names, powers, _) in enumerate(nominal_results):
                power_list = [powers, powers, powers]
                name_list = [names, names, names]
                costs.append(
                    calc_cost(None, power_list, power_list, name_list, name_list,
                              (0.0, 0.0), pd_name, **geometry_kwargs(params_matrix[index]))
                )
                record(params_matrix[index], costs[-1], power_list, power_list,
                       name_list, name_list, (0.0, 0.0))
            return np.asarray(costs, dtype=float)

        # Keep each particle's four perturbations contiguous. This makes the output
        # reconstruction explicit and prevents q/particle associations from drifting.
        perturbation_specs = []
        perturbation_metadata = []
        for (itm_roc, etm_roc), (_, _, q_value) in zip(params_matrix, nominal_results):
            (itm_pos, itm_neg), (etm_pos, etm_neg), delta = calc_perturbed_params(
                itm_roc, etm_roc
            )
            perturbation_specs.extend([
                (itm_pos, etm_roc, q_value),
                (itm_neg, etm_roc, q_value),
                (itm_roc, etm_pos, q_value),
                (itm_roc, etm_neg, q_value),
            ])
            perturbation_metadata.append(delta)

        perturbation_results = predictor.run_batch(
            working_models.update(*spec) for spec in perturbation_specs
        )
        costs = []
        for index, ((d_names, d_powers, _), delta) in enumerate(
            zip(nominal_results, perturbation_metadata)
        ):
            itm_pos, itm_neg, etm_pos, etm_neg = perturbation_results[4 * index:4 * index + 4]
            itm_power_list = [itm_pos[1], d_powers, itm_neg[1]]
            itm_name_list = [itm_pos[0], d_names, itm_neg[0]]
            etm_power_list = [etm_pos[1], d_powers, etm_neg[1]]
            etm_name_list = [etm_pos[0], d_names, etm_neg[0]]
            costs.append(
                calc_cost(
                    None,
                    itm_power_list,
                    etm_power_list,
                    itm_name_list,
                    etm_name_list,
                    delta,
                    pd_name,
                    **geometry_kwargs(params_matrix[index]),
                )
            )
            record(params_matrix[index], costs[-1], itm_power_list, etm_power_list,
                   itm_name_list, etm_name_list, delta)
        return np.asarray(costs, dtype=float)

    # scikit-opt's func_transformer passes the full swarm matrix through unchanged
    # when this marker is present; PSO.cal_y then reshapes the returned (N,) costs.
    if effective_policy == "all_five":
        def guarded_batched_cost_fn(params_matrix):
            params_matrix = np.asarray(params_matrix, dtype=float)
            permitted = eligible(params_matrix)
            costs = np.full(len(params_matrix), np.inf)
            if permitted.any():
                costs[permitted] = batched_cost_fn(params_matrix[permitted])
            return costs
        guarded_batched_cost_fn.mode = "vectorization"
        return guarded_batched_cost_fn
    batched_cost_fn.mode = "vectorization"
    return batched_cost_fn
