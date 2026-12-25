"""Predict nominal beam radii or a fixed-q power stencil from signed ROCs.

This interface deliberately accepts nominal ROCs rather than arbitrary KAT rows:
the response heads have meaning only at the checkpoint's fixed perturbation
fraction and with the nominal cavity's eigenmode held fixed.
"""
from dataclasses import dataclass

import numpy as np
import torch

from MLP.predictor import MLPPowerPredictor
from utils.cavity_stability import (
    DEFAULT_CAVITY_LENGTH_M, cavity_g, stencil_stability_flags, validate_stability_policy,
)
from .checkpoint import load_checkpoint
from .model import BEAM_RADII_OUTPUT_MODE, decode_outputs
from .features import BEAM_MODE, ROC_MODE, build_feature_batch


@dataclass(frozen=True)
class StencilPrediction:
    """One immutable prediction, ordered nominal, ITM+/-, ETM+/-.

    ``valid_flags`` describes geometry/beam-trace validity. Network predictions
    remain unclipped: a negative or nonfinite reconstructed partner power is
    rejected by the ordinary objective, rather than hidden by this adapter.
    """

    detector: str
    nominal_power: float
    delta_powers: tuple
    nominal_q: complex
    valid_flags: tuple
    powers: tuple
    steps: tuple
    stability_policy: str = "legacy"
    nominal_rocs: tuple = None
    cavity_length_m: float = DEFAULT_CAVITY_LENGTH_M
    perturbation_fraction: float = 0.0033

    def cost_arguments(self, *, nominal_only=False):
        """Return the existing calc_cost / evaluation-recorder argument layout."""
        nominal, itm_pos, itm_neg, etm_pos, etm_neg = self.powers
        names = [[self.detector]] * 3
        if nominal_only:
            powers = [[nominal], [nominal], [nominal]]
            return powers, powers, names, names, (0.0, 0.0)
        return (
            [[itm_pos], [nominal], [itm_neg]],
            [[etm_pos], [nominal], [etm_neg]],
            names, names, self.steps,
        )


def stencil_cost(prediction, pd_name, *, nominal_only=False, full_cost_csv=None):
    """Share the exact scalar objective between PSO and saved cost maps."""
    from utils.calc import calc_cost

    if prediction.detector != pd_name:
        raise ValueError(
            f"Stencil checkpoint predicts {prediction.detector!r}, "
            f"but the objective requests {pd_name!r}."
        )
    if prediction.stability_policy == "all_five" and not all(prediction.valid_flags):
        return np.inf
    return calc_cost(
        None, *prediction.cost_arguments(nominal_only=nominal_only), pd_name,
        full_cost_csv=full_cost_csv,
        stability_policy=prediction.stability_policy,
        nominal_rocs=prediction.nominal_rocs,
        cavity_length_m=prediction.cavity_length_m,
        perturbation_fraction=prediction.perturbation_fraction,
    )


class StencilBeamPredictor:
    """Predict the ITM and ETM nominal Gaussian radii with one model pass."""

    def __init__(self, model_path, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, payload = load_checkpoint(model_path, self.device)
        if self.model.output_mode != BEAM_RADII_OUTPUT_MODE:
            raise ValueError("Beam prediction requires a beam-radii stencil checkpoint.")
        saved_length = payload["training_metadata"].get(
            "cavity_length_m", DEFAULT_CAVITY_LENGTH_M,
        )
        cavity_g(0.0, 0.0, length_m=saved_length)
        self.cavity_length_m = float(saved_length)

    @torch.inference_mode()
    def predict_beam_radii_batch(self, params_matrix):
        """Return [N, 2] in metres, ordered ITM then ETM, with NaN for invalid rows."""
        params = np.asarray(params_matrix, dtype=np.float64)
        if params.ndim != 2 or params.shape[1] != 2:
            raise ValueError(f"Beam prediction requires shape (n_designs, 2); got {params.shape}.")
        g = cavity_g(params[:, 0], params[:, 1], length_m=self.cavity_length_m)
        stable = (g > 0.0) & (g < 1.0)
        radii = np.full(params.shape, np.nan, dtype=np.float64)
        if stable.any():
            inputs = torch.as_tensor(params[stable], dtype=torch.float64, device=self.device)
            predicted = self.model.predict_beam_radii(inputs).cpu().numpy()
            valid = (np.isfinite(predicted) & (predicted > 0.0)).all(axis=1)
            radii[np.flatnonzero(stable)[valid]] = predicted[valid]
        return radii


class _TraceModels:
    """Own private mutable tracing models; never retain borrowed KAT states."""

    def __init__(self, base_kat):
        self.base = base_kat
        self.nominal = base_kat.deepcopy()
        self.fixed = None

    def update(self, itm, etm, q=None):
        if q is None or q == 0:
            kat = self.nominal
        elif self.fixed is None:
            self.fixed = self.base.deepcopy()
            self.fixed.parse(f"gauss fixed_q_value ITM.p1.i q={q}")
            kat = self.fixed
        else:
            kat = self.fixed
            kat.fixed_q_value.qx = q
            kat.fixed_q_value.qy = q
        kat.ITM.Rc = float(itm)
        kat.ETM.Rc = float(etm)
        return kat


class StencilPowerPredictor:
    """Joint nominal-power and signed-response surrogate for the PSO policy."""

    model_kind = "stencil"

    def __init__(self, model_path, device=None):
        self.model_path = model_path
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, payload = load_checkpoint(model_path, self.device)
        if self.model.output_mode == BEAM_RADII_OUTPUT_MODE:
            raise ValueError("Power prediction requires a five-output stencil checkpoint.")
        self.detector = payload["detector"]
        self.perturbation_fraction = float(self.model.config["perturbation_fraction"])
        metadata = payload["training_metadata"]
        self.stability_policy = validate_stability_policy(metadata.get("stability_policy", "legacy"))
        saved_length = metadata.get("cavity_length_m", DEFAULT_CAVITY_LENGTH_M)
        # Validate metadata even for an empty prediction request.
        stencil_stability_flags(np.empty((0, 2)), self.perturbation_fraction, saved_length)
        self.cavity_length_m = float(saved_length)
        self._trace_base = None
        self._trace_models = None
        self.feature_config = payload.get('feature_config')
        self._feature_cache = {}

    @staticmethod
    def _input_q(kat):
        # This helper checks stability before tracing, including forced beams.
        names, values = MLPPowerPredictor._beam_q_values(kat)
        try:
            return values[names.index("q_ITM_p1_i")]
        except ValueError as exc:
            raise ValueError("Stencil model requires the ITM.p1.i input node.") from exc

    def predict_stencil_batch(self, params_matrix, base_kat, *, evaluation_mode="perturbed"):
        """Snapshot nominal ROCs, trace validity, then infer all heads in one batch.

        Public inputs are two nominal ROCs. Beam mode derives log radii and q
        together from the nominal trace; legacy mode supplies only the ROCs to
        the NN. Arbitrary user-supplied q is not supported.
        """
        from perturbation import calc_perturbed_params, roc_perturbation_percent

        # Ordinary PSO and validation predictions always use dropout-off weights.
        self.model.eval()

        if evaluation_mode not in {"nominal", "perturbed"}:
            raise ValueError("evaluation_mode must be 'nominal' or 'perturbed'.")
        if not np.isclose(self.perturbation_fraction, roc_perturbation_percent, rtol=0, atol=1e-15):
            raise ValueError(
                "Stencil checkpoint perturbation fraction differs from perturbation.py; "
                "retrain for the requested step size."
            )
        params = np.array(params_matrix, dtype=float, copy=True)
        if params.ndim != 2 or params.shape[1] != 2:
            raise ValueError(f"Stencil prediction requires shape (n_designs, 2); got {params.shape}.")
        if not np.isfinite(params).all():
            raise ValueError("Stencil nominal ROCs must be finite.")
        if len(params) == 0:
            return []
        policy = validate_stability_policy(getattr(self, "stability_policy", "legacy"))
        length_m = getattr(self, "cavity_length_m", DEFAULT_CAVITY_LENGTH_M)
        analytic_flags = stencil_stability_flags(params, self.perturbation_fraction, length_m)
        eligible = analytic_flags.all(axis=1) if policy == "all_five" else np.ones(len(params), dtype=bool)
        if eligible.any() and self._trace_base is not base_kat:
            self._trace_base = base_kat
            self._trace_models = _TraceModels(base_kat)
        working = self._trace_models
        beam_mode = getattr(self.model, 'feature_mode', ROC_MODE) == BEAM_MODE
        feature_batch = None
        if beam_mode:
            feature_batch = build_feature_batch(params, base_kat, feature_config=self.feature_config,
                                                cache=self._feature_cache)
        prepared = []
        for index, (itm, etm) in enumerate(params):
            (ip, im), (ep, em), steps = calc_perturbed_params(itm, etm)
            if not eligible[index]:
                # No tracing, network call, or fabricated finite objective for a
                # nominally stable candidate with an unstable partner.
                prepared.append((0j, tuple(map(bool, analytic_flags[index])), tuple(map(float, steps))))
                continue
            q = (complex(feature_batch.nominal_q[index]) if beam_mode
                 else self._input_q(working.update(itm, etm)))
            flags = [q != 0]
            if evaluation_mode == "perturbed" and q != 0:
                for partner_itm, partner_etm in ((ip, etm), (im, etm), (itm, ep), (itm, em)):
                    flags.append(self._input_q(working.update(partner_itm, partner_etm, q)) != 0)
            else:
                flags.extend(analytic_flags[index, 1:] if policy == "all_five" and q != 0 else [False] * 4)
            # Store plain values, never borrowed mutable KAT references.
            prepared.append((complex(q), tuple(flags), tuple(map(float, steps))))

        powers = np.zeros((len(params), 5), dtype=float)
        deltas = np.zeros((len(params), 4), dtype=float)
        valid_indices = [
            i for i, (_, flags, _) in enumerate(prepared)
            if (all(flags) if policy == "all_five" else flags[0])
        ]
        if valid_indices:
            inputs = torch.tensor(feature_batch.inputs[valid_indices] if beam_mode else params[valid_indices],
                                  dtype=torch.float64, device=self.device)
            with torch.inference_mode():
                log_nominal, responses = decode_outputs(self.model(inputs))
                nominal = torch.expm1(log_nominal).reshape(-1, 1)
                decoded = torch.cat((nominal, nominal + responses), dim=1).cpu().numpy()
                decoded_responses = responses.cpu().numpy()
            for index, values, responses in zip(valid_indices, decoded, decoded_responses):
                powers[index] = values
                deltas[index] = responses
                if evaluation_mode == "perturbed":
                    for partner in range(1, 5):
                        if not prepared[index][1][partner]:
                            # Match Finesse's zero-power invalid-partner convention.
                            powers[index, partner] = 0.0
                            deltas[index, partner - 1] = -float(values[0])
                else:
                    powers[index, 1:] = powers[index, 0]
                    deltas[index] = 0.0
        results = []
        for params_row, values, responses, (q, flags, steps) in zip(params, powers, deltas, prepared):
            nominal = float(values[0])
            results.append(StencilPrediction(
                detector=self.detector, nominal_power=nominal,
                delta_powers=tuple(map(float, responses)),
                nominal_q=q, valid_flags=flags,
                powers=tuple(map(float, values)), steps=steps,
                stability_policy=policy, nominal_rocs=tuple(map(float, params_row)),
                cavity_length_m=float(length_m), perturbation_fraction=self.perturbation_fraction,
            ))
        return results

    def predict_stencil_uncertainty_batch(self, params_matrix, base_kat, *, n_samples=64, seed=271828):
        """Joint MC dropout samples; ordinary PSO prediction remains deterministic."""
        from .uncertainty import sample_stencil_uncertainty
        return sample_stencil_uncertainty(self, params_matrix, base_kat,
                                          n_samples=n_samples, seed=seed)
