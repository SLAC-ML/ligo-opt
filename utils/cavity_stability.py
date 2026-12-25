"""Cheap geometric eligibility checks for the two-mirror ROC stencil.

ROCs follow this repository's signed convention: ITM is negative and ETM
positive.  The explicit ``all_five`` policy conservatively requires strict
``0 < g < 1`` at nominal, ITM+/-, and ETM+/-.  Critical boundaries are excluded;
this tests geometric stability, not the success of a later locking solve.
"""

import numpy as np


DEFAULT_CAVITY_LENGTH_M = 3994.47
DEFAULT_PERTURBATION_FRACTION = 0.0033
STABILITY_POLICIES = frozenset({"legacy", "all_five"})
STABILITY_CONVENTION = "signed_rocs_g=(1+L/ITM_Rc)*(1-L/ETM_Rc)"
STABILITY_BOUNDARY_POLICY = "strict_0<g<1"


def validate_stability_policy(policy):
    if not isinstance(policy, str) or policy not in STABILITY_POLICIES:
        raise ValueError(
            f"Unknown stability_policy {policy!r}; expected 'legacy' or 'all_five'."
        )
    return policy


def _positive_finite(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be positive and finite.")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be positive and finite.") from exc
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite.")
    return value


def cavity_g(itm, etm, length_m=DEFAULT_CAVITY_LENGTH_M):
    """Return the round-trip g product; invalid/nonfinite ROCs yield NaN."""
    length_m = _positive_finite(length_m, "cavity length")
    itm, etm = np.broadcast_arrays(np.asarray(itm, dtype=float), np.asarray(etm, dtype=float))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = (1.0 + length_m / itm) * (1.0 - length_m / etm)
    valid = np.isfinite(itm) & np.isfinite(etm) & (itm != 0) & (etm != 0)
    result = np.where(valid & np.isfinite(result), result, np.nan)
    return float(result) if result.ndim == 0 else result


def stencil_stability_flags(
    params_matrix, perturbation_fraction=DEFAULT_PERTURBATION_FRACTION,
    length_m=DEFAULT_CAVITY_LENGTH_M,
):
    """Return bool[N,5] in nominal, ITM+, ITM-, ETM+, ETM- order.

    Perturbation magnitudes are ``abs(fraction * ROC)``, matching
    ``perturbation.calc_perturbed_params`` even for the negative ITM ROC.
    """
    fraction = _positive_finite(perturbation_fraction, "perturbation fraction")
    length_m = _positive_finite(length_m, "cavity length")
    params = np.asarray(params_matrix, dtype=float)
    if params.ndim != 2 or params.shape[1] != 2:
        raise ValueError(f"Stability checks require shape (n_designs, 2); got {params.shape}.")
    itm, etm = params[:, 0], params[:, 1]
    with np.errstate(invalid="ignore", over="ignore"):
        di, de = np.abs(fraction * itm), np.abs(fraction * etm)
        all_itm = np.column_stack((itm, itm + di, itm - di, itm, itm))
        all_etm = np.column_stack((etm, etm, etm, etm + de, etm - de))
    values = cavity_g(all_itm, all_etm, length_m)
    return np.isfinite(values) & (values > 0.0) & (values < 1.0)


def stable_stencil_mask(
    params_matrix, perturbation_fraction=DEFAULT_PERTURBATION_FRACTION,
    length_m=DEFAULT_CAVITY_LENGTH_M,
):
    """Return bool[N], true only when all five geometries are strictly stable."""
    return stencil_stability_flags(params_matrix, perturbation_fraction, length_m).all(axis=1)
