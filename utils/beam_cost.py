"""Coating Brownian and internal TEM00 loss objective for a two-mirror cavity."""

import numpy as np

from utils.tem00_rtl import tem00_round_trip_loss


DEFAULT_APERTURE_RADIUS_M = 0.170
RTL_COST_REFERENCE_PPM = 1.0
BROWNIAN_REFERENCE_PER_M = 26.0
RTL_COST_WEIGHT = 0.50


def coating_brownian_proxy(w_itm_m, w_etm_m):
    """Return the equal-coating Brownian ASD proxy in inverse metres."""
    return np.hypot(1.0 / np.asarray(w_itm_m, dtype=float), 1.0 / np.asarray(w_etm_m, dtype=float))


def weighted_cost_terms(
    rtl_ppm, brownian_proxy_per_m, *, rtl_reference_ppm=RTL_COST_REFERENCE_PPM,
    brownian_reference_per_m=BROWNIAN_REFERENCE_PER_M, rtl_weight=RTL_COST_WEIGHT,
):
    """Return the dimensionless weighted RTL and Brownian contributions."""
    if not (np.isfinite(rtl_reference_ppm) and rtl_reference_ppm > 0):
        raise ValueError("The RTL reference must be finite and positive.")
    if not (np.isfinite(brownian_reference_per_m) and brownian_reference_per_m > 0):
        raise ValueError("The Brownian reference must be finite and positive.")
    if not 0 <= rtl_weight <= 1:
        raise ValueError("The RTL weight must be between zero and one.")
    rtl_cost = rtl_weight * (np.asarray(rtl_ppm) / rtl_reference_ppm)
    brownian_cost = (1 - rtl_weight) * (np.asarray(brownian_proxy_per_m) / brownian_reference_per_m)
    return rtl_cost, brownian_cost


def beam_width_cost(
    w_itm_m, w_etm_m, *, a_itm_m=DEFAULT_APERTURE_RADIUS_M, a_etm_m=DEFAULT_APERTURE_RADIUS_M,
    rtl_reference_ppm=RTL_COST_REFERENCE_PPM, brownian_reference_per_m=BROWNIAN_REFERENCE_PER_M,
    rtl_weight=RTL_COST_WEIGHT,
):
    """Score internal TEM00 loss and Brownian noise from Gaussian spot radii in metres."""
    w_itm_m, w_etm_m = np.broadcast_arrays(
        np.asarray(w_itm_m, dtype=float), np.asarray(w_etm_m, dtype=float),
    )
    if not (np.all(np.isfinite(w_itm_m) & (w_itm_m > 0))
            and np.all(np.isfinite(w_etm_m) & (w_etm_m > 0))):
        raise ValueError("Both Gaussian beam radii must be finite and positive.")
    if not (a_itm_m > 0 and a_etm_m > 0):
        raise ValueError("Both aperture radii must be positive.")

    internal_rtl, _ = tem00_round_trip_loss(w_itm_m, w_etm_m, a_itm_m, a_etm_m)
    rtl_cost, brownian_cost = weighted_cost_terms(
        internal_rtl * 1e6, coating_brownian_proxy(w_itm_m, w_etm_m),
        rtl_reference_ppm=rtl_reference_ppm, brownian_reference_per_m=brownian_reference_per_m,
        rtl_weight=rtl_weight,
    )
    cost = rtl_cost + brownian_cost
    return cost.item() if cost.ndim == 0 else cost
