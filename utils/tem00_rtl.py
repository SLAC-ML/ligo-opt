"""Round-trip loss for the TEM00 mode of a two-mirror cavity."""

import numpy as np


def tem00_round_trip_loss(w_itm_m, w_etm_m, a_itm_m, a_etm_m, *, t_itm=0.0, t_etm=0.0):
    """Return (internal loss, total loss) as fractions of incident TEM00 power.

    The spot radii are Gaussian 1/e² intensity radii. The apertures are centered,
    circular, and hard edged. Use an infinite aperture radius for an unclipped
    mirror. Transmission coefficients are power fractions. Apart from clipping
    and the specified transmissions, the mirrors are assumed lossless.
    """
    clip_itm = np.exp(-2.0 * np.square(a_itm_m / np.asarray(w_itm_m, dtype=float)))
    clip_etm = np.exp(-2.0 * np.square(a_etm_m / np.asarray(w_etm_m, dtype=float)))

    # The product of the two retained power fractions is also the retained
    # TEM00 amplitude. Expand its square in terms of the small clipped fraction
    # so that subtracting nearly equal numbers does not erase tiny losses.
    clip = clip_itm + (1.0 - clip_itm) * clip_etm
    internal = clip * (2.0 - clip)

    transmission = t_itm + (1.0 - t_itm) * t_etm
    total = transmission + (1.0 - transmission) * internal
    return internal, total
