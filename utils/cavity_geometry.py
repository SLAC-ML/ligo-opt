"""Mirror bounds, Finesse geometry setup and nominal beam tracing."""

import numpy as np
from finesse.utilities.maps import circular_aperture
from finesse.knm import Map

LOWER_ROCS_M = (-4134.0, 1745.0)
UPPER_ROCS_M = (-1434.0, 4245.0)


def kat_manipulation(
    ITM_Roc,
    ETM_Roc,
    base_kat,
    nominal_q_value=None,
    include_aperture_maps=True,
):
    """
    Build a modified copy of a KAT (Finesse) model with specific ITM/ETM
    radii of curvature and a fixed input beam parameter, leaving the
    original base_kat untouched.

    Used internally by cost_fn (see main_wrapper_PSO) to generate the KAT
    models needed for each PSO cost evaluation: the perturbed ITM/ETM ROC
    sweeps and the baseline (unperturbed) run.

    Parameters
    ----------
    ITM_Roc : float
        Radius of curvature to set on the ITM (input test mass) mirror.
    ETM_Roc : float
        Radius of curvature to set on the ETM (end test mass) mirror.
    base_kat : Kat
        Template Finesse KAT model to copy and modify. Never mutated
        directly — a deep copy is modified and returned instead, so the
        same base_kat can be reused safely across many calls (e.g. every
        PSO particle/iteration).
    nominal_q_value : complex or str
        Fixed complex beam parameter (q) to impose at the ITM input,
        parsed directly into the KAT file as a `gauss` command.
    include_aperture_maps : bool, default True
        Add the finite-aperture surface maps required by real Finesse
        simulations. GNN-only inference can disable these maps because they are
        not part of the surrogate graph features and do not affect beam tracing.

    Returns
    -------
    Kat
        A new KAT model instance with the requested aperture maps, fixed
        q-parameter, and ITM/ETM ROC values applied.
    """
    # Deep copy so we don't mutate the caller's base_kat — each PSO
    # particle/perturbation needs its own independent model instance.
    run_kat = base_kat.deepcopy()

    if include_aperture_maps:
        # Define a circular aperture grid (17 cm radius, 1001x1001 sample points)
        # for real Finesse simulations. The GNN does not consume surface maps, so
        # its hot PSO path skips this allocation via include_aperture_maps=False.
        x = y = np.linspace(-0.17, 0.17, 1001)
        run_kat.ITM.surface_map = Map(
            x, y, amplitude=circular_aperture(x, y, 0.17)
        )
        run_kat.ETM.surface_map = Map(
            x, y, amplitude=circular_aperture(x, y, 0.17)
        )

    # Force the input beam's complex beam parameter (q) at the ITM to a
    # fixed nominal value, rather than letting Finesse solve for the
    # cavity's self-consistent eigenmode. This isolates the effect of
    # ROC changes on power/coupling without the beam mode also shifting.
    #
    # Guard against q == 0: an unstable (or otherwise unsolvable) cavity
    # comes back from finesse_sim with q = 0 (see oracles.py). Passing
    # that on a `gauss` command raises "Waist size must be a positive
    # number". Treating a zero q the same as None (no forced beam) keeps
    # every caller safe regardless of where the 0 came from.
    if nominal_q_value is not None and nominal_q_value != 0:
        run_kat.parse(f"gauss fixed_q_value ITM.p1.i q={nominal_q_value}")

    # Apply the ROC values being tested — these are the two PSO design
    # variables (params[0], params[1] in cost_fn).
    run_kat.ITM.Rc = ITM_Roc
    run_kat.ETM.Rc = ETM_Roc

    return run_kat


def trace_nominal_features(kat):
    """Return q, two radii and diagnostic using exactly one unforced trace."""
    try:
        if not kat.cavArm.is_stable:
            raise ValueError('Nominal geometry is unstable.')
        trace = kat.beam_trace()
        q = complex(trace.get('ITM.p1.i').qx)
        radii = []
        for node in ('ITM.p2.o', 'ETM.p1.i'):
            beam = trace.get(node)
            wx, wy = float(beam.qx.w), float(beam.qy.w)
            if not np.isfinite([wx, wy]).all() or min(wx, wy) <= 0:
                raise ValueError(f'Invalid beam radius at {node}.')
            if not np.isclose(wx, wy, rtol=1e-9, atol=1e-12):
                raise ValueError(f'Beam recipe requires axisymmetry at {node}.')
            radii.append(wx)
        if not np.isfinite([q.real, q.imag]).all() or q.imag <= 0:
            raise ValueError('Invalid nominal input q.')
        return q, np.asarray(radii, dtype=np.float64), None
    except Exception as exc:
        return 0j, np.full(2, np.nan), str(exc)
