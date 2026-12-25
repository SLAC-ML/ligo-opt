"""Load the existing PSO engine without resetting an established MP context."""

import multiprocessing
from unittest.mock import patch


def load_pso_class():
    """Work around scikit-opt 0.6.6's unconditional import-time fork request.

    The GP objective is vectorized and launches no multiprocessing pool. If
    another library or a notebook already chose a start method, preserve it.
    Only the dependency's redundant unforced fork request is suppressed during
    import; the original function is restored immediately, even on failure.
    Neither the installed package nor the process's selected context is edited.
    """
    original = multiprocessing.set_start_method
    if multiprocessing.get_start_method(allow_none=True) is None:
        from algorithm import SteppablePSO
        return SteppablePSO

    def preserve_selected_method(method, force=False):
        if method == "fork" and not force:
            return None
        return original(method, force=force)

    with patch.object(multiprocessing, "set_start_method", preserve_selected_method):
        from algorithm import SteppablePSO
    return SteppablePSO
