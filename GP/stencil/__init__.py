"""Five-output Gaussian-process surrogate for fixed ROC stencils."""

__all__ = ["GPStencilModel"]


def __getattr__(name):
    # Leave BLAS uninitialized until the CLI has applied its thread defaults.
    if name == "GPStencilModel":
        from .model import GPStencilModel
        return GPStencilModel
    raise AttributeError(name)
