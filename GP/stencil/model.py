"""Exact independent Matérn Gaussian processes for the stencil outputs.

GPyTorch performs exact covariance, likelihood, and posterior calculations on
the selected Torch device in float64. SciPy's bounded optimizer only handles
the three logarithmic kernel parameters. The five latent functions are
independent; signed + and - responses become correlated when the shared
odd/even components are decoded into powers by the predictor.
"""

from copy import deepcopy
import math
from contextlib import ExitStack, contextmanager

import gpytorch
import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


FEATURE_NAMES = ("ITM_Rc", "ETM_Rc")
OUTPUT_NAMES = ("z0", "a_ITM", "b_ITM", "a_ETM", "b_ETM")
DEFAULT_INPUT_BOUNDS = ((-4134.0, -1434.0), (1745.0, 4245.0))
DEFAULT_CONFIG = {
    "kernel": "matern52_ard",
    "noise_variance": 1e-6,
    "jitter": 1e-10,
    "initial_lengthscale": 0.2,
    "initial_variance": 1.0,
    "lengthscale_bounds": [0.01, 5.0],
    "variance_bounds": [1e-4, 1e4],
    "n_restarts": 2,
    "maxiter": 250,
    "ftol": 1e-10,
    "gtol": 1e-6,
    "target_scale_floor": 1e-12,
    "prediction_batch_size": 4096,
}


def validate_config(config=None):
    """Return an owned, validated configuration; reject misspelled settings."""
    if config is not None and not isinstance(config, dict):
        raise ValueError("GP configuration must be a dictionary.")
    settings = deepcopy(DEFAULT_CONFIG)
    settings.update({} if config is None else config)
    unknown = set(settings) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown GP configuration settings: {sorted(unknown)}")
    if settings["kernel"] != "matern52_ard":
        raise ValueError("Only the matern52_ard kernel is supported.")
    for name in ("jitter", "initial_lengthscale", "initial_variance", "ftol",
                 "gtol", "target_scale_floor"):
        value = settings[name]
        if isinstance(value, bool) or not np.isscalar(value) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a finite positive number.")
        settings[name] = float(value)
    noise = settings["noise_variance"]
    if isinstance(noise, bool) or not np.isscalar(noise) or not np.isfinite(noise) or noise < 0:
        raise ValueError("noise_variance must be finite and nonnegative.")
    settings["noise_variance"] = float(noise)
    for name, minimum in (("n_restarts", 0), ("maxiter", 1), ("prediction_batch_size", 1)):
        value = settings[name]
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
        settings[name] = int(value)
    for name in ("lengthscale_bounds", "variance_bounds"):
        bounds = np.asarray(settings[name], dtype=np.float64)
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 < bounds[0] < bounds[1]:
            raise ValueError(f"{name} must contain two increasing positive bounds.")
        settings[name] = bounds.tolist()
    for key, bound_name in (("initial_lengthscale", "lengthscale_bounds"),
                            ("initial_variance", "variance_bounds")):
        if not settings[bound_name][0] <= settings[key] <= settings[bound_name][1]:
            raise ValueError(f"{key} must lie within {bound_name}.")
    return settings


def _inputs(values, *, allow_empty=False):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or (not allow_empty and not len(values)):
        raise ValueError("GP inputs must have shape [N, 2].")
    if not np.isfinite(values).all():
        raise ValueError("GP inputs must be finite.")
    return values


def matern52_kernel(x1, x2, log_parameters, *, gradients=False):
    """ARD covariance; parameters are log(lengthscale I, lengthscale E, variance).

    Gradients, when requested, have shape [N, M, 3] and are with respect to
    the logarithmic parameters used directly by the bounded optimizer.
    """
    x1, x2 = _inputs(x1, allow_empty=True), _inputs(x2, allow_empty=True)
    theta = np.asarray(log_parameters, dtype=np.float64)
    if theta.shape != (3,) or not np.isfinite(theta).all():
        raise ValueError("Kernel parameters must be three finite log parameters.")
    lengthscales, variance = np.exp(theta[:2]), float(np.exp(theta[2]))
    if not np.isfinite(lengthscales).all() or not np.isfinite(variance) or np.any(lengthscales <= 0):
        raise ValueError("Kernel parameters overflow their physical representation.")
    differences = (x1[:, None, :] - x2[None, :, :]) / lengthscales
    distances2 = np.sum(differences * differences, axis=-1)
    root5_distance = np.sqrt(5.0 * distances2)
    decay = np.exp(-root5_distance)
    covariance = variance * (1.0 + root5_distance + 5.0 * distances2 / 3.0) * decay
    if not gradients:
        return covariance
    grad = np.empty((*covariance.shape, 3), dtype=np.float64)
    grad[..., :2] = ((variance * (5.0 / 3.0) * (1.0 + root5_distance) * decay)[..., None]
                    * differences * differences)
    grad[..., 2] = covariance
    return covariance, grad


def negative_log_marginal_likelihood(log_parameters, x, y, noise_variance, jitter):
    """NumPy reference NLL and gradient, retained for numerical parity checks."""
    x = _inputs(x)
    y = np.asarray(y, dtype=np.float64)
    if y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError("A GP training target must be a finite vector matching X.")
    if not np.isfinite(noise_variance) or noise_variance < 0 or not np.isfinite(jitter) or jitter <= 0:
        raise ValueError("GP noise must be nonnegative and numerical jitter positive.")
    covariance, gradient = matern52_kernel(x, x, log_parameters, gradients=True)
    covariance.flat[:: len(x) + 1] += noise_variance + jitter
    factor = cho_factor(covariance, lower=True, check_finite=False)
    alpha = cho_solve(factor, y, check_finite=False)
    nll = (0.5 * np.dot(y, alpha) + np.log(np.diag(factor[0])).sum()
           + 0.5 * len(x) * math.log(2.0 * math.pi))
    inverse = cho_solve(factor, np.eye(len(x)), check_finite=False)
    sensitivity = inverse - np.outer(alpha, alpha)
    nll_gradient = 0.5 * np.einsum("ij,ijk->k", sensitivity, gradient)
    return float(nll), nll_gradient


def resolve_device(device="auto"):
    """Resolve execution explicitly; automatic selection uses logical CUDA 0.

    An explicitly requested CUDA device is never silently replaced by CPU.
    CUDA_VISIBLE_DEVICES retains its normal Torch meaning.
    """
    if device is None or device == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    try:
        selected = torch.device(device)
    except (TypeError, RuntimeError, ValueError) as error:
        raise ValueError(f"Invalid GP device: {device!r}.") from error
    if selected.type not in ("cpu", "cuda"):
        raise ValueError("GP device must be 'auto', 'cpu', or 'cuda:N'.")
    if selected.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested for the GP, but Torch cannot access CUDA.")
        index = 0 if selected.index is None else selected.index
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {index} does not exist; Torch sees {torch.cuda.device_count()} device(s).")
        selected = torch.device("cuda", index)
    elif selected.index is not None:
        raise ValueError("Use 'cpu' without a device index.")
    return selected


@contextmanager
def _exact_settings():
    """Disable approximate GP solves/root decompositions for this small dataset."""
    with ExitStack() as stack:
        stack.enter_context(gpytorch.settings.max_cholesky_size(1000000))
        stack.enter_context(gpytorch.settings.fast_computations(
            covar_root_decomposition=False, log_prob=False, solves=False))
        stack.enter_context(gpytorch.settings.fast_pred_var(False))
        stack.enter_context(gpytorch.settings.min_variance(double_value=0.0))
        yield


class _FixedNoiseWithJitter(gpytorch.likelihoods.FixedNoiseGaussianLikelihood):
    """Keep physical observation noise and numerical diagonal jitter separate.

    Jitter enters the training covariance once, as in the NumPy reference.
    Neither contribution is included in latent test-point uncertainties.
    """

    def __init__(self, noise, jitter):
        with gpytorch.settings.min_fixed_noise(double_value=0.0):
            super().__init__(noise=noise, learn_additional_noise=False)
        self.numerical_jitter = float(jitter)

    def _shaped_noise_covar(self, base_shape, *params, **kwargs):
        return super()._shaped_noise_covar(base_shape, *params, **kwargs).add_jitter(self.numerical_jitter)


class _ExactOutputGP(gpytorch.models.ExactGP):
    """One standardized stencil output with positive exp-transformed parameters."""

    def __init__(self, x, y, noise_variance, jitter, log_parameters):
        noise = torch.full_like(y, float(noise_variance))
        likelihood = _FixedNoiseWithJitter(noise, jitter)
        super().__init__(x, y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        length_constraint = gpytorch.constraints.Positive(transform=torch.exp, inv_transform=torch.log)
        variance_constraint = gpytorch.constraints.Positive(transform=torch.exp, inv_transform=torch.log)
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=2,
                                         lengthscale_constraint=length_constraint),
            outputscale_constraint=variance_constraint)
        self.to(device=x.device, dtype=torch.float64)
        self.set_log_parameters(log_parameters)

    def set_log_parameters(self, values):
        values = torch.as_tensor(values, device=self.train_targets.device, dtype=torch.float64)
        with torch.no_grad():
            self.covar_module.base_kernel.raw_lengthscale.copy_(values[:2].reshape(1, 2))
            self.covar_module.raw_outputscale.copy_(values[2])
        self.prediction_strategy = None

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


def _gpytorch_objective(gp, log_parameters):
    """Exact summed NLL and derivatives with respect to physical log parameters."""
    gp.train()
    gp.likelihood.train()
    gp.set_log_parameters(log_parameters)
    gp.zero_grad(set_to_none=True)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(gp.likelihood, gp)
    with _exact_settings():
        # ExactMarginalLogLikelihood averages over observations. Preserve the
        # original summed objective and hence the existing ftol/gtol scales.
        loss = -mll(gp(*gp.train_inputs), gp.train_targets) * len(gp.train_targets)
        loss.backward()
    derivatives = torch.cat((gp.covar_module.base_kernel.raw_lengthscale.grad.reshape(-1),
                             gp.covar_module.raw_outputscale.grad.reshape(1)))
    return float(loss.detach().cpu()), derivatives.detach().cpu().numpy().copy()


class GPStencilModel:
    """Five independent exact GPs with frozen initial training normalization.

    Fit uses the complete conditioning set each time. A false mask entry may
    contain NaN; a true entry must always contain a finite observation. Every
    output needs at least one observation. Inputs are normalized to [0, 1]
    using fixed physical bounds, never using validation or evolving samples.
    """

    def __init__(self, input_bounds=DEFAULT_INPUT_BOUNDS, config=None, device="auto"):
        bounds = np.asarray(input_bounds, dtype=np.float64)
        if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 1] <= bounds[:, 0]):
            raise ValueError("input_bounds must contain two finite increasing [lower, upper] pairs.")
        self.input_bounds = bounds.copy()
        self.config = validate_config(config)
        self.device = resolve_device(device)
        self.target_mean = None
        self.target_scale = None
        self.log_parameters = None
        self.X = None
        self.Y = None
        self.mask = None
        self.fit_summary = None
        self._posteriors = None

    @property
    def backend_metadata(self):
        return {"backend": "gpytorch", "device": str(self.device), "dtype": "float64",
                "torch_version": str(torch.__version__), "gpytorch_version": str(gpytorch.__version__)}

    @property
    def is_fitted(self):
        return self._posteriors is not None

    def normalize_inputs(self, x):
        values = _inputs(x, allow_empty=True)
        return ((values - self.input_bounds[:, 0])
                / (self.input_bounds[:, 1] - self.input_bounds[:, 0]))

    def fit(self, X, Y, mask=None, *, refit=True, seed=9302):
        """Condition on X/Y and optionally fit kernels, warm-starting past fits.

        n_restarts counts *additional* randomized starts beyond the first
        initial/warm start. Each output keeps the best finite likelihood,
        including its initial parameters if optimization does not improve it.
        Target means/scales are fitted once, from the initial training labels.
        """
        X = _inputs(X)
        Y = np.asarray(Y, dtype=np.float64)
        if Y.shape != (len(X), 5):
            raise ValueError("GP stencil targets must have shape [N, 5].")
        if mask is None:
            mask = np.ones(Y.shape, dtype=bool)
        else:
            mask = np.asarray(mask)
            if mask.shape != Y.shape or mask.dtype != np.bool_:
                raise ValueError("GP target mask must be a boolean [N, 5] array.")
        if not np.isfinite(Y[mask]).all() or np.isinf(Y).any():
            raise ValueError("Observed GP targets must be finite; only masked targets may be NaN.")
        if not mask.any(axis=0).all():
            raise ValueError("Each GP output needs at least one observed training label.")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("GP seed must be a nonnegative integer.")
        if not isinstance(refit, (bool, np.bool_)):
            raise ValueError("refit must be boolean.")
        # Validate fully before replacing an already fitted conditioning set.
        if self.target_mean is None:
            self.target_mean = np.array([Y[mask[:, j], j].mean() for j in range(5)])
            raw_scale = np.array([Y[mask[:, j], j].std() for j in range(5)])
            self.target_scale = np.where(raw_scale > self.config["target_scale_floor"], raw_scale, 1.0)
        if (self.target_mean.shape != (5,) or self.target_scale.shape != (5,)
                or not np.isfinite(self.target_mean).all() or not np.isfinite(self.target_scale).all()
                or np.any(self.target_scale <= 0)):
            raise ValueError("Frozen target normalization must contain five finite positive scales.")
        normalized_X = self.normalize_inputs(X)
        standardized_Y = (Y - self.target_mean) / self.target_scale
        length_bounds = np.log(self.config["lengthscale_bounds"])
        variance_bounds = np.log(self.config["variance_bounds"])
        bounds = [tuple(length_bounds), tuple(length_bounds), tuple(variance_bounds)]
        lower, upper = np.array(bounds).T
        if self.log_parameters is None:
            initial = np.log([self.config["initial_lengthscale"], self.config["initial_lengthscale"],
                              self.config["initial_variance"]])
            parameters = np.repeat(initial[None, :], 5, axis=0)
        else:
            parameters = np.asarray(self.log_parameters, dtype=np.float64).copy()
            if parameters.shape != (5, 3) or not np.isfinite(parameters).all():
                raise ValueError("Existing GP parameters must have shape [5, 3] and be finite.")
            if np.any(parameters < lower) or np.any(parameters > upper):
                raise ValueError("Existing GP parameters lie outside configured bounds.")
        generator = np.random.default_rng(int(seed))
        output_summaries = []
        posteriors = []
        for j in range(5):
            xj, yj = normalized_X[mask[:, j]], standardized_Y[mask[:, j], j]
            gp = _ExactOutputGP(torch.as_tensor(xj, dtype=torch.float64, device=self.device),
                                torch.as_tensor(yj, dtype=torch.float64, device=self.device),
                                self.config["noise_variance"], self.config["jitter"], parameters[j])
            objective = lambda theta: _gpytorch_objective(gp, theta)
            initial_nll = objective(parameters[j])[0]
            best_parameters, best_nll = parameters[j].copy(), initial_nll
            attempts = []
            starts = [parameters[j].copy()]
            if refit:
                starts.extend(generator.uniform(lower, upper) for _ in range(self.config["n_restarts"]))
                for start in starts:
                    result = minimize(objective, start, method="L-BFGS-B", jac=True, bounds=bounds,
                                      options={"maxiter": self.config["maxiter"],
                                               "ftol": self.config["ftol"], "gtol": self.config["gtol"]})
                    finite = bool(np.isfinite(result.fun) and np.isfinite(result.x).all())
                    attempts.append({"success": bool(result.success), "status": int(result.status),
                                     "message": str(result.message), "iterations": int(result.nit),
                                     "nll": float(result.fun) if finite else None})
                    if finite and result.fun < best_nll:
                        best_parameters, best_nll = result.x.copy(), float(result.fun)
            parameters[j] = best_parameters
            gp.set_log_parameters(best_parameters)
            gp.eval()
            gp.likelihood.eval()
            posteriors.append(gp)
            output_summaries.append({"name": OUTPUT_NAMES[j], "observations": int(len(xj)),
                                     "initial_nll": initial_nll, "nll": best_nll,
                                     "lengthscales": np.exp(best_parameters[:2]).tolist(),
                                     "variance": float(np.exp(best_parameters[2])), "attempts": attempts})
        self.X, self.Y, self.mask = X.copy(), Y.copy(), mask.copy()
        self.log_parameters = parameters
        self._posteriors = posteriors
        self.fit_summary = {"refit": bool(refit), "seed": int(seed), "designs": int(len(X)),
                            "outputs": output_summaries, "noise_variance": self.config["noise_variance"],
                            "jitter": self.config["jitter"], "target_mean": self.target_mean.tolist(),
                            "target_scale": self.target_scale.tolist(), **self.backend_metadata}
        return deepcopy(self.fit_summary)

    def predict(self, X, return_std=True):
        """Return physical-target means and latent stds, both [N, 5].

        Std describes uncertainty in the latent function, excluding the fixed
        observation noise and numerical jitter. The five output marginals are
        independent at a geometry; candidate geometries are not sampled here.
        """
        result = self.predict_torch(X, return_std=return_std)
        if return_std:
            return tuple(value.detach().cpu().numpy() for value in result)
        return result.detach().cpu().numpy()

    def predict_torch(self, X, return_std=True):
        """Return float64 posterior moments on the selected device.

        Physical ROC inputs may be NumPy arrays or Torch tensors. Uncertainty
        is latent, with both observation noise and training jitter excluded.
        """
        if not self.is_fitted:
            raise ValueError("Fit or load the GP before prediction.")
        X = torch.as_tensor(X, dtype=torch.float64, device=self.device)
        if X.ndim != 2 or X.shape[1] != 2 or not bool(torch.isfinite(X).all()):
            raise ValueError("GP inputs must be a finite [N, 2] array.")
        bounds = torch.as_tensor(self.input_bounds, dtype=torch.float64, device=self.device)
        X = (X - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
        target_mean = torch.as_tensor(self.target_mean, dtype=torch.float64, device=self.device)
        target_scale = torch.as_tensor(self.target_scale, dtype=torch.float64, device=self.device)
        means = torch.empty((len(X), 5), dtype=torch.float64, device=self.device)
        stds = torch.empty_like(means) if return_std else None
        batch_size = self.config["prediction_batch_size"]
        with torch.no_grad(), _exact_settings(), gpytorch.settings.debug(False):
            for j, gp in enumerate(self._posteriors):
                for begin in range(0, len(X), batch_size):
                    end = min(begin + batch_size, len(X))
                    posterior = gp(X[begin:end])
                    means[begin:end, j] = target_mean[j] + target_scale[j] * posterior.mean
                    if return_std:
                        variance = posterior.lazy_covariance_matrix.diagonal(dim1=-2, dim2=-1)
                        tolerance = 1e-8 * max(1.0, float(np.exp(self.log_parameters[j, 2])))
                        if bool(torch.any(variance < -tolerance)):
                            raise FloatingPointError("GP posterior variance became substantially negative.")
                        stds[begin:end, j] = target_scale[j] * variance.clamp_min(0).sqrt()
        if not bool(torch.isfinite(means).all()) or (return_std and not bool(torch.isfinite(stds).all())):
            raise FloatingPointError("GP posterior contains nonfinite predictions.")
        return (means, stds) if return_std else means
