"""Information gain about binned optimizer locations from paired radius queries."""

import numpy as np
from scipy.special import xlogy


def _positive_integer(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or value < 1):
        raise ValueError(f"{name} must be a positive integer.")


def score_queries(
    minima, predicted_log_radii, *, radius_error_scale, bin_width_m=25.0,
    seed=9302, n_fantasies=8, chunk_size=16, fantasy_noise=None,
):
    """Estimate information gain in nats for each candidate geometry.

    Each posterior function draw contributes one ROC minimum in ``minima``
    with shape ``(draws, 2)`` and a joint prediction for every query in
    ``predicted_log_radii`` with shape ``(draws, candidates, 2)``. Minimum
    locations are grouped in square ROC bins anchored at zero metres.

    Each hypothetical paired log-radius measurement is centered at one
    draw's prediction and perturbed by independent Gaussian noise with the
    two strictly positive bandwidths in ``radius_error_scale``. The same
    standard-normal perturbations apply to every candidate and mixture
    component. Pass a finite ``(fantasies, 2)`` array as ``fantasy_noise``
    to supply those perturbations explicitly.
    """
    minima = np.asarray(minima, dtype=np.float64)
    predictions = np.asarray(predicted_log_radii, dtype=np.float64)
    scale = np.asarray(radius_error_scale, dtype=np.float64)
    if minima.ndim != 2 or minima.shape[1] != 2 or not len(minima) or not np.isfinite(minima).all():
        raise ValueError("Minimum locations must have finite shape (draws, 2) with at least one draw.")
    if (predictions.ndim != 3 or predictions.shape[0] != len(minima)
            or predictions.shape[2] != 2 or not np.isfinite(predictions).all()):
        raise ValueError("Log-radius predictions must have finite shape (draws, candidates, 2).")
    if scale.shape != (2,) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Both log-radius error scales must be finite and positive.")
    if not np.isscalar(bin_width_m) or not np.isfinite(bin_width_m) or bin_width_m <= 0:
        raise ValueError("The ROC bin width must be finite and positive.")
    _positive_integer(chunk_size, "chunk_size")
    if fantasy_noise is None:
        _positive_integer(n_fantasies, "n_fantasies")
        noise = np.random.default_rng(seed).standard_normal((n_fantasies, 2))
    else:
        noise = np.asarray(fantasy_noise, dtype=np.float64)
        if noise.ndim != 2 or noise.shape[1] != 2 or not len(noise) or not np.isfinite(noise).all():
            raise ValueError("Fantasy noise must have finite shape (fantasies, 2) with at least one fantasy.")

    _, groups, counts = np.unique(
        np.floor(minima / bin_width_m), axis=0, return_inverse=True, return_counts=True,
    )
    candidates = predictions.shape[1]
    if len(counts) == 1 or not candidates:
        return np.zeros(candidates, dtype=np.float64)
    prior = counts / len(minima)
    prior_entropy = -xlogy(prior, prior).sum()
    order = np.argsort(groups, kind="stable")
    starts = np.r_[0, np.cumsum(counts[:-1])]

    scores = np.empty(candidates, dtype=np.float64)
    for start in range(0, candidates, chunk_size):
        stop = min(start + chunk_size, candidates)
        centers = predictions[order, start:stop].transpose(1, 0, 2)
        # Within each candidate, the pairwise axes index the draw that generated
        # the observation and the draw whose likelihood is being evaluated.
        offsets = (centers[:, :, None, :] - centers[:, None, :, :]) / scale
        residual = offsets[:, :, None, :, :] + noise[None, None, :, None, :]
        log_likelihood = -0.5 * np.einsum("...i,...i->...", residual, residual)
        log_likelihood -= log_likelihood.max(axis=-1, keepdims=True)
        likelihood = np.exp(log_likelihood)
        bin_mass = np.add.reduceat(likelihood, starts, axis=-1)
        posterior = bin_mass / bin_mass.sum(axis=-1, keepdims=True)
        entropy = -xlogy(posterior, posterior).sum(axis=-1)
        scores[start:stop] = prior_entropy - entropy.mean(axis=(1, 2))

    # Sampling and floating-point error can move the estimate outside its bounds.
    scores = np.clip(scores, 0.0, prior_entropy)
    scores[scores <= 16 * np.finfo(np.float64).eps * prior_entropy] = 0.0
    return scores
