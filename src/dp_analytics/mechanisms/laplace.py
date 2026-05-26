"""Laplace mechanism for counts, sums, and means.

The Laplace mechanism perturbs a real-valued query output by additive noise
drawn from a Laplace distribution with scale ``b = sensitivity / epsilon``.
This satisfies pure epsilon-differential privacy.

Reference
---------
Dwork, McSherry, Nissim, Smith (2006). Calibrating Noise to Sensitivity in
Private Data Analysis. TCC 2006.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "laplace_scale",
    "laplace_noise",
    "laplace_count",
    "laplace_sum",
    "laplace_mean",
]


def _check_eps(epsilon: float) -> None:
    if epsilon <= 0 or not np.isfinite(epsilon):
        raise ValueError(f"epsilon must be a positive finite number, got {epsilon}")


def _check_sensitivity(sensitivity: float) -> None:
    if sensitivity <= 0 or not np.isfinite(sensitivity):
        raise ValueError(
            f"sensitivity must be a positive finite number, got {sensitivity}"
        )


def laplace_scale(sensitivity: float, epsilon: float) -> float:
    """Return the Laplace noise scale b = sensitivity / epsilon."""
    _check_eps(epsilon)
    _check_sensitivity(sensitivity)
    return float(sensitivity) / float(epsilon)


def laplace_noise(
    scale: float,
    size: int | tuple[int, ...] = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Draw Laplace noise with the given scale.

    Parameters
    ----------
    scale : float
        The Laplace scale parameter ``b``. Variance is ``2 * b^2``.
    size : int or tuple of ints
        Output shape.
    rng : numpy.random.Generator, optional
        Random generator. If ``None``, uses ``np.random.default_rng()``.
    """
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    if rng is None:
        rng = np.random.default_rng()
    return rng.laplace(loc=0.0, scale=scale, size=size)


def laplace_count(
    true_count: float,
    epsilon: float,
    sensitivity: float = 1.0,
    rng: np.random.Generator | None = None,
) -> float:
    """Release a noisy count under epsilon-DP via the Laplace mechanism.

    For a counting query whose result changes by at most ``sensitivity``
    when a single record is added or removed (typically 1), draw
    Laplace(0, sensitivity / epsilon) and add to the true count.
    """
    scale = laplace_scale(sensitivity, epsilon)
    noise = laplace_noise(scale, size=1, rng=rng)[0]
    return float(true_count + noise)


def laplace_sum(
    values: np.ndarray | list,
    epsilon: float,
    lower: float,
    upper: float,
    rng: np.random.Generator | None = None,
) -> float:
    """Release a noisy sum of bounded per-record contributions.

    Each individual contribution is clipped to ``[lower, upper]``.
    The L1 sensitivity of the clipped sum is ``upper - lower``, so we
    add Laplace(0, (upper - lower) / epsilon).

    Parameters
    ----------
    values : array-like
        Per-record values to sum.
    epsilon : float
        Privacy budget for this query.
    lower, upper : float
        Bounds on a single record's contribution. ``lower < upper``.
    rng : numpy.random.Generator, optional
    """
    if lower >= upper:
        raise ValueError(f"lower < upper required, got lower={lower}, upper={upper}")
    arr = np.clip(np.asarray(values, dtype=float), lower, upper)
    sensitivity = float(upper - lower)
    scale = laplace_scale(sensitivity, epsilon)
    noise = laplace_noise(scale, size=1, rng=rng)[0]
    return float(arr.sum() + noise)


def laplace_mean(
    values: np.ndarray | list,
    epsilon: float,
    lower: float,
    upper: float,
    n_known: int | None = None,
    rng: np.random.Generator | None = None,
) -> float:
    """Release a noisy mean of bounded per-record contributions.

    If ``n_known`` is provided, the denominator is public and only the
    numerator needs noise: spend the full epsilon on the noisy sum and
    divide by the known ``n``. If ``n_known`` is None, split the budget
    equally between sum and count.

    Parameters
    ----------
    values : array-like
    epsilon : float
    lower, upper : float
        Per-record clipping bounds.
    n_known : int, optional
        Public denominator. If known, use the full budget on the sum.
    rng : numpy.random.Generator, optional
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("values must be non-empty")
    if n_known is not None:
        if n_known <= 0:
            raise ValueError(f"n_known must be positive, got {n_known}")
        noisy_sum = laplace_sum(arr, epsilon, lower, upper, rng=rng)
        return float(noisy_sum / n_known)
    eps_sum = epsilon / 2.0
    eps_cnt = epsilon / 2.0
    noisy_sum = laplace_sum(arr, eps_sum, lower, upper, rng=rng)
    noisy_n = laplace_count(arr.size, eps_cnt, sensitivity=1.0, rng=rng)
    noisy_n = max(noisy_n, 1.0)
    return float(noisy_sum / noisy_n)
