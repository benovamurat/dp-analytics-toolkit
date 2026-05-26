"""Randomized response for binary attributes (Warner 1965; epsilon-LDP).

Each user holds a private bit ``b in {0, 1}`` (for example, "did the user
open the app today?"). Under randomized response with parameter
``p = e^epsilon / (e^epsilon + 1)``, the user reports the true bit with
probability ``p`` and the flipped bit with probability ``1 - p``. The
mechanism satisfies epsilon-local-DP: the likelihood ratio between
reporting ``0`` and reporting ``1`` is bounded by ``e^epsilon`` for any
true bit.

An unbiased estimator for the population proportion ``pi`` of true 1s,
from ``n`` noisy reports with mean ``y_bar``, is

    pi_hat = (y_bar + p - 1) / (2 * p - 1)

with variance approximately ``p * (1 - p) / (n * (2 * p - 1)^2)`` plus
the binomial term in pi.

References
----------
Warner (1965). Randomized Response: A Survey Technique for Eliminating
Evasive Answer Bias. JASA.
"""

from __future__ import annotations

import math
import numpy as np

__all__ = [
    "rr_probability",
    "randomize_binary",
    "estimate_proportion_rr",
]


def rr_probability(epsilon: float) -> float:
    """The truth-telling probability ``p = e^eps / (e^eps + 1)``."""
    if epsilon <= 0:
        raise ValueError(f"epsilon must be > 0, got {epsilon}")
    e = math.exp(epsilon)
    return float(e / (e + 1.0))


def randomize_binary(
    bits: np.ndarray | list,
    epsilon: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply randomized response to each bit independently.

    Parameters
    ----------
    bits : array-like of {0, 1}
    epsilon : float
        Per-user privacy budget.
    rng : numpy.random.Generator, optional

    Returns
    -------
    ndarray of {0, 1}, same shape as ``bits``.
    """
    arr = np.asarray(bits, dtype=int)
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError("bits must contain only 0/1 values")
    if rng is None:
        rng = np.random.default_rng()
    p = rr_probability(epsilon)
    keep = rng.random(arr.shape) < p
    return np.where(keep, arr, 1 - arr).astype(int)


def estimate_proportion_rr(
    noisy_bits: np.ndarray | list,
    epsilon: float,
) -> float:
    """Unbiased estimator of the population proportion of true 1s.

    pi_hat = (y_bar + p - 1) / (2 * p - 1)

    Returns the estimator without clipping; for reporting, clip to [0, 1].
    """
    arr = np.asarray(noisy_bits, dtype=float)
    if arr.size == 0:
        raise ValueError("noisy_bits must be non-empty")
    y_bar = float(arr.mean())
    p = rr_probability(epsilon)
    denom = 2.0 * p - 1.0
    # denom is strictly positive for epsilon > 0
    return float((y_bar + p - 1.0) / denom)
