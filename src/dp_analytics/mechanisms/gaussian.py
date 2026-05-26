"""Gaussian mechanism with classic (epsilon, delta)-DP calibration.

The Gaussian mechanism adds noise ``N(0, sigma^2 * I)`` to a vector-valued
query with L2 sensitivity ``Delta_2``. The classic calibration

    sigma >= Delta_2 * sqrt(2 * ln(1.25 / delta)) / epsilon

guarantees (epsilon, delta)-DP for epsilon in (0, 1]. For tighter analysis
across many compositions, see :mod:`dp_analytics.accounting.rdp`.

References
----------
Dwork, Roth (2014). The Algorithmic Foundations of Differential Privacy.
Mironov (2017). Renyi Differential Privacy.
"""

from __future__ import annotations

import math
import numpy as np

__all__ = [
    "gaussian_sigma_classic",
    "gaussian_mechanism",
]


def gaussian_sigma_classic(
    sensitivity: float, epsilon: float, delta: float
) -> float:
    """Classic Gaussian-mechanism sigma for (epsilon, delta)-DP.

    sigma = sensitivity * sqrt(2 * ln(1.25 / delta)) / epsilon

    Valid for ``epsilon`` in ``(0, 1]``. For larger epsilon, the bound is
    loose; use an RDP-based calibration for tightness.
    """
    if sensitivity <= 0:
        raise ValueError(f"sensitivity must be positive, got {sensitivity}")
    if not (0 < epsilon):
        raise ValueError(f"epsilon must be positive, got {epsilon}")
    if not (0 < delta < 1):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    return float(sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon)


def gaussian_mechanism(
    true_value: float | np.ndarray,
    sensitivity: float,
    epsilon: float | None = None,
    delta: float | None = None,
    sigma: float | None = None,
    rng: np.random.Generator | None = None,
) -> float | np.ndarray:
    """Release a noisy version of ``true_value`` under Gaussian noise.

    Either provide ``sigma`` directly, or provide ``epsilon`` and ``delta``
    to derive sigma via the classic calibration. ``sensitivity`` is the L2
    sensitivity of the query.

    Parameters
    ----------
    true_value : float or ndarray
    sensitivity : float
        L2 sensitivity ``Delta_2``.
    epsilon, delta : float, optional
        Privacy parameters. Required if ``sigma`` not given.
    sigma : float, optional
        Noise standard deviation. If given, overrides ``epsilon``/``delta``.
    rng : numpy.random.Generator, optional
    """
    if sigma is None:
        if epsilon is None or delta is None:
            raise ValueError(
                "either sigma, or both epsilon and delta, must be provided"
            )
        sigma = gaussian_sigma_classic(sensitivity, epsilon, delta)
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    if rng is None:
        rng = np.random.default_rng()
    arr = np.asarray(true_value, dtype=float)
    noise = rng.normal(loc=0.0, scale=sigma, size=arr.shape if arr.shape else None)
    out = arr + noise
    if arr.shape == ():
        return float(out)
    return out
