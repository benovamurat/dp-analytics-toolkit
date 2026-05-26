"""DP histogram via per-bucket Laplace noise.

For a histogram query where each user contributes to at most one bucket,
the L1 sensitivity of the count vector is 1, so adding Laplace(1/epsilon)
noise independently to each bucket count satisfies epsilon-DP for the
entire histogram. If users can contribute to multiple buckets, scale the
noise by the contribution bound.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dp_analytics.mechanisms.laplace import laplace_noise

__all__ = ["dp_histogram"]


def dp_histogram(
    values: np.ndarray | list,
    epsilon: float,
    bins: list | np.ndarray | None = None,
    sensitivity: float = 1.0,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Release a noisy histogram of categorical values under epsilon-DP.

    Parameters
    ----------
    values : array-like
        Per-user category labels. Each user contributes one row.
    epsilon : float
        Total privacy budget for the histogram release.
    bins : array-like, optional
        Explicit ordered list of bucket labels. If None, use the sorted
        unique values from ``values``.
    sensitivity : float
        L1 sensitivity, typically 1 if each user contributes to exactly
        one bucket. Increase if users contribute to multiple buckets.
    rng : numpy.random.Generator, optional

    Returns
    -------
    DataFrame with columns ``bucket``, ``true_count``, ``noisy_count``,
    ``released_count`` (where ``released_count`` is the noisy count
    clipped at 0 and rounded to the nearest non-negative integer).
    """
    arr = np.asarray(values)
    if bins is None:
        bins_arr = np.sort(pd.unique(arr))
    else:
        bins_arr = np.asarray(bins)
    if len(bins_arr) == 0:
        raise ValueError("bins must be non-empty")
    # True counts per bucket.
    series = pd.Series(arr)
    counts = series.value_counts().reindex(bins_arr, fill_value=0).astype(float)
    scale = float(sensitivity) / float(epsilon)
    noise = laplace_noise(scale, size=len(bins_arr), rng=rng)
    noisy = counts.values + noise
    released = np.maximum(np.round(noisy), 0.0).astype(int)
    return pd.DataFrame(
        {
            "bucket": bins_arr,
            "true_count": counts.values.astype(int),
            "noisy_count": noisy,
            "released_count": released,
        }
    )
