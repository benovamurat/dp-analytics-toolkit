"""DP top-k via the report-noisy-max mechanism.

The exponential mechanism with utility = count and sensitivity 1 reduces,
in the Laplace-noise variant, to: add Laplace(2k/epsilon) noise to each
bucket count and report the k largest noisy counts. This satisfies
epsilon-DP. (The factor 2 reflects the privacy cost of selecting an
index rather than releasing a single noisy count; standard report-noisy-
max with Gumbel noise can shave the factor of 2, but the Laplace version
is the simpler textbook recipe.)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dp_analytics.mechanisms.laplace import laplace_noise

__all__ = ["dp_topk"]


def dp_topk(
    values: np.ndarray | list,
    epsilon: float,
    k: int,
    candidates: list | np.ndarray | None = None,
    sensitivity: float = 1.0,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Release the top-k items by noisy count under epsilon-DP.

    Parameters
    ----------
    values : array-like
        Per-user category labels.
    epsilon : float
        Privacy budget for the top-k release.
    k : int
        Number of top items to return.
    candidates : array-like, optional
        Candidate label set. If None, use sorted unique values.
    sensitivity : float
        L1 sensitivity of per-bucket count, typically 1.
    rng : numpy.random.Generator, optional

    Returns
    -------
    DataFrame with columns ``rank``, ``bucket``, ``noisy_count``, ordered
    from largest to smallest noisy count.
    """
    if k <= 0:
        raise ValueError(f"k must be > 0, got {k}")
    arr = np.asarray(values)
    if candidates is None:
        cand = np.sort(pd.unique(arr))
    else:
        cand = np.asarray(candidates)
    if len(cand) == 0:
        raise ValueError("candidates must be non-empty")
    if k > len(cand):
        raise ValueError(f"k={k} exceeds candidate count {len(cand)}")

    counts = (
        pd.Series(arr).value_counts().reindex(cand, fill_value=0).astype(float).values
    )
    # Report-noisy-max with Laplace noise: scale = 2 * k * sensitivity / epsilon
    # because we're selecting k items rather than releasing all of them.
    scale = 2.0 * float(k) * float(sensitivity) / float(epsilon)
    noisy_counts = counts + laplace_noise(scale, size=len(cand), rng=rng)
    order = np.argsort(-noisy_counts)[:k]
    return pd.DataFrame(
        {
            "rank": np.arange(1, k + 1),
            "bucket": cand[order],
            "noisy_count": noisy_counts[order],
        }
    )
