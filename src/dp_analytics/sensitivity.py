"""Sensitivity helpers: contribution bounding and clipping.

In differential privacy, the sensitivity of a query is the maximum change
in its output when a single individual is added or removed. Many product
analytics queries have unbounded raw sensitivity (a single user can
contribute arbitrarily large amounts) and must be bounded by clipping
per-user contributions before aggregation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "clip_contributions",
    "clip_user_contributions",
    "bounded_sensitivity",
]


def clip_contributions(
    values: np.ndarray | list,
    lower: float,
    upper: float,
) -> np.ndarray:
    """Clip an array of per-record contributions to ``[lower, upper]``.

    Returns a new ndarray; the input is not modified in place.
    """
    if lower >= upper:
        raise ValueError(f"lower < upper required, got lower={lower}, upper={upper}")
    return np.clip(np.asarray(values, dtype=float), lower, upper)


def clip_user_contributions(
    df: pd.DataFrame,
    user_col: str,
    value_col: str,
    max_per_user: int | None = None,
    lower: float | None = None,
    upper: float | None = None,
) -> pd.DataFrame:
    """Bound per-user contributions in a long-format event table.

    Two independent bounds are applied:

    1. Per-value clipping to ``[lower, upper]`` if both provided.
    2. Per-user row-count cap of ``max_per_user`` rows kept per user
       (oldest rows kept by index order); excess rows dropped.

    These together bound the L1 contribution of any single user to
    ``max_per_user * max(|lower|, |upper|)``.

    Parameters
    ----------
    df : DataFrame
        Long-format event table.
    user_col : str
        Column identifying the user.
    value_col : str
        Numeric value column.
    max_per_user : int, optional
        Maximum number of rows kept per user.
    lower, upper : float, optional
        Per-row value clipping bounds.
    """
    out = df.copy()
    if lower is not None and upper is not None:
        if lower >= upper:
            raise ValueError(
                f"lower < upper required, got lower={lower}, upper={upper}"
            )
        out[value_col] = np.clip(out[value_col].astype(float), lower, upper)
    if max_per_user is not None:
        if max_per_user <= 0:
            raise ValueError(
                f"max_per_user must be positive, got {max_per_user}"
            )
        out = out.groupby(user_col, group_keys=False).head(max_per_user)
    return out.reset_index(drop=True)


def bounded_sensitivity(
    lower: float,
    upper: float,
    max_per_user: int = 1,
    norm: str = "L1",
) -> float:
    """Compute the worst-case sensitivity of a clipped sum-style query.

    Parameters
    ----------
    lower, upper : float
        Per-row clipping bounds.
    max_per_user : int
        Maximum number of rows a single user contributes. Default 1.
    norm : {"L1", "L2"}
        Norm under which to compute the sensitivity.

    Returns
    -------
    float
        The per-user contribution bound.
    """
    if lower >= upper:
        raise ValueError(f"lower < upper required, got lower={lower}, upper={upper}")
    if max_per_user <= 0:
        raise ValueError(f"max_per_user must be positive, got {max_per_user}")
    row_max = float(max(abs(lower), abs(upper)))
    if norm.upper() == "L1":
        return max_per_user * row_max
    if norm.upper() == "L2":
        # L2 norm of a vector with at most max_per_user entries each bounded
        # by row_max is sqrt(max_per_user) * row_max in the worst case.
        return float(np.sqrt(max_per_user) * row_max)
    raise ValueError(f"norm must be 'L1' or 'L2', got {norm!r}")
