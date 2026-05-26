"""Advanced composition theorem (Dwork, Rothblum, Vadhan 2010).

For ``k`` ``(epsilon, delta)``-DP mechanisms run on the same data, the
composed release satisfies ``(epsilon', k * delta + delta')``-DP for any
``delta' > 0``, where

    epsilon' = sqrt(2 * k * ln(1 / delta')) * epsilon + k * epsilon * (e^epsilon - 1)

This is tighter than basic composition (which gives ``k * epsilon``) once
``k`` is moderately large, at the cost of an additional small ``delta'``.

Reference
---------
Dwork, Rothblum, Vadhan (2010). Boosting and Differential Privacy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["advanced_composition", "AdvancedCompositionResult"]


@dataclass
class AdvancedCompositionResult:
    epsilon_total: float
    delta_total: float
    epsilon_per_query: float
    delta_per_query: float
    k: int
    delta_prime: float


def advanced_composition(
    epsilon_per_query: float,
    delta_per_query: float,
    k: int,
    delta_prime: float,
) -> AdvancedCompositionResult:
    """Advanced composition for ``k`` (epsilon, delta)-DP queries.

    Parameters
    ----------
    epsilon_per_query : float
        Per-query epsilon, > 0.
    delta_per_query : float
        Per-query delta, >= 0.
    k : int
        Number of independent queries, >= 1.
    delta_prime : float
        Additional slack delta', > 0.

    Returns
    -------
    AdvancedCompositionResult
    """
    if epsilon_per_query <= 0:
        raise ValueError(f"epsilon_per_query must be > 0, got {epsilon_per_query}")
    if delta_per_query < 0:
        raise ValueError(f"delta_per_query must be >= 0, got {delta_per_query}")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if delta_prime <= 0 or delta_prime >= 1:
        raise ValueError(f"delta_prime must be in (0, 1), got {delta_prime}")

    term_a = math.sqrt(2.0 * k * math.log(1.0 / delta_prime)) * epsilon_per_query
    term_b = k * epsilon_per_query * (math.exp(epsilon_per_query) - 1.0)
    eps_total = term_a + term_b
    delta_total = k * delta_per_query + delta_prime
    return AdvancedCompositionResult(
        epsilon_total=float(eps_total),
        delta_total=float(delta_total),
        epsilon_per_query=float(epsilon_per_query),
        delta_per_query=float(delta_per_query),
        k=int(k),
        delta_prime=float(delta_prime),
    )
