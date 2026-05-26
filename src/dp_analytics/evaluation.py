"""Evaluation utilities: accuracy-vs-epsilon and empirical-leakage audit.

The accuracy-vs-epsilon utility sweeps a privacy budget and measures
mean absolute / relative error of a chosen DP query over Monte Carlo
trials. It is the practical answer to "how much noise will I see at this
epsilon for my workload."

The empirical-leakage audit implements a membership-inference probe
inspired by the standard adversary in the DP-auditing literature
(Jagielski, Ullman, Oprea 2020): generate two neighboring datasets that
differ in a single canary record, repeatedly invoke the mechanism on
each, and use a likelihood-ratio statistic to estimate the empirical
epsilon achieved. A passing mechanism should produce empirical epsilon
no larger than the claimed bound. This is a lower bound on the true
leakage and is useful for catching implementation bugs.

References
----------
Jagielski, Ullman, Oprea (2020). Auditing Differentially Private
Machine Learning: How Private is Private SGD? NeurIPS.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

__all__ = [
    "accuracy_vs_epsilon",
    "empirical_leakage_audit",
    "AuditResult",
]


def accuracy_vs_epsilon(
    true_value: float,
    mechanism: Callable[[float, np.random.Generator], float],
    epsilons: np.ndarray | list,
    n_trials: int = 500,
    seed: int = 0,
) -> pd.DataFrame:
    """Sweep epsilon and report empirical noise summary statistics.

    Parameters
    ----------
    true_value : float
        The true (noise-free) answer.
    mechanism : callable (epsilon, rng) -> noisy_value
        Wrapper that takes ``epsilon`` and an RNG, returns a single
        noisy realization.
    epsilons : iterable of float
        Privacy budgets to evaluate.
    n_trials : int
        Number of Monte Carlo trials per epsilon.
    seed : int
        RNG seed for reproducibility.

    Returns
    -------
    DataFrame with columns ``epsilon``, ``mean_abs_error``,
    ``rmse``, ``mean_rel_error_pct``.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for eps in epsilons:
        errors = np.zeros(n_trials)
        for t in range(n_trials):
            noisy = mechanism(float(eps), rng)
            errors[t] = noisy - true_value
        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(errors ** 2)))
        denom = max(abs(true_value), 1.0)
        mre_pct = float(np.mean(np.abs(errors) / denom) * 100.0)
        rows.append(
            {
                "epsilon": float(eps),
                "mean_abs_error": mae,
                "rmse": rmse,
                "mean_rel_error_pct": mre_pct,
            }
        )
    return pd.DataFrame(rows)


@dataclass
class AuditResult:
    claimed_epsilon: float
    empirical_epsilon: float
    threshold: float
    fpr: float
    fnr: float
    n_trials: int
    passed: bool


def empirical_leakage_audit(
    mechanism_on_d0: Callable[[np.random.Generator], float],
    mechanism_on_d1: Callable[[np.random.Generator], float],
    claimed_epsilon: float,
    delta: float = 1e-6,
    n_trials: int = 2000,
    seed: int = 1,
) -> AuditResult:
    """Empirical lower bound on the epsilon leakage of a mechanism.

    Runs the mechanism many times on each of two neighboring datasets
    ``D0`` and ``D1`` (encapsulated by the two callables), then picks the
    decision threshold that maximizes the empirical epsilon under the
    Kairouz-Oh-Viswanath (2015) hypothesis-testing characterization:

        empirical_eps = max_t  log( max( P(out > t | D1) - delta, eps_floor)
                                / max( P(out > t | D0), eps_floor) )
        and symmetrically with D0 and D1 swapped.

    The reported ``empirical_epsilon`` is the larger of the two
    directions, and ``passed`` is True iff it does not exceed the
    claimed bound (within a small numerical tolerance).
    """
    if n_trials < 50:
        raise ValueError(f"n_trials should be >= 50, got {n_trials}")
    rng0 = np.random.default_rng(seed)
    rng1 = np.random.default_rng(seed + 1)
    samples0 = np.array([mechanism_on_d0(rng0) for _ in range(n_trials)], dtype=float)
    samples1 = np.array([mechanism_on_d1(rng1) for _ in range(n_trials)], dtype=float)
    # Candidate thresholds: union of the two sample sets, plus +/- inf-ish.
    grid = np.unique(np.concatenate([samples0, samples1]))
    if len(grid) > 200:
        # Subsample candidates for speed.
        idx = np.linspace(0, len(grid) - 1, 200).astype(int)
        grid = grid[idx]
    eps_floor = 1e-9
    best_eps = 0.0
    best_t = float(grid[0]) if len(grid) > 0 else 0.0
    best_fpr = 0.0
    best_fnr = 0.0
    for t in grid:
        p_above_d0 = float(np.mean(samples0 > t))
        p_above_d1 = float(np.mean(samples1 > t))
        # Direction A: ratio (P1 - delta) / P0
        num_a = max(p_above_d1 - delta, eps_floor)
        den_a = max(p_above_d0, eps_floor)
        eps_a = math.log(num_a / den_a)
        # Direction B: ratio (P0 - delta) / P1
        num_b = max(p_above_d0 - delta, eps_floor)
        den_b = max(p_above_d1, eps_floor)
        eps_b = math.log(num_b / den_b)
        eps_t = max(eps_a, eps_b)
        if eps_t > best_eps:
            best_eps = eps_t
            best_t = float(t)
            # FPR / FNR for the more-leaky direction.
            if eps_a >= eps_b:
                # Decision "above t -> guess D1". On D0 a false positive
                # is fraction above; on D1 a false negative is fraction
                # at-or-below.
                best_fpr = p_above_d0
                best_fnr = 1.0 - p_above_d1
            else:
                best_fpr = p_above_d1
                best_fnr = 1.0 - p_above_d0
    passed = best_eps <= claimed_epsilon + 1e-6
    return AuditResult(
        claimed_epsilon=float(claimed_epsilon),
        empirical_epsilon=float(max(best_eps, 0.0)),
        threshold=float(best_t),
        fpr=float(best_fpr),
        fnr=float(best_fnr),
        n_trials=int(n_trials),
        passed=bool(passed),
    )
