"""Synthetic data generators for DP experiments.

These generators produce event-style and per-user telemetry tables that
mirror the shape of common product-analytics workloads: per-user session
counts, per-user binary opt-in flags, and per-user categorical attributes
(country, device, plan tier). They are intentionally messy: long-tailed
distributions, heterogeneous per-user activity, occasional outliers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "generate_synthetic_events",
    "generate_binary_telemetry",
    "generate_categorical_telemetry",
]


def generate_synthetic_events(
    n_users: int = 5000,
    avg_sessions_per_user: float = 4.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a long-format event table.

    Each row is one session. Per-user session counts follow a Poisson
    distribution. Session durations follow a heavy-tailed log-normal,
    clipped at one hour to keep the tail finite.

    Returns
    -------
    DataFrame with columns ``user_id``, ``session_id``, ``country``,
    ``device``, ``plan``, ``duration_minutes``, ``opened_premium_feature``.
    """
    rng = np.random.default_rng(seed)
    counts = rng.poisson(lam=avg_sessions_per_user, size=n_users).clip(min=0)
    rows = []
    countries = np.array(["US", "GB", "DE", "FR", "BR", "IN", "JP", "CA", "AU", "NL"])
    country_probs = np.array([0.31, 0.07, 0.08, 0.05, 0.09, 0.13, 0.06, 0.06, 0.05, 0.10])
    country_probs = country_probs / country_probs.sum()
    devices = np.array(["ios", "android", "web"])
    device_probs = np.array([0.42, 0.39, 0.19])
    plans = np.array(["free", "starter", "pro", "team"])
    plan_probs = np.array([0.61, 0.21, 0.13, 0.05])
    user_country = rng.choice(countries, size=n_users, p=country_probs)
    user_device = rng.choice(devices, size=n_users, p=device_probs)
    user_plan = rng.choice(plans, size=n_users, p=plan_probs)
    user_premium_propensity = rng.beta(a=2.0, b=8.0, size=n_users)
    for uid in range(n_users):
        n_sess = int(counts[uid])
        for sid in range(n_sess):
            dur = float(rng.lognormal(mean=2.3, sigma=0.85))
            dur = min(dur, 60.0)
            premium = bool(rng.random() < user_premium_propensity[uid] * 0.55)
            rows.append(
                {
                    "user_id": uid,
                    "session_id": f"u{uid}_s{sid}",
                    "country": user_country[uid],
                    "device": user_device[uid],
                    "plan": user_plan[uid],
                    "duration_minutes": dur,
                    "opened_premium_feature": int(premium),
                }
            )
    return pd.DataFrame(rows)


def generate_binary_telemetry(
    n_users: int = 10000,
    true_proportion: float = 0.27,
    seed: int = 17,
) -> np.ndarray:
    """Generate per-user binary opt-in flags drawn from a Bernoulli."""
    rng = np.random.default_rng(seed)
    return rng.binomial(n=1, p=true_proportion, size=n_users).astype(int)


def generate_categorical_telemetry(
    n_users: int = 5000,
    candidates: list[str] | None = None,
    weights: list[float] | None = None,
    seed: int = 99,
) -> tuple[list[str], dict[str, int]]:
    """Generate per-user categorical labels with known true frequencies.

    Returns
    -------
    values : list[str]
        Per-user label, length ``n_users``.
    true_counts : dict[str, int]
        Ground-truth counts per candidate.
    """
    rng = np.random.default_rng(seed)
    if candidates is None:
        candidates = [
            "emoji_smile",
            "emoji_heart",
            "emoji_thumbs_up",
            "emoji_fire",
            "emoji_clap",
            "emoji_pray",
            "emoji_eyes",
            "emoji_sparkles",
            "emoji_skull",
            "emoji_thinking",
        ]
    if weights is None:
        # Heavy-tailed: a few dominant items, long tail.
        raw = np.array([0.34, 0.21, 0.13, 0.09, 0.07, 0.05, 0.04, 0.03, 0.025, 0.015])
        raw = raw / raw.sum()
        weights = raw.tolist()
    weights_arr = np.asarray(weights, dtype=float)
    if len(weights_arr) != len(candidates):
        raise ValueError("candidates and weights must have the same length")
    weights_arr = weights_arr / weights_arr.sum()
    values = rng.choice(candidates, size=n_users, p=weights_arr).tolist()
    true_counts = {c: int(values.count(c)) for c in candidates}
    return values, true_counts
