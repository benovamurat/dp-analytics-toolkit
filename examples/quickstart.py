"""Quickstart: DP count and DP mean over synthetic events at epsilon=1.0.

Generates a long-format event table, releases two queries under
epsilon = 1.0 each, and shows the empirical error against the true
non-private answer.
"""

from __future__ import annotations

import numpy as np

from dp_analytics import (
    generate_synthetic_events,
    laplace_count,
    laplace_mean,
    BasicComposition,
)


def main() -> None:
    rng = np.random.default_rng(2024)
    events = generate_synthetic_events(n_users=5000, avg_sessions_per_user=4.0, seed=42)
    print(f"Generated {len(events):,} synthetic session events from "
          f"{events['user_id'].nunique():,} users.")
    print()

    budget = BasicComposition()

    # Query 1: noisy count of premium-feature openings.
    true_premium_count = int(events["opened_premium_feature"].sum())
    eps_count = 1.0
    noisy_premium = laplace_count(true_premium_count, epsilon=eps_count, rng=rng)
    budget.spend(eps_count, label="count_premium_opens")
    rel_err_count = abs(noisy_premium - true_premium_count) / max(true_premium_count, 1) * 100
    print(f"Premium-feature opens")
    print(f"  true count        : {true_premium_count}")
    print(f"  noisy count (eps=1): {noisy_premium:.2f}")
    print(f"  relative error    : {rel_err_count:.3f}%")
    print()

    # Query 2: noisy mean session duration, clipped per session to [0, 60].
    true_mean_duration = float(events["duration_minutes"].mean())
    eps_mean = 1.0
    noisy_mean = laplace_mean(
        events["duration_minutes"].values,
        epsilon=eps_mean,
        lower=0.0,
        upper=60.0,
        n_known=len(events),
        rng=rng,
    )
    budget.spend(eps_mean, label="mean_duration")
    rel_err_mean = abs(noisy_mean - true_mean_duration) / max(true_mean_duration, 1e-9) * 100
    print(f"Mean session duration (minutes)")
    print(f"  true mean        : {true_mean_duration:.4f}")
    print(f"  noisy mean (eps=1): {noisy_mean:.4f}")
    print(f"  relative error   : {rel_err_mean:.3f}%")
    print()

    print(f"Cumulative budget after 2 queries: {budget}")


if __name__ == "__main__":
    main()
