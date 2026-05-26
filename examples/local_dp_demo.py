"""Local-DP demo: randomized response for a binary opt-in proportion,
plus simplified RAPPOR for a categorical emoji-frequency estimate.
"""

from __future__ import annotations

import numpy as np

from dp_analytics import (
    RAPPOR,
    estimate_proportion_rr,
    generate_binary_telemetry,
    randomize_binary,
)
from dp_analytics.data import generate_categorical_telemetry


def demo_rr() -> None:
    true_p = 0.27
    n_users = 50000
    eps_rr = 1.5
    raw_bits = generate_binary_telemetry(n_users=n_users, true_proportion=true_p, seed=7)
    noisy_bits = randomize_binary(raw_bits, epsilon=eps_rr, rng=np.random.default_rng(0))
    p_hat = estimate_proportion_rr(noisy_bits, epsilon=eps_rr)
    print("Randomized response (binary opt-in)")
    print(f"  true proportion         : {true_p:.4f}")
    print(f"  raw sample mean         : {raw_bits.mean():.4f}")
    print(f"  noisy report mean       : {noisy_bits.mean():.4f}")
    print(f"  debiased RR estimator   : {p_hat:.4f}")
    print(f"  estimator abs error     : {abs(p_hat - true_p):.4f}")
    print(f"  per-user epsilon        : {eps_rr}")
    print()


def demo_rappor() -> None:
    n_users = 30000
    values, true_counts = generate_categorical_telemetry(n_users=n_users, seed=3)
    rappor = RAPPOR(
        candidates=list(true_counts.keys()),
        num_bits=128,
        num_hashes=2,
        f=0.5,
    )
    rng = np.random.default_rng(11)
    reports = rappor.encode_batch(values, rng=rng)
    estimates = rappor.estimate(reports)
    print("Simplified RAPPOR (categorical frequency)")
    print(f"  per-bit epsilon         : {rappor.epsilon_per_bit:.4f}")
    print(f"  n_users                 : {n_users}")
    print(f"  {'candidate':<22} {'true':>8} {'estimate':>10} {'abs_err':>10}")
    for c in rappor.candidates:
        t = true_counts[c]
        e = estimates[c]
        print(f"  {c:<22} {t:>8d} {e:>10.1f} {abs(e - t):>10.1f}")


def main() -> None:
    demo_rr()
    demo_rappor()


if __name__ == "__main__":
    main()
