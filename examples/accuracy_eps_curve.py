"""Plot mean absolute error vs epsilon for a DP counting query.

Sweeps epsilon over a wide range and reports MAE under both Laplace and
Gaussian mechanisms. Saves a PNG to ``out/accuracy_vs_epsilon.png``.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np

from dp_analytics import (
    accuracy_vs_epsilon,
    laplace_count,
    gaussian_mechanism,
)


def main() -> None:
    true_value = 42173.0  # an awkward count to make the relative error meaningful
    epsilons = np.array([0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])

    lap_df = accuracy_vs_epsilon(
        true_value=true_value,
        mechanism=lambda eps, rng: laplace_count(true_value, epsilon=eps, rng=rng),
        epsilons=epsilons,
        n_trials=400,
        seed=11,
    )

    delta = 1e-6

    def gauss_release(eps: float, rng: np.random.Generator) -> float:
        return float(
            gaussian_mechanism(
                true_value=true_value,
                sensitivity=1.0,
                epsilon=min(eps, 1.0),  # classic sigma valid for eps in (0, 1]
                delta=delta,
                rng=rng,
            )
        )

    gauss_df = accuracy_vs_epsilon(
        true_value=true_value,
        mechanism=gauss_release,
        epsilons=epsilons,
        n_trials=400,
        seed=12,
    )

    print("Laplace mechanism:")
    print(lap_df.to_string(index=False))
    print()
    print("Gaussian mechanism (classic sigma, capped at eps <= 1):")
    print(gauss_df.to_string(index=False))

    os.makedirs("out", exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(lap_df["epsilon"], lap_df["mean_abs_error"], marker="o", label="Laplace")
    ax.plot(gauss_df["epsilon"], gauss_df["mean_abs_error"], marker="s", label="Gaussian (delta=1e-6)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("epsilon")
    ax.set_ylabel("mean absolute error (counts)")
    ax.set_title(f"DP counting query, true value = {int(true_value):,}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out_path = os.path.join("out", "accuracy_vs_epsilon.png")
    fig.savefig(out_path, dpi=120)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
