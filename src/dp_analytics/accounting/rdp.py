"""Renyi Differential Privacy accountant (Mironov 2017).

A mechanism is ``(alpha, rho)``-RDP if the Renyi divergence of order
``alpha > 1`` between the output distributions on neighboring datasets is
at most ``rho``. RDP composes additively: ``k`` mechanisms each
``(alpha, rho)``-RDP compose to ``(alpha, k * rho)``-RDP. Converting back
to ``(epsilon, delta)``-DP at the end yields tighter bounds than advanced
composition for moderate-to-large ``k``.

For the Gaussian mechanism with noise standard deviation ``sigma`` and L2
sensitivity ``1``, the RDP guarantee is

    rho(alpha) = alpha / (2 * sigma^2)

For general L2 sensitivity ``Delta_2``, normalize by setting ``sigma' =
sigma / Delta_2``; equivalently ``rho(alpha) = alpha * Delta_2^2 / (2 *
sigma^2)``.

Conversion to (epsilon, delta)-DP: for any ``delta > 0``,

    epsilon(delta) = min over alpha > 1 of
        rho(alpha) + log((alpha - 1) / alpha) - log(delta * alpha) / (alpha - 1)

We use the simpler textbook form

    epsilon(delta) = min over alpha > 1 of
        rho(alpha) + log(1 / delta) / (alpha - 1)

which is the standard RDP-to-DP conversion (Mironov 2017, Prop. 3).

References
----------
Mironov (2017). Renyi Differential Privacy. CSF 2017.
Abadi, Chu, Goodfellow, McMahan, Mironov, Talwar, Zhang (2016).
Deep Learning with Differential Privacy. CCS 2016.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "gaussian_rdp",
    "RDPAccountant",
    "rdp_to_dp",
]


_DEFAULT_ORDERS: tuple[float, ...] = (
    1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0,
    12.0, 16.0, 20.0, 24.0, 32.0, 64.0, 128.0, 256.0,
)


def gaussian_rdp(sigma: float, sensitivity: float, alpha: float) -> float:
    """RDP of order ``alpha`` for the Gaussian mechanism.

    rho(alpha) = alpha * Delta_2^2 / (2 * sigma^2)
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    if sensitivity < 0:
        raise ValueError(f"sensitivity must be >= 0, got {sensitivity}")
    if alpha <= 1:
        raise ValueError(f"alpha must be > 1, got {alpha}")
    return float(alpha * (sensitivity ** 2) / (2.0 * sigma ** 2))


def rdp_to_dp(
    rdp_values: np.ndarray | list,
    orders: np.ndarray | list,
    delta: float,
) -> float:
    """Convert per-order RDP values to the tightest (epsilon, delta)-DP epsilon.

    epsilon = min over alpha of  rho(alpha) + log(1/delta) / (alpha - 1)
    """
    if not (0 < delta < 1):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    rdp_arr = np.asarray(rdp_values, dtype=float)
    ord_arr = np.asarray(orders, dtype=float)
    if rdp_arr.shape != ord_arr.shape:
        raise ValueError("rdp_values and orders must have the same shape")
    if np.any(ord_arr <= 1):
        raise ValueError("all orders must be > 1")
    eps_candidates = rdp_arr + math.log(1.0 / delta) / (ord_arr - 1.0)
    return float(np.min(eps_candidates))


@dataclass
class RDPAccountant:
    """Per-order Renyi-DP accountant.

    Track cumulative RDP across queries at a fixed grid of orders, then
    convert to (epsilon, delta)-DP at the end of the release pipeline.
    """

    orders: tuple[float, ...] = field(default_factory=lambda: _DEFAULT_ORDERS)
    rdp: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.orders = tuple(float(a) for a in self.orders)
        if any(a <= 1 for a in self.orders):
            raise ValueError("all orders must be > 1")
        self.rdp = np.zeros(len(self.orders), dtype=float)

    def step_gaussian(self, sigma: float, sensitivity: float = 1.0) -> None:
        """Accumulate one Gaussian-mechanism release."""
        contrib = np.array(
            [gaussian_rdp(sigma, sensitivity, a) for a in self.orders],
            dtype=float,
        )
        self.rdp += contrib

    def add_rdp(self, rdp_vector: np.ndarray | list) -> None:
        """Accumulate a custom per-order RDP vector."""
        arr = np.asarray(rdp_vector, dtype=float)
        if arr.shape != self.rdp.shape:
            raise ValueError(
                f"rdp_vector shape {arr.shape} != accountant shape {self.rdp.shape}"
            )
        self.rdp += arr

    def get_epsilon(self, delta: float) -> float:
        """Return the tightest (epsilon, delta)-DP epsilon over the order grid."""
        return rdp_to_dp(self.rdp, np.asarray(self.orders), delta)

    def reset(self) -> None:
        self.rdp = np.zeros(len(self.orders), dtype=float)
