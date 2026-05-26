"""RDP accountant: matches known closed-form Gaussian results."""

from __future__ import annotations

import math

import pytest

from dp_analytics import RDPAccountant
from dp_analytics.accounting.rdp import gaussian_rdp, rdp_to_dp


def test_gaussian_rdp_closed_form() -> None:
    # rho(alpha) = alpha * sensitivity^2 / (2 * sigma^2)
    rho = gaussian_rdp(sigma=1.0, sensitivity=1.0, alpha=2.0)
    assert rho == pytest.approx(2.0 / 2.0)  # 1.0
    rho = gaussian_rdp(sigma=2.0, sensitivity=1.0, alpha=4.0)
    assert rho == pytest.approx(4.0 / (2.0 * 4.0))  # 0.5


def test_rdp_accountant_adds_across_steps() -> None:
    acc = RDPAccountant()
    acc.step_gaussian(sigma=2.0, sensitivity=1.0)
    rho_after_one = acc.rdp.copy()
    acc.step_gaussian(sigma=2.0, sensitivity=1.0)
    # Linear composition: rdp doubles.
    assert all(abs(2 * a - b) < 1e-9 for a, b in zip(rho_after_one, acc.rdp))


def test_rdp_to_dp_conversion_positive_and_decreases_in_sigma() -> None:
    # Single Gaussian step. Tighter sigma -> smaller cumulative rho -> smaller
    # converted epsilon. Use the simple RDP-to-DP conversion
    # eps(delta) = min_alpha [rho(alpha) + ln(1/delta)/(alpha - 1)].
    eps_loose = RDPAccountant()
    eps_loose.step_gaussian(sigma=1.0, sensitivity=1.0)
    eps1 = eps_loose.get_epsilon(delta=1e-5)
    eps_tight = RDPAccountant()
    eps_tight.step_gaussian(sigma=4.0, sensitivity=1.0)
    eps2 = eps_tight.get_epsilon(delta=1e-5)
    assert eps1 > 0
    assert eps2 > 0
    assert eps2 < eps1  # larger sigma -> smaller converted epsilon
    # Sanity: at delta=1e-5 the converted epsilon for sigma=4 should be modest.
    assert eps2 < 5.0


def test_rdp_kcomposition_grows_with_steps() -> None:
    # k identical Gaussian steps: converted epsilon at fixed delta grows in k.
    eps_vals = []
    for k in (1, 2, 4, 8):
        acc = RDPAccountant()
        for _ in range(k):
            acc.step_gaussian(sigma=2.0, sensitivity=1.0)
        eps_vals.append(acc.get_epsilon(delta=1e-5))
    for a, b in zip(eps_vals, eps_vals[1:]):
        assert b > a


def test_rdp_to_dp_function_picks_min_over_orders() -> None:
    orders = [2.0, 4.0, 8.0, 16.0]
    rdp_vals = [0.5, 0.6, 0.7, 0.9]
    eps = rdp_to_dp(rdp_vals, orders, delta=1e-5)
    # Manually compute candidates and take min.
    cands = [r + math.log(1.0 / 1e-5) / (a - 1.0) for r, a in zip(rdp_vals, orders)]
    assert eps == pytest.approx(min(cands))


def test_rdp_validations() -> None:
    with pytest.raises(ValueError):
        gaussian_rdp(sigma=0.0, sensitivity=1.0, alpha=2.0)
    with pytest.raises(ValueError):
        gaussian_rdp(sigma=1.0, sensitivity=-1.0, alpha=2.0)
    with pytest.raises(ValueError):
        gaussian_rdp(sigma=1.0, sensitivity=1.0, alpha=1.0)
    with pytest.raises(ValueError):
        RDPAccountant(orders=(0.5, 2.0))
