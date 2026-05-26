"""Gaussian mechanism: noise mean -> 0, variance matches theory."""

from __future__ import annotations

import math

import numpy as np
import pytest

from dp_analytics import gaussian_mechanism, gaussian_sigma_classic


def test_classic_sigma_formula() -> None:
    sigma = gaussian_sigma_classic(sensitivity=1.0, epsilon=1.0, delta=1e-5)
    expected = math.sqrt(2.0 * math.log(1.25 / 1e-5)) / 1.0
    assert sigma == pytest.approx(expected)


def test_classic_sigma_validation() -> None:
    with pytest.raises(ValueError):
        gaussian_sigma_classic(0.0, 1.0, 1e-5)
    with pytest.raises(ValueError):
        gaussian_sigma_classic(1.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        gaussian_sigma_classic(1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        gaussian_sigma_classic(1.0, -0.1, 1e-5)


def test_gaussian_noise_first_two_moments() -> None:
    rng = np.random.default_rng(0)
    n = 50000
    sigma = 2.5
    out = np.array(
        [gaussian_mechanism(0.0, sensitivity=1.0, sigma=sigma, rng=rng) for _ in range(n)]
    )
    assert abs(out.mean()) < 0.05
    assert abs(out.std() - sigma) < 0.05


def test_gaussian_unbiased_at_count() -> None:
    rng = np.random.default_rng(1)
    true_v = 5000.0
    sigma = 1.0
    n_trials = 10000
    out = np.array(
        [
            gaussian_mechanism(true_v, sensitivity=1.0, sigma=sigma, rng=rng)
            for _ in range(n_trials)
        ]
    )
    assert abs(out.mean() - true_v) < 0.05
    assert abs(out.var() - sigma ** 2) < 0.1


def test_gaussian_requires_eps_delta_if_no_sigma() -> None:
    with pytest.raises(ValueError):
        gaussian_mechanism(1.0, sensitivity=1.0)


def test_gaussian_vector_input() -> None:
    rng = np.random.default_rng(2)
    x = np.zeros(5)
    out = gaussian_mechanism(x, sensitivity=1.0, sigma=0.1, rng=rng)
    assert isinstance(out, np.ndarray)
    assert out.shape == x.shape
