"""Laplace mechanism: noise mean -> 0 and variance matches theory."""

from __future__ import annotations

import numpy as np
import pytest

from dp_analytics import laplace_count, laplace_mean, laplace_sum
from dp_analytics.mechanisms.laplace import laplace_noise, laplace_scale


def test_laplace_scale_basic() -> None:
    assert laplace_scale(1.0, 1.0) == pytest.approx(1.0)
    assert laplace_scale(2.0, 0.5) == pytest.approx(4.0)
    with pytest.raises(ValueError):
        laplace_scale(1.0, 0.0)
    with pytest.raises(ValueError):
        laplace_scale(-1.0, 1.0)


def test_laplace_noise_first_two_moments() -> None:
    rng = np.random.default_rng(0)
    scale = 3.0
    n = 50000
    sample = laplace_noise(scale, size=n, rng=rng)
    # Mean ~ 0, Var = 2 * b^2.
    assert abs(sample.mean()) < 0.1
    assert abs(sample.var() - 2.0 * scale ** 2) < 0.5


def test_laplace_count_unbiased_over_many_trials() -> None:
    rng = np.random.default_rng(1)
    true_v = 1000.0
    eps = 1.0
    n_trials = 10000
    out = np.array([laplace_count(true_v, eps, rng=rng) for _ in range(n_trials)])
    # Mean noise -> 0, so sample mean -> true_v.
    assert abs(out.mean() - true_v) < 0.5
    # Variance matches Laplace theory: 2 * (sens / eps)^2 = 2.
    assert abs(out.var() - 2.0) < 0.2


def test_laplace_sum_clips_values() -> None:
    rng = np.random.default_rng(2)
    # All values outside [0, 1] should be clipped.
    values = np.array([10.0, -5.0, 0.5, 100.0, -2.0])
    out = laplace_sum(values, epsilon=1e6, lower=0.0, upper=1.0, rng=rng)
    # True clipped sum = 1 + 0 + 0.5 + 1 + 0 = 2.5. Noise vanishingly small.
    assert abs(out - 2.5) < 0.1


def test_laplace_mean_with_known_n() -> None:
    rng = np.random.default_rng(3)
    values = np.full(1000, 0.5)
    out = laplace_mean(values, epsilon=1e6, lower=0.0, upper=1.0, n_known=1000, rng=rng)
    assert abs(out - 0.5) < 0.01


def test_laplace_mean_without_known_n_is_close() -> None:
    rng = np.random.default_rng(4)
    values = np.full(2000, 0.3)
    out = laplace_mean(values, epsilon=10.0, lower=0.0, upper=1.0, rng=rng)
    # At eps=10, both halves are tight; should be near 0.3.
    assert abs(out - 0.3) < 0.05
