"""Randomized response: estimator is approximately unbiased."""

from __future__ import annotations

import numpy as np
import pytest

from dp_analytics import estimate_proportion_rr, randomize_binary
from dp_analytics.local.randomized_response import rr_probability


def test_rr_probability_monotonic() -> None:
    p_small = rr_probability(0.1)
    p_med = rr_probability(1.0)
    p_large = rr_probability(5.0)
    assert 0.5 < p_small < p_med < p_large < 1.0


def test_rr_estimator_unbiased_on_large_sample() -> None:
    rng = np.random.default_rng(0)
    n = 50000
    true_p = 0.42
    eps = 1.5
    bits = (rng.random(n) < true_p).astype(int)
    noisy = randomize_binary(bits, epsilon=eps, rng=rng)
    p_hat = estimate_proportion_rr(noisy, epsilon=eps)
    # With n=50k, the standard error is small (~ 0.01 for these params).
    assert abs(p_hat - true_p) < 0.03


def test_rr_estimator_low_epsilon_high_variance() -> None:
    rng = np.random.default_rng(1)
    n = 50000
    true_p = 0.3
    eps = 0.2  # heavy noise
    bits = (rng.random(n) < true_p).astype(int)
    noisy = randomize_binary(bits, epsilon=eps, rng=rng)
    p_hat = estimate_proportion_rr(noisy, epsilon=eps)
    # Still in a reasonable neighborhood at this n.
    assert abs(p_hat - true_p) < 0.1


def test_rr_rejects_non_binary_input() -> None:
    with pytest.raises(ValueError):
        randomize_binary([0, 1, 2], epsilon=1.0)


def test_rr_rejects_nonpositive_epsilon() -> None:
    with pytest.raises(ValueError):
        rr_probability(0.0)
    with pytest.raises(ValueError):
        randomize_binary([0, 1], epsilon=-0.5)
