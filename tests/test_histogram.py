"""DP histogram: at very large epsilon, preserves true mass; sum of true
counts equals input length."""

from __future__ import annotations

import numpy as np

from dp_analytics import dp_histogram


def test_histogram_preserves_true_counts_at_large_eps() -> None:
    rng = np.random.default_rng(0)
    values = np.array(["a", "b", "a", "c", "b", "a", "c", "a", "b", "a"])
    out = dp_histogram(values, epsilon=1e9, rng=rng)
    counts_by_bucket = dict(zip(out["bucket"], out["true_count"]))
    assert counts_by_bucket["a"] == 5
    assert counts_by_bucket["b"] == 3
    assert counts_by_bucket["c"] == 2
    # Noise at this epsilon is essentially zero, so released ~ true.
    for _, row in out.iterrows():
        assert abs(int(row["released_count"]) - int(row["true_count"])) <= 1


def test_histogram_sums_to_input_length_in_true_counts() -> None:
    rng = np.random.default_rng(1)
    values = np.array(["x"] * 7 + ["y"] * 3 + ["z"] * 5)
    out = dp_histogram(values, epsilon=1.0, rng=rng)
    assert int(out["true_count"].sum()) == len(values)


def test_histogram_respects_explicit_bins() -> None:
    rng = np.random.default_rng(2)
    values = np.array(["a", "a", "b"])
    out = dp_histogram(values, epsilon=1e9, bins=["a", "b", "c", "d"], rng=rng)
    assert list(out["bucket"]) == ["a", "b", "c", "d"]
    # "c" and "d" have true_count 0.
    cc = dict(zip(out["bucket"], out["true_count"]))
    assert cc["c"] == 0
    assert cc["d"] == 0


def test_histogram_released_count_nonnegative() -> None:
    rng = np.random.default_rng(3)
    values = np.array(["one"] * 100)
    out = dp_histogram(values, epsilon=0.1, bins=["one", "two"], rng=rng)
    assert (out["released_count"] >= 0).all()
