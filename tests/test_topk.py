"""DP top-k: at very large epsilon, recovers the true top-k items."""

from __future__ import annotations

import numpy as np
import pytest

from dp_analytics import dp_topk


def test_topk_recovers_true_top_at_large_eps() -> None:
    rng = np.random.default_rng(0)
    # Heavy-tailed: a has 1000, b has 800, c has 500, rest small.
    values = (
        ["a"] * 1000
        + ["b"] * 800
        + ["c"] * 500
        + ["d"] * 50
        + ["e"] * 30
        + ["f"] * 5
    )
    out = dp_topk(values, epsilon=1e6, k=3, rng=rng)
    assert list(out["bucket"]) == ["a", "b", "c"]
    assert list(out["rank"]) == [1, 2, 3]


def test_topk_k_must_be_positive() -> None:
    with pytest.raises(ValueError):
        dp_topk(["a", "b"], epsilon=1.0, k=0)


def test_topk_k_must_not_exceed_candidates() -> None:
    with pytest.raises(ValueError):
        dp_topk(["a", "b", "c"], epsilon=1.0, k=5)


def test_topk_respects_explicit_candidates() -> None:
    rng = np.random.default_rng(1)
    values = ["x"] * 50 + ["y"] * 10
    out = dp_topk(values, epsilon=1e6, k=2, candidates=["x", "y", "z"], rng=rng)
    assert "z" not in list(out["bucket"]) or list(out["bucket"])[0] == "x"
    # At huge eps the top should be x then y.
    assert list(out["bucket"])[0] == "x"
