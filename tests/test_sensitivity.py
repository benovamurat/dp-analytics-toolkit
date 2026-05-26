"""Sensitivity helpers: clipping bounds and bounded_sensitivity."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from dp_analytics import clip_contributions, bounded_sensitivity
from dp_analytics.sensitivity import clip_user_contributions


def test_clip_contributions_basic() -> None:
    arr = np.array([-3.0, -1.0, 0.0, 0.5, 1.0, 10.0])
    out = clip_contributions(arr, lower=0.0, upper=1.0)
    assert np.all(out >= 0.0)
    assert np.all(out <= 1.0)
    assert np.array_equal(out, np.array([0.0, 0.0, 0.0, 0.5, 1.0, 1.0]))


def test_clip_contributions_validation() -> None:
    with pytest.raises(ValueError):
        clip_contributions([1, 2, 3], lower=1.0, upper=1.0)
    with pytest.raises(ValueError):
        clip_contributions([1, 2, 3], lower=5.0, upper=1.0)


def test_bounded_sensitivity_l1_and_l2() -> None:
    s_l1 = bounded_sensitivity(lower=0.0, upper=5.0, max_per_user=3, norm="L1")
    assert s_l1 == pytest.approx(15.0)
    s_l2 = bounded_sensitivity(lower=0.0, upper=5.0, max_per_user=4, norm="L2")
    assert s_l2 == pytest.approx(math.sqrt(4.0) * 5.0)


def test_bounded_sensitivity_negative_lower() -> None:
    # row_max is max(|lower|, |upper|).
    s = bounded_sensitivity(lower=-10.0, upper=1.0, max_per_user=1, norm="L1")
    assert s == pytest.approx(10.0)


def test_bounded_sensitivity_validation() -> None:
    with pytest.raises(ValueError):
        bounded_sensitivity(lower=2.0, upper=1.0, max_per_user=1)
    with pytest.raises(ValueError):
        bounded_sensitivity(lower=0.0, upper=1.0, max_per_user=0)
    with pytest.raises(ValueError):
        bounded_sensitivity(lower=0.0, upper=1.0, max_per_user=1, norm="Linf")


def test_clip_user_contributions_caps_rows_per_user() -> None:
    df = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 1, 2, 3, 3],
            "value": [100.0, 50.0, 20.0, 5.0, 7.0, -3.0, 99.0],
        }
    )
    out = clip_user_contributions(
        df, user_col="user_id", value_col="value",
        max_per_user=2, lower=0.0, upper=50.0,
    )
    assert (out.groupby("user_id").size() <= 2).all()
    assert out["value"].min() >= 0.0
    assert out["value"].max() <= 50.0
