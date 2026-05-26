"""Basic composition: epsilons add."""

from __future__ import annotations

import pytest

from dp_analytics import BasicComposition


def test_epsilons_add() -> None:
    b = BasicComposition()
    b.spend(0.5, label="q1")
    b.spend(0.3, label="q2")
    b.spend(0.2, label="q3")
    assert b.total_epsilon == pytest.approx(1.0)
    assert b.total_delta == pytest.approx(0.0)
    assert len(b.queries) == 3


def test_deltas_add() -> None:
    b = BasicComposition()
    b.spend(0.1, delta=1e-6)
    b.spend(0.1, delta=2e-6)
    assert b.total_delta == pytest.approx(3e-6)


def test_remaining_and_exceeds() -> None:
    b = BasicComposition()
    b.spend(0.8)
    eps_rem, _ = b.remaining(budget_epsilon=1.0)
    assert eps_rem == pytest.approx(0.2)
    assert not b.exceeds(1.0)
    b.spend(0.3)
    assert b.exceeds(1.0)


def test_validation() -> None:
    b = BasicComposition()
    with pytest.raises(ValueError):
        b.spend(-0.1)
    with pytest.raises(ValueError):
        b.spend(0.1, delta=-1e-9)
