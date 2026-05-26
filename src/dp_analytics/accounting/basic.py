"""Basic (sequential) composition of differentially private mechanisms.

Under basic composition, releasing ``k`` mechanisms with parameters
``(eps_i, delta_i)`` against the same dataset yields a release that is
``(sum eps_i, sum delta_i)``-DP. This is loose for ``k`` large but is
the right bookkeeping for a small number of independent releases.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["BasicComposition"]


@dataclass
class BasicComposition:
    """A simple running tally of (epsilon, delta) spent across queries."""

    total_epsilon: float = 0.0
    total_delta: float = 0.0
    queries: list[tuple[str, float, float]] = field(default_factory=list)

    def spend(self, epsilon: float, delta: float = 0.0, label: str = "") -> None:
        """Record one query and accumulate its (epsilon, delta) cost."""
        if epsilon < 0:
            raise ValueError(f"epsilon must be >= 0, got {epsilon}")
        if delta < 0:
            raise ValueError(f"delta must be >= 0, got {delta}")
        self.total_epsilon += float(epsilon)
        self.total_delta += float(delta)
        self.queries.append((label or f"q{len(self.queries) + 1}", float(epsilon), float(delta)))

    def remaining(self, budget_epsilon: float, budget_delta: float = 0.0) -> tuple[float, float]:
        """Return (eps_remaining, delta_remaining) under the supplied caps."""
        return (
            max(0.0, budget_epsilon - self.total_epsilon),
            max(0.0, budget_delta - self.total_delta),
        )

    def exceeds(self, budget_epsilon: float, budget_delta: float = 0.0) -> bool:
        """True if the running total exceeds the supplied budget."""
        return (
            self.total_epsilon > budget_epsilon + 1e-12
            or self.total_delta > budget_delta + 1e-12
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"BasicComposition(queries={len(self.queries)}, "
            f"epsilon={self.total_epsilon:.4f}, delta={self.total_delta:.2e})"
        )
