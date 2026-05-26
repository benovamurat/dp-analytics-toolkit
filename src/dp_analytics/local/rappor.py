"""Simplified RAPPOR for categorical frequency estimation.

This is a teaching implementation of the one-time RAPPOR mechanism
(Erlingsson, Pihur, Korolova 2014) for estimating the frequency of items
in a fixed candidate set under local differential privacy. The full
deployed system at Google added a longitudinal layer ("memoization +
permanent randomized response") to defend against repeated observations;
we omit that here and implement the single-shot version with one round
of randomized response over a Bloom filter.

Pipeline per user:
1. Hash the user's string ``v`` into a Bloom filter of size ``m`` using
   ``h`` independent hash functions, producing a 0/1 bit vector ``B``.
2. Apply randomized response to each bit of ``B`` with parameter
   ``f``: with prob ``f/2`` flip to 1, with prob ``f/2`` flip to 0,
   with prob ``1 - f`` keep the original bit. Report the noisy vector.

Aggregation (server side):
- For each candidate string ``c``, compute its Bloom filter ``B_c`` over
  the same ``h`` hash functions.
- For each bit position ``j`` set in ``B_c``, the population mean of the
  reported bit at position ``j`` (across users holding ``v = c``) is
  ``1 - f/2``; for other users holding any other string ``v != c``, the
  reported bit mean is ``f/2 + (1 - f) * p_collision_j``.
- Solve a linear system / regression over candidates to recover
  approximate item frequencies.

This simplified implementation uses ordinary least squares with a
non-negativity post-processing step. It is suitable for small candidate
sets and educational use. Production systems use Lasso or non-negative
least squares with more careful Bloom-filter parameter choice.

Reference
---------
Erlingsson, Pihur, Korolova (2014). RAPPOR: Randomized Aggregatable
Privacy-Preserving Ordinal Response. CCS 2014.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

__all__ = ["RAPPOR"]


def _bloom_indices(value: str, num_hashes: int, num_bits: int) -> np.ndarray:
    """Deterministic Bloom-filter index positions for a string value."""
    out = np.zeros(num_hashes, dtype=int)
    for i in range(num_hashes):
        h = hashlib.blake2b(
            value.encode("utf-8"),
            digest_size=8,
            person=f"rappor:{i}".encode("utf-8"),
        )
        out[i] = int.from_bytes(h.digest(), "big") % num_bits
    return out


@dataclass
class RAPPOR:
    """One-shot RAPPOR estimator for categorical frequencies.

    Parameters
    ----------
    candidates : list[str]
        The full candidate vocabulary the server is willing to estimate.
    num_bits : int
        Bloom filter size. Larger reduces hash collisions; pick well above
        ``len(candidates)``.
    num_hashes : int
        Number of hash functions per item.
    f : float
        Randomized-response flip probability in ``(0, 1)``. The per-bit
        epsilon is ``ln((2 - f) / f)``.
    """

    candidates: list[str]
    num_bits: int = 64
    num_hashes: int = 2
    f: float = 0.5

    def __post_init__(self) -> None:
        if not (0 < self.f < 1):
            raise ValueError(f"f must be in (0, 1), got {self.f}")
        if self.num_bits <= 0:
            raise ValueError(f"num_bits must be > 0, got {self.num_bits}")
        if self.num_hashes <= 0:
            raise ValueError(f"num_hashes must be > 0, got {self.num_hashes}")
        if len(self.candidates) == 0:
            raise ValueError("candidates must be non-empty")
        self._bloom_table = np.zeros(
            (len(self.candidates), self.num_bits), dtype=float
        )
        for ci, c in enumerate(self.candidates):
            idx = _bloom_indices(c, self.num_hashes, self.num_bits)
            self._bloom_table[ci, idx] = 1.0

    @property
    def epsilon_per_bit(self) -> float:
        """The per-bit local-DP epsilon: ``ln((2 - f) / f)``."""
        return math.log((2.0 - self.f) / self.f)

    def encode_user(
        self, value: str, rng: np.random.Generator | None = None
    ) -> np.ndarray:
        """Encode a single user's value into a noisy Bloom filter report."""
        if rng is None:
            rng = np.random.default_rng()
        bloom = np.zeros(self.num_bits, dtype=int)
        if value in set(self.candidates):
            idx = _bloom_indices(value, self.num_hashes, self.num_bits)
            bloom[idx] = 1
        # Randomized response on each bit.
        # With prob f/2 -> 1, with prob f/2 -> 0, else keep.
        r = rng.random(self.num_bits)
        # Decide noise outcome.
        flip_to_one = r < (self.f / 2.0)
        flip_to_zero = (r >= self.f / 2.0) & (r < self.f)
        # else keep original
        out = bloom.copy()
        out = np.where(flip_to_one, 1, out)
        out = np.where(flip_to_zero, 0, out)
        return out.astype(int)

    def encode_batch(
        self,
        values: list[str],
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Encode a batch of user values, one report per user."""
        if rng is None:
            rng = np.random.default_rng()
        reports = np.zeros((len(values), self.num_bits), dtype=int)
        for i, v in enumerate(values):
            reports[i] = self.encode_user(v, rng=rng)
        return reports

    def estimate(self, reports: np.ndarray) -> dict[str, float]:
        """Estimate per-candidate counts from a batch of noisy reports.

        Returns a dict mapping candidate string to non-negative count
        estimate. Sums need not equal the report count exactly; the
        estimator is unbiased on average but noisy per realization.
        """
        if reports.ndim != 2 or reports.shape[1] != self.num_bits:
            raise ValueError(
                f"reports must be a 2D array with {self.num_bits} columns, "
                f"got {reports.shape}"
            )
        n = reports.shape[0]
        # Per-bit mean across users.
        y = reports.mean(axis=0).astype(float)
        # Debias the per-bit randomized response:
        #   E[y_j] = (1 - f) * x_j + f / 2
        # where x_j is the true population fraction of users whose Bloom
        # filter has bit j set. So x_j_hat = (y_j - f/2) / (1 - f).
        x_hat = (y - self.f / 2.0) / (1.0 - self.f)
        # Now regress x_hat on the candidate Bloom-filter matrix (each row
        # is a candidate's bit pattern). We want non-negative counts.
        # x_hat ~ M^T @ p, where p is per-candidate population fraction
        # and M is (num_candidates, num_bits).
        m_mat = self._bloom_table  # (C, B)
        # Solve least-squares for p: x_hat (B,) = M^T (B, C) @ p (C,)
        # Equivalent: minimize || M^T p - x_hat ||^2.
        p_ls, *_ = np.linalg.lstsq(m_mat.T, x_hat, rcond=None)
        # Project to non-negative orthant.
        p_nn = np.clip(p_ls, 0.0, None)
        counts = {c: float(p_nn[i] * n) for i, c in enumerate(self.candidates)}
        return counts
