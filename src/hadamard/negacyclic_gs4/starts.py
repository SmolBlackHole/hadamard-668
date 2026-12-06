"""Reproducible initial states for negacyclic GS4 search."""

from enum import StrEnum

import numpy as np

from ..models import SequenceArray


class StartKind(StrEnum):
    """Choose independent random rows or cyclic shifts of one random row."""

    RANDOM = "random"
    CYCLIC = "cyclic"


def initial_sequences(kind: StartKind, n: int, rng: np.random.Generator) -> SequenceArray:
    """Generate four binary rows of length n using the supplied random generator."""
    if n <= 0:
        raise ValueError("n must be positive")

    signs = np.array([-1, 1], dtype=np.int8)
    if kind == StartKind.RANDOM:
        return rng.choice(signs, size=(4, n))
    if kind != StartKind.CYCLIC:
        raise ValueError(f"unknown start kind: {kind!r}")

    base = rng.choice(signs, size=n)
    if n == 1:
        return np.full((4, n), base[0], dtype=np.int8)

    sequences = np.empty((4, n), dtype=np.int8)
    sequences[0] = base
    for row, shift in enumerate(rng.integers(1, n, size=3), 1):
        sequences[row] = np.roll(base, int(shift))
    return sequences
