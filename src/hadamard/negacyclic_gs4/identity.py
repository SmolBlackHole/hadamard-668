"""Stable SQLite identities for raw and quick-orbit GS4 states."""

from base64 import b64encode
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from math import factorial, prod

import numpy as np

from ..models import SequenceArray
from .state import validate_sequences

CANONICALIZER = "gs4-quick-orbit-v1"


@dataclass(frozen=True, slots=True)
class StateIdentity:
    """Identify exact bytes and the orbit of row permutations, negashifts, and reversals."""

    validation_hash: str
    orbit_hash: str
    canonical_b64: str
    canonicalizer: str = CANONICALIZER


@dataclass(frozen=True, slots=True)
class QuickOrbit:
    """The canonical digest and number of states in a quick orbit."""

    orbit_hash: str
    size: int


def _negashift_cycle(value: int, n: int) -> Iterator[int]:
    mask = (1 << n) - 1
    current = value
    while True:
        yield current
        current = ((current << 1) & mask) | (1 ^ (current >> (n - 1)))
        if current == value:
            return


def _row_orbit(value: int, n: int) -> tuple[int, int]:
    reflected = int(f"{value:0{n}b}"[::-1], 2)
    canonical = value
    reflected_in_cycle = False
    period = 0
    for current in _negashift_cycle(value, n):
        if current < canonical:
            canonical = current
        if current == reflected:
            reflected_in_cycle = True
        period += 1
    if reflected_in_cycle:
        return canonical, period
    # Reversal conjugates a negashift to its inverse, so the disjoint cycle has the same size.
    return min(canonical, min(_negashift_cycle(reflected, n))), 2 * period


def _row_orbits(sequences: SequenceArray) -> list[tuple[int, int]]:
    validate_sequences(sequences)
    n = sequences.shape[1]
    packed = np.packbits(sequences > 0, axis=1, bitorder="little")
    return sorted(_row_orbit(int.from_bytes(row, "little"), n) for row in packed)


def _orbit_size(orbits: list[tuple[int, int]]) -> int:
    distinct_orders = factorial(len(orbits))
    for copies in Counter(canonical for canonical, _ in orbits).values():
        distinct_orders //= factorial(copies)
    return distinct_orders * prod(size for _, size in orbits)


def _orbit_hash(orbits: list[tuple[int, int]], n: int) -> str:
    width = (n + 7) // 8
    packed = b"".join(canonical.to_bytes(width, "big") for canonical, _ in orbits)
    return sha256(packed).hexdigest()


def quick_orbit(sequences: SequenceArray) -> QuickOrbit:
    """Compute the orbit hash and size by visiting each row orbit once."""
    orbits = _row_orbits(sequences)
    return QuickOrbit(_orbit_hash(orbits, sequences.shape[1]), _orbit_size(orbits))


def quick_orbit_size(sequences: SequenceArray) -> int:
    """Count states reachable by independent row actions and permutations."""
    return _orbit_size(_row_orbits(sequences))


def identify_state(sequences: SequenceArray) -> StateIdentity:
    """Compute the raw SHA-256, canonical SHA-256, and canonical payload for a state."""
    orbits = _row_orbits(sequences)
    n = sequences.shape[1]
    representative = np.fromiter(
        (1 if row & (1 << column) else -1 for row, _ in orbits for column in range(n)),
        dtype=np.int8,
        count=sequences.size,
    )
    return StateIdentity(
        validation_hash=sha256(sequences.tobytes()).hexdigest(),
        orbit_hash=_orbit_hash(orbits, n),
        canonical_b64=b64encode(representative.tobytes()).decode("ascii"),
    )
