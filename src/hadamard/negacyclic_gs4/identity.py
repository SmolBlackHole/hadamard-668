"""Stable SQLite identities for raw and quick-orbit GS4 states."""

from base64 import b64encode
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from ..models import SequenceArray

CANONICALIZER = "gs4-quick-orbit-v1"


@dataclass(frozen=True, slots=True)
class StateIdentity:
    """Identify exact bytes and the orbit of row permutations, negashifts, and reversals."""

    validation_hash: str
    orbit_hash: str
    canonical_b64: str
    canonicalizer: str = CANONICALIZER


def _encode_row(row: SequenceArray) -> int:
    value = 0
    for item in reversed(row):
        value = (value << 1) | (1 if item == 1 else 0)
    return value


def _canonical_row(value: int, n: int) -> int:
    mask = (1 << n) - 1
    reversed_value = int(f"{value:0{n}b}"[::-1], 2)
    best = value
    for current in (value, reversed_value):
        for _ in range(2 * n):
            best = min(best, current)
            current = ((current << 1) & mask) | (1 ^ (current >> (n - 1)))
    return best


def identify_state(sequences: SequenceArray) -> StateIdentity:
    """Compute the raw SHA-256, canonical SHA-256, and canonical payload for a state."""
    if sequences.ndim != 2 or sequences.shape[0] != 4 or sequences.shape[1] == 0:
        raise ValueError("GS4 state must have shape (4, n) with positive n")
    if not np.all(np.abs(sequences) == 1):
        raise ValueError("GS4 state must contain only -1 and 1")

    n = sequences.shape[1]
    width = (n + 7) // 8
    canonical = sorted(_canonical_row(_encode_row(row), n) for row in sequences)
    packed = b"".join(row.to_bytes(width, "big") for row in canonical)
    representative = np.fromiter(
        (1 if row & (1 << column) else -1 for row in canonical for column in range(n)),
        dtype=np.int8,
        count=sequences.size,
    )
    return StateIdentity(
        validation_hash=sha256(sequences.astype(np.int8, copy=False).tobytes()).hexdigest(),
        orbit_hash=sha256(packed).hexdigest(),
        canonical_b64=b64encode(representative.tobytes()).decode("ascii"),
    )
