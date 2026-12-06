"""Exact checks for negacyclic GS4 candidates and their assembled matrices."""

from collections.abc import Iterator

import numpy as np

from ..models import SequenceArray
from .construction import build_gs4
from .state import validate_sequences


class InvalidMatrix(ValueError):
    """Indicate a failure of the Hadamard acceptance checks."""


def independent_audit(rows: list[list[int]]) -> None:
    """Check binary values, lengths, and orthogonality using Python integers."""
    order = len(rows)
    if order == 0:
        raise InvalidMatrix("matrix must not be empty")
    for i, row in enumerate(rows):
        if any(value not in (-1, 1) for value in row):
            raise InvalidMatrix(f"row {i + 1} contains a value other than -1 or 1")
        if len(row) != order:
            raise InvalidMatrix(f"row {i + 1} has incorrect squared length")
        for j in range(i):
            dot = sum(a * b for a, b in zip(row, rows[j]))
            if dot != 0:
                raise InvalidMatrix(
                    f"independent audit failed for rows {j + 1} and {i + 1}: dot product is {dot}"
                )


def _negaperiodic_residuals(sequences: SequenceArray) -> Iterator[int]:
    try:
        validate_sequences(sequences)
    except ValueError as error:
        raise InvalidMatrix(str(error)) from error
    values = sequences.astype(np.int64)
    for lag in range(1, values.shape[1]):
        yield sum(int(row[:-lag] @ row[lag:]) - int(row[-lag:] @ row[:lag]) for row in values)


def exact_energy(sequences: SequenceArray) -> int:
    """Evaluate matrix energy independently of the tracker's cached residuals."""
    residual_squared = sum(residual**2 for residual in _negaperiodic_residuals(sequences))
    return 2 * sequences.shape[1] * residual_squared


def verify_gs4_sequences(sequences: SequenceArray) -> None:
    """Check shape, alphabet, and all nonzero-lag negaperiodic residuals."""
    for lag, residual in enumerate(_negaperiodic_residuals(sequences), 1):
        if residual:
            raise InvalidMatrix(f"negaperiodic residual at lag {lag} is {residual}")


def verify_candidate(sequences: SequenceArray) -> None:
    """Check exact GS4 equations and independently audit the assembled matrix."""
    verify_gs4_sequences(sequences)
    independent_audit(build_gs4(sequences).tolist())
