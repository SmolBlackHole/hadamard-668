"""Exact checks for negacyclic GS4 candidates and their assembled matrices."""

from collections.abc import Iterator

import numpy as np

from ..models import SequenceArray
from .construction import build_gs4
from .state import validate_sequences


class InvalidMatrix(ValueError):
    """Indicate a failure of the Hadamard acceptance checks."""


def _pack_sign_rows(rows: SequenceArray) -> list[int]:
    """Encode a negative sign at column j as bit j."""
    packed = np.packbits(rows < 0, axis=1, bitorder="little")
    return [int.from_bytes(row, "little") for row in packed]


def _checked_row_masks(rows: list[list[int]], order: int) -> Iterator[int]:
    for i, row in enumerate(rows, start=1):
        mask = 0
        for value in row:
            if value not in (-1, 1):
                raise InvalidMatrix(f"row {i} contains a value other than -1 or 1")
            mask = (mask << 1) | (value == -1)
        if len(row) != order:
            raise InvalidMatrix(f"row {i} has incorrect squared length")
        yield mask


def independent_audit(rows: list[list[int]] | SequenceArray) -> None:
    """Check the signs, shape, and exact dot product of every pair of rows."""
    masks: list[int] | Iterator[int]
    if isinstance(rows, np.ndarray):
        if rows.ndim != 2 or rows.shape[0] != rows.shape[1]:
            raise InvalidMatrix("matrix must be square")
        order = rows.shape[0]
        invalid_rows = np.flatnonzero(np.any((rows != -1) & (rows != 1), axis=1))
        if invalid_rows.size:
            raise InvalidMatrix(f"row {invalid_rows[0] + 1} contains a value other than -1 or 1")
        masks = _pack_sign_rows(rows)
    else:
        order = len(rows)
        masks = _checked_row_masks(rows, order)
    if order == 0:
        raise InvalidMatrix("matrix must not be empty")

    previous_masks: list[int] = []
    for i, mask in enumerate(masks, start=1):
        for j, previous in enumerate(previous_masks, start=1):
            dot = order - 2 * (mask ^ previous).bit_count()
            if dot != 0:
                raise InvalidMatrix(
                    f"independent audit failed for rows {j} and {i}: dot product is {dot}"
                )
        previous_masks.append(mask)


def _independent_residuals(sequences: SequenceArray) -> Iterator[int]:
    try:
        validate_sequences(sequences)
    except ValueError as error:
        raise InvalidMatrix(str(error)) from error
    masks = _pack_sign_rows(sequences)
    n = sequences.shape[1]
    # The mirrored lag has the opposite residual, and the even midpoint is zero.
    for lag in range(1, (n + 1) // 2):
        wrap = (1 << lag) - 1
        mismatches = 0
        for mask in masks:
            # The low bits wrap to the high end with the negacyclic sign reversed.
            shifted = (mask >> lag) | ((~mask & wrap) << (n - lag))
            mismatches += (mask ^ shifted).bit_count()
        yield 4 * n - 2 * mismatches


def exact_energy(sequences: SequenceArray) -> int:
    """Evaluate matrix energy independently of the tracker's cached residuals."""
    residual_squared = sum(residual**2 for residual in _independent_residuals(sequences))
    return 4 * sequences.shape[1] * residual_squared


def verify_gs4_sequences(sequences: SequenceArray) -> None:
    """Check shape, alphabet, and all nonzero-lag negaperiodic residuals."""
    for lag, residual in enumerate(_independent_residuals(sequences), 1):
        if residual:
            raise InvalidMatrix(f"negaperiodic residual at lag {lag} is {residual}")


def verify_candidate(sequences: SequenceArray) -> None:
    """Check exact GS4 equations and independently audit the assembled matrix."""
    verify_gs4_sequences(sequences)
    independent_audit(build_gs4(sequences))
