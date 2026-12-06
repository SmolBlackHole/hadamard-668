"""Compiled operations on the negacyclic tracker representation."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from numba import njit  # pyright: ignore[reportMissingImports]

from ..models import SequenceArray

_jit: Any = njit


@_jit(cache=True)
def tabu_walk(
    sequences: SequenceArray,
    deltas: npt.NDArray[np.int8],
    squared_norms: npt.NDArray[np.int32],
    residual: npt.NDArray[np.int32],
    score: int,
    columns: npt.NDArray[np.intp],
    lags: npt.NDArray[np.intp],
    signs: npt.NDArray[np.int8],
    noise: npt.NDArray[np.float64],
    tenure: float,
    decay: float,
    base_weight: float,
) -> tuple[
    SequenceArray,
    npt.NDArray[np.int8],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    int,
    int,
]:
    """Walk over private state buffers and return the best improvement and work.

    Each row in ``deltas`` represents a singleton flip in sequence-major order.
    Geometry arrays describe which singleton deltas the chosen flip changes.
    Noise has one ``(4, n)`` matrix per allowed step. Returned state buffers
    are initialized only if the returned reduced score improved on the start.
    Base weight, tenure, and noise use the same scale for score comparisons.
    """
    n_sequences, n_columns = sequences.shape
    n_lags = residual.size
    penalties = np.zeros(sequences.shape, dtype=np.float64)
    best_sequences = np.empty_like(sequences)
    best_deltas = np.empty_like(deltas)
    best_norms = np.empty_like(squared_norms)
    best_residual = np.empty_like(residual)
    best_score = score
    steps = 0

    for step in range(noise.shape[0]):
        best_penalized = np.inf
        index = -1
        chosen_delta = 0
        for candidate in range(sequences.size):
            delta_score = int(squared_norms[candidate])
            for lag in range(n_lags):
                delta_score += 2 * int(deltas[candidate, lag]) * int(residual[lag])
            sequence, column = divmod(candidate, n_columns)
            penalized = (score + delta_score) * (
                base_weight + penalties[sequence, column] + noise[step, sequence, column]
            )
            if penalized < best_penalized:
                best_penalized = penalized
                index = candidate
                chosen_delta = delta_score

        if index < 0:
            raise ValueError("Tabu walk found no candidate with a finite weighted score")
        sequence, column = divmod(index, n_columns)
        score += chosen_delta
        for lag in range(n_lags):
            residual[lag] += deltas[index, lag]

        value = sequences[sequence, column]
        for offset in range(columns.shape[1]):
            affected = columns[column, offset]
            lag = lags[column, offset]
            row = sequence * n_columns + affected
            old = deltas[row, lag]
            updated = old + signs[column, offset] * value * sequences[sequence, affected]
            squared_norms[row] += updated * updated - old * old
            deltas[row, lag] = updated
        for lag in range(n_lags):
            deltas[index, lag] = -deltas[index, lag]
        sequences[sequence, column] = -value

        for s in range(n_sequences):
            for c in range(n_columns):
                penalties[s, c] *= decay
        penalties[sequence, column] = tenure
        steps = step + 1

        if score < best_score:
            best_score = score
            best_sequences[:, :] = sequences
            best_deltas[:, :] = deltas
            best_norms[:] = squared_norms
            best_residual[:] = residual
            if best_score == 0:
                break

    return best_sequences, best_deltas, best_norms, best_residual, best_score, steps
