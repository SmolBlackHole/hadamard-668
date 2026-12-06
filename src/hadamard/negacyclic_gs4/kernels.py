"""Compiled operations on the negacyclic tracker representation."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from numba import njit  # pyright: ignore[reportMissingImports]

from ..models import SequenceArray

_jit: Any = njit

type TabuAccumulator = np.int16 | np.int32 | np.int64


@_jit(inline="always")
def _apply_flip(
    sequences: SequenceArray,
    deltas: npt.NDArray[np.int8],
    squared_norms: npt.NDArray[np.int32],
    residual: npt.NDArray[np.int32],
    columns: npt.NDArray[np.intp],
    lags: npt.NDArray[np.intp],
    signs: npt.NDArray[np.int8],
    index: int,
) -> None:
    n = sequences.shape[1]
    sequence, column = divmod(index, n)
    for lag in range(residual.size):
        residual[lag] += deltas[index, lag]

    value = sequences[sequence, column]
    for offset in range(columns.shape[1]):
        affected = columns[column, offset]
        lag = lags[offset]
        row = sequence * n + affected
        old = deltas[row, lag]
        deltas[row, lag] = old + signs[column, offset] * value * sequences[sequence, affected]
        # Affected ternary deltas switch between zero and a sign.
        squared_norms[row] += 1 - 2 * (old & 1)
    for lag in range(residual.size):
        deltas[index, lag] = -deltas[index, lag]
    sequences[sequence, column] = -value


@_jit(cache=True)
def greedy_flip(
    sequences: SequenceArray,
    deltas: npt.NDArray[np.int8],
    squared_norms: npt.NDArray[np.int32],
    residual: npt.NDArray[np.int32],
    columns: npt.NDArray[np.intp],
    lags: npt.NDArray[np.intp],
    signs: npt.NDArray[np.int8],
    limit: int,
) -> tuple[int, int]:
    """Apply the first improving singleton and return its index and score change."""
    for candidate in range(limit):
        change = int(squared_norms[candidate])
        for lag in range(residual.size):
            change += 2 * int(deltas[candidate, lag]) * int(residual[lag])
        if change < 0:
            _apply_flip(sequences, deltas, squared_norms, residual, columns, lags, signs, candidate)
            return candidate, change
    return -1, 0


@_jit(cache=True)
def tabu_walk(
    sequences: SequenceArray,
    deltas_by_lag: npt.NDArray[np.int8],
    squared_norms: npt.NDArray[np.int32],
    residual: npt.NDArray[np.int32],
    score: int,
    columns: npt.NDArray[np.intp],
    lags: npt.NDArray[np.intp],
    signs: npt.NDArray[np.int8],
    noise: npt.NDArray[np.float64],
    delta_scores: npt.NDArray[TabuAccumulator],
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

    Each row in ``deltas_by_lag`` holds all singleton deltas for one lag.
    Geometry arrays describe which singleton deltas the chosen flip changes.
    Noise has one row of sequence-major candidates per allowed step. Returned
    state buffers are initialized only if the reduced score improved on the start.
    Base weight, tenure, and noise use the same scale for score comparisons.
    The caller sizes the delta-score dtype for the worst-case partial sum.
    """
    n_candidates = sequences.size
    n_lags = residual.size
    deltas = deltas_by_lag.T
    penalties = np.zeros(n_candidates, dtype=np.float64)
    best_sequences = np.empty_like(sequences)
    best_deltas_by_lag = np.empty_like(deltas_by_lag)
    best_norms = np.empty_like(squared_norms)
    best_residual = np.empty_like(residual)
    best_score = score
    steps = 0

    for step in range(noise.shape[0]):
        best_penalized = np.inf
        index = -1
        chosen_delta = 0
        delta_scores[:] = squared_norms
        for lag in range(n_lags):
            factor = 2 * int(residual[lag])
            if factor == 0:
                continue
            for candidate in range(n_candidates):
                delta_scores[candidate] += int(deltas_by_lag[lag, candidate]) * factor
        for candidate in range(n_candidates):
            delta_score = int(delta_scores[candidate])
            penalized = (score + delta_score) * (
                base_weight + penalties[candidate] + noise[step, candidate]
            )
            if penalized < best_penalized:
                best_penalized = penalized
                index = candidate
                chosen_delta = delta_score

        if index < 0:
            raise ValueError("Tabu walk found no candidate with a finite weighted score")
        score += chosen_delta
        _apply_flip(sequences, deltas, squared_norms, residual, columns, lags, signs, index)

        for candidate in range(n_candidates):
            penalties[candidate] *= decay
        penalties[index] = tenure
        steps = step + 1

        if score < best_score:
            best_score = score
            best_sequences[:, :] = sequences
            best_deltas_by_lag[:, :] = deltas_by_lag
            best_norms[:] = squared_norms
            best_residual[:] = residual
            if best_score == 0:
                break

    return best_sequences, best_deltas_by_lag, best_norms, best_residual, best_score, steps
