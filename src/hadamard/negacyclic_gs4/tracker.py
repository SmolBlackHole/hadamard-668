"""Exact, incremental tracking of negacyclic GS4 single flips."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache, lru_cache
from sys import float_info

import numpy as np
import numpy.typing as npt

from ..models import SequenceArray, validate_tabu_weights
from .escape import FlipColumns, targeted_columns
from .kernels import TabuAccumulator, greedy_flip, tabu_walk
from .state import validate_sequences

# Keep the three weight terms and a signed 64-bit candidate score within float64.
_MAX_UNSCALED_TABU_WEIGHT = float_info.max / (4.0 * (1 << 63))


@dataclass(frozen=True, slots=True)
class _UpdateGeometry:
    """Neighbor columns and wrap signs, ordered forward then backward by lag."""

    columns: npt.NDArray[np.intp]
    lags: npt.NDArray[np.intp]
    signs: npt.NDArray[np.int8]


class NegacyclicTracker:
    """Own the binary sequences and residual caches of one working state.

    Store the first ``floor((n - 1) / 2)`` nonzero lags of the combined
    negaperiodic residual divided by four. Antisymmetry determines the other
    lags, including the zero midpoint in even lengths. Matrix energy is
    ``64 * n`` times the squared norm of this reduced residual.
    """

    def __init__(self, initial: SequenceArray) -> None:
        validate_sequences(initial)
        self._sequences = initial.copy(order="C")
        self._geometry = _update_geometry(self._sequences.shape[1])
        self._residual, self._deltas = _initial_residual_and_deltas(self._sequences, self._geometry)
        self._score = _squared_residual_norm(self._residual)
        self._squared_norms = np.count_nonzero(self._deltas, axis=1).astype(np.int32)

    @property
    def sequences(self) -> SequenceArray:
        """Borrow a read-only view. Copy it to retain a snapshot."""
        return np.asarray(self._sequences.data.toreadonly())

    @property
    def energy(self) -> int:
        """Return the exact matrix energy of the current sequences."""
        return (64 * self._sequences.shape[1]) * self._score

    def flip_batch(self, start: int, stop: int) -> npt.NDArray[np.int64]:
        """Score the hypothetical flips in the half-open, sequence-major range."""
        deltas = self._deltas[start:stop]
        delta_scores = 2 * (deltas @ self._residual) + self._squared_norms[start:stop]
        scores = self._score + delta_scores.astype(np.int64)
        return (64 * self._sequences.shape[1]) * scores

    def accept(self, index: int) -> None:
        """Apply one sequence-major flip and update its affected caches in place."""
        n = self._sequences.shape[1]
        delta = self._deltas[index]
        if index < 0:
            index += self._sequences.size
        sequence, column = divmod(index, n)
        self._score += int(2 * np.dot(self._residual, delta) + self._squared_norms[index])
        self._residual += delta

        row = slice(sequence * n, (sequence + 1) * n)
        _flip_row(
            self._sequences[sequence],
            self._deltas[row],
            self._squared_norms[row],
            self._geometry,
            column,
        )

    def greedy_flip(self, limit: int) -> int:
        """Apply the first improving flip, or return -1 if none fits the scan."""
        if not 0 <= limit <= self._sequences.size:
            raise ValueError("Greedy scan limit is outside the candidate range")
        index, change = greedy_flip(
            self._sequences,
            self._deltas,
            self._squared_norms,
            self._residual,
            self._geometry.columns,
            self._geometry.lags,
            self._geometry.signs,
            limit,
        )
        self._score += change
        return index

    def targeted_starts(self) -> Iterator[SequenceArray]:
        """Yield isolated candidates with a targeted flip in each sequence."""
        candidates = self._targeted_columns()
        if candidates:
            initial = self._sequences.copy()
            for columns in candidates:
                candidate = initial.copy()
                for row, column in enumerate(columns):
                    candidate[row, column] *= -1
                yield candidate

    def targeted_trackers(self) -> Iterator[NegacyclicTracker]:
        """Build independent children by reusing the flipped rows of one snapshot."""
        candidates = self._targeted_columns()
        if not candidates:
            return

        initial = self._sequences.copy()
        n = initial.shape[1]
        residual = self._residual.copy()
        deltas = self._deltas.reshape(4, n, residual.size).copy()
        norms = self._squared_norms.reshape(4, n).copy()
        geometry = self._geometry

        @lru_cache(maxsize=32)
        def flipped_row(
            row: int, column: int
        ) -> tuple[SequenceArray, npt.NDArray[np.int8], npt.NDArray[np.int32]]:
            sequence = initial[row].copy()
            row_deltas = deltas[row].copy()
            row_norms = norms[row].copy()
            _flip_row(sequence, row_deltas, row_norms, geometry, column)
            return sequence, row_deltas, row_norms

        for columns in candidates:
            child = NegacyclicTracker.__new__(NegacyclicTracker)
            child._geometry = geometry
            child._sequences = np.empty_like(initial)
            child._residual = residual.copy()
            child_deltas = np.empty_like(deltas)
            child_norms = np.empty_like(norms)
            for row, column in enumerate(columns):
                child._sequences[row], child_deltas[row], child_norms[row] = flipped_row(
                    row, column
                )
                # The four flips are in distinct rows, so their residual deltas add.
                child._residual += deltas[row, column]
            child._deltas = child_deltas.reshape(4 * n, residual.size)
            child._squared_norms = child_norms.reshape(4 * n)
            child._score = _squared_residual_norm(child._residual)
            yield child

    def _targeted_columns(self) -> list[FlipColumns]:
        return targeted_columns(self._deltas, self._residual, self._sequences.shape[1])

    def tabu(
        self,
        steps: int,
        rng: np.random.Generator,
        *,
        tenure: float,
        decay: float,
        noise: float,
    ) -> int:
        """Walk over a snapshot and return the number of executed steps."""
        if steps <= 0:
            return 0
        validate_tabu_weights(tenure, decay, noise)
        scale = max(tenure, noise)
        if scale <= _MAX_UNSCALED_TABU_WEIGHT:
            scale = 1.0
        samples = rng.random((steps, self._sequences.size))
        samples *= noise / scale
        delta_scores = np.empty(
            self._sequences.size, dtype=_tabu_accumulator_dtype(self._sequences.shape[1])
        )
        return self._walk(samples, delta_scores, tenure / scale, decay, base_weight=1.0 / scale)

    def _walk(
        self,
        noise: npt.NDArray[np.float64],
        delta_scores: npt.NDArray[TabuAccumulator],
        tenure: float,
        decay: float,
        *,
        base_weight: float = 1.0,
    ) -> int:
        sequences, deltas_by_lag, norms, residual, score, steps = tabu_walk(
            self._sequences.copy(),
            self._deltas.T.copy(order="C"),
            self._squared_norms.copy(),
            self._residual.copy(),
            self._score,
            self._geometry.columns,
            self._geometry.lags,
            self._geometry.signs,
            noise,
            delta_scores,
            float(tenure),
            float(decay),
            base_weight,
        )
        if score < self._score:
            self._sequences = sequences
            self._deltas = deltas_by_lag.T.copy(order="C")
            self._squared_norms = norms
            self._residual = residual
            self._score = score
        return steps


@cache
def prepare_greedy_kernel() -> None:
    """Prepare the Greedy signature without scoring any flips."""
    scratch = NegacyclicTracker(np.ones((4, 5), dtype=np.int8))
    scratch.greedy_flip(0)


def prepare_tabu_kernel(n: int) -> None:
    """Prepare the Tabu specialization needed for this sequence length."""
    _prepare_tabu_accumulator(_tabu_accumulator_dtype(n))


@cache
def _tabu_accumulator_dtype(n: int) -> type[TabuAccumulator]:
    # Each partial sum has at most m terms of magnitude 2*n plus a norm <= m.
    bound = ((n - 1) // 2) * (2 * n + 1)
    if bound <= np.iinfo(np.int16).max:
        return np.int16
    if bound <= np.iinfo(np.int32).max:
        return np.int32
    return np.int64


@cache
def _prepare_tabu_accumulator(dtype: type[TabuAccumulator]) -> None:
    scratch = NegacyclicTracker(np.ones((4, 5), dtype=np.int8))
    size = scratch.sequences.size
    scratch._walk(np.empty((0, size), dtype=np.float64), np.empty(size, dtype=dtype), 1.0, 1.0)


def _flip_row(
    row: SequenceArray,
    deltas: npt.NDArray[np.int8],
    squared_norms: npt.NDArray[np.int32],
    geometry: _UpdateGeometry,
    column: int,
) -> None:
    affected = geometry.columns[column]
    lags = geometry.lags
    old = deltas[affected, lags]
    deltas[affected, lags] = old + geometry.signs[column] * int(row[column]) * row[affected]
    squared_norms[affected] += 1 - 2 * (old & 1)
    deltas[column] *= -1
    row[column] *= -1


def _initial_residual_and_deltas(
    sequences: SequenceArray, geometry: _UpdateGeometry
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int8]]:
    n_lags = geometry.lags.size // 2
    products = sequences[:, geometry.columns[:, :n_lags]] * geometry.signs[:, :n_lags]
    products *= sequences[:, :, None]
    residual = (np.sum(products, axis=(0, 1), dtype=np.int64) // 4).astype(np.int32)

    # The backward product at a column is the forward product at its neighbor.
    deltas = products[:, geometry.columns[:, n_lags:], geometry.lags[:n_lags]]
    deltas += products
    deltas //= -2
    return residual, np.ascontiguousarray(deltas.reshape(sequences.size, n_lags))


def _squared_residual_norm(residual: npt.NDArray[np.int32]) -> int:
    wide_residual = residual.astype(np.int64)
    return int(np.dot(wide_residual, wide_residual))


@cache
def _update_geometry(n: int) -> _UpdateGeometry:
    centers = np.arange(n, dtype=np.intp)[:, None]
    lags = np.arange(1, (n + 1) // 2, dtype=np.intp)
    columns = np.concatenate((centers + lags, centers - lags), axis=1)
    signs = np.where((columns < 0) | (columns >= n), np.int8(-1), np.int8(1))
    columns %= n
    return _UpdateGeometry(columns, np.tile(lags - 1, 2), signs)
