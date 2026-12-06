"""Exact, incremental tracking of negacyclic GS4 single flips."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from sys import float_info

import numpy as np
import numpy.typing as npt

from ..models import SequenceArray, validate_tabu_weights
from .escape import targeted_columns
from .kernels import tabu_walk
from .state import validate_sequences

# Keep the three weight terms and a signed 64-bit candidate score within float64.
_MAX_UNSCALED_TABU_WEIGHT = float_info.max / (4.0 * (1 << 63))


@dataclass(frozen=True, slots=True)
class _UpdateGeometry:
    """Affected columns, lag offsets, and negacyclic signs for each flip."""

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
        self._residual = _reduced_residual(self._sequences)
        self._score = _squared_residual_norm(self._residual)
        self._deltas = _single_flip_deltas(self._sequences)
        self._squared_norms = np.asarray(
            np.sum(self._deltas * self._deltas, axis=1, dtype=np.int32), dtype=np.int32
        )
        self._geometry = _update_geometry(self._sequences.shape[1])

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
        sequence, column = divmod(index, n)
        delta = self._deltas[index]
        self._score += int(2 * np.dot(self._residual, delta) + self._squared_norms[index])
        self._residual += delta

        row = self._sequences[sequence]
        affected = self._geometry.columns[column]
        lags = self._geometry.lags[column]
        signs = self._geometry.signs[column]
        delta_rows = sequence * n + affected
        old = self._deltas[delta_rows, lags]
        updated = old + signs * int(row[column]) * row[affected]
        self._squared_norms[delta_rows] += updated * updated - old * old
        self._deltas[delta_rows, lags] = updated
        self._deltas[index] *= -1
        row[column] *= -1

    def targeted_starts(self) -> Iterator[SequenceArray]:
        """Yield isolated candidates with a targeted flip in each sequence."""
        candidates = targeted_columns(self._deltas, self._residual, self._sequences.shape[1])
        if candidates:
            initial = self._sequences.copy()
            for columns in candidates:
                candidate = initial.copy()
                for row, column in enumerate(columns):
                    candidate[row, column] *= -1
                yield candidate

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
        samples = (noise / scale) * rng.random((steps, *self._sequences.shape))
        return self._walk(samples, tenure / scale, decay, base_weight=1.0 / scale)

    def _walk(
        self,
        noise: npt.NDArray[np.float64],
        tenure: float,
        decay: float,
        *,
        base_weight: float = 1.0,
    ) -> int:
        sequences, deltas, norms, residual, score, steps = tabu_walk(
            self._sequences.copy(),
            self._deltas.copy(),
            self._squared_norms.copy(),
            self._residual.copy(),
            self._score,
            self._geometry.columns,
            self._geometry.lags,
            self._geometry.signs,
            noise,
            float(tenure),
            float(decay),
            base_weight,
        )
        if score < self._score:
            self._sequences = sequences
            self._deltas = deltas
            self._squared_norms = norms
            self._residual = residual
            self._score = score
        return steps


@cache
def prepare_tabu_kernel() -> None:
    """Prepare the normal Tabu signature without steps, candidate work, or RNG."""
    scratch = NegacyclicTracker(np.ones((4, 5), dtype=np.int8))
    scratch._walk(np.empty((0, *scratch.sequences.shape), dtype=np.float64), 1.0, 1.0)


def _reduced_residual(sequences: SequenceArray) -> npt.NDArray[np.int32]:
    n = sequences.shape[1]
    positions = np.arange(n, dtype=np.intp)[:, None]
    lags = np.arange(1, (n + 1) // 2, dtype=np.intp)[None, :]
    unwrapped = positions + lags
    signs = np.where(unwrapped < n, 1, -1).astype(np.int32)
    values = sequences.astype(np.int32)
    residual = np.sum(
        values[:, :, None] * values[:, unwrapped % n] * signs, axis=(0, 1), dtype=np.int64
    )
    return (np.asarray(residual, dtype=np.int64) // 4).astype(np.int32)


def _squared_residual_norm(residual: npt.NDArray[np.int32]) -> int:
    wide_residual = residual.astype(np.int64)
    return int(np.dot(wide_residual, wide_residual))


def _single_flip_deltas(sequences: SequenceArray) -> npt.NDArray[np.int8]:
    n = sequences.shape[1]
    m = (n - 1) // 2
    columns = np.arange(n, dtype=np.intp)[:, None]
    lags = np.arange(1, m + 1, dtype=np.intp)[None, :]
    forward = (columns + lags) % n
    backward = (columns - lags) % n
    forward_sign = np.where(columns + lags < n, 1, -1)
    backward_sign = np.where(backward + lags < n, 1, -1)
    values = sequences.astype(np.int16)
    delta = (
        -2
        * values[:, :, None]
        * (forward_sign * values[:, forward] + backward_sign * values[:, backward])
    )
    return (delta // 4).reshape(4 * n, m).astype(np.int8)


@cache
def _update_geometry(n: int) -> _UpdateGeometry:
    centers = np.arange(n)[:, None]
    columns = np.broadcast_to(np.arange(n), (n, n))
    distance = np.abs(columns - centers)
    lag = np.minimum(distance, n - distance)
    valid = (lag > 0) & (distance != n - distance)
    width = np.count_nonzero(valid[0])
    order = np.argsort(~valid, axis=1, kind="stable")[:, :width]
    signs = np.where(distance < n - distance, 1, -1)
    return _UpdateGeometry(
        np.take_along_axis(columns, order, axis=1).astype(np.intp),
        np.take_along_axis(lag, order, axis=1).astype(np.intp) - 1,
        np.take_along_axis(signs, order, axis=1).astype(np.int8),
    )
