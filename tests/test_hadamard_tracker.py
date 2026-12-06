"""Check the new tracker against independent GS4 matrix energies."""

from itertools import product

import numpy as np
import pytest

from hadamard.models import SequenceArray
from hadamard.negacyclic_gs4.construction import build_gs4
from hadamard.negacyclic_gs4.escape import targeted_columns
from hadamard.negacyclic_gs4.tracker import (
    NegacyclicTracker,
    _squared_residual_norm,
    _tabu_accumulator_dtype,
)


def _matrix_energy(sequences: SequenceArray) -> int:
    matrix = build_gs4(sequences).astype(np.int64)
    gram = matrix @ matrix.T
    np.fill_diagonal(gram, 0)
    return int(np.sum(gram * gram) // 2)


def _sequences(n: int, seed: int) -> SequenceArray:
    return np.random.default_rng(seed).choice(np.asarray((-1, 1), dtype=np.int8), size=(4, n))


@pytest.mark.parametrize("n", (1, 2, 4, 7, 8))
def test_flip_batches_and_accepted_updates_match_the_matrix(n: int) -> None:
    initial = _sequences(n, 100 + n)[:, ::-1]
    tracker = NegacyclicTracker(initial)
    expected = initial.copy()
    assert not np.shares_memory(initial, tracker.sequences)

    for accepted in (0, n, -1):
        assert tracker.energy == _matrix_energy(expected)
        scores = np.concatenate((tracker.flip_batch(0, n), tracker.flip_batch(n, expected.size)))
        for index, score in enumerate(scores):
            flipped = expected.copy()
            row, column = divmod(index, n)
            flipped[row, column] *= -1
            assert score == _matrix_energy(flipped)

        row, column = divmod(accepted, n)
        expected[row, column] *= -1
        tracker.accept(accepted)
        np.testing.assert_array_equal(tracker.sequences, expected)
        assert tracker.energy == scores[accepted]


@pytest.mark.parametrize("limit", [0, 1, 23, 68])
def test_native_greedy_applies_only_the_first_improving_candidate(limit: int) -> None:
    initial = _sequences(17, 107)
    tracker = NegacyclicTracker(initial)
    scores = tracker.flip_batch(0, limit)
    improving = np.flatnonzero(scores < tracker.energy)
    expected_index = int(improving[0]) if improving.size else -1
    expected = initial.copy()
    if expected_index >= 0:
        row, column = divmod(expected_index, initial.shape[1])
        expected[row, column] *= -1

    assert tracker.greedy_flip(limit) == expected_index
    np.testing.assert_array_equal(tracker.sequences, expected)
    assert tracker.energy == _matrix_energy(expected)
    rebuilt = NegacyclicTracker(expected)
    np.testing.assert_array_equal(
        tracker.flip_batch(0, initial.size), rebuilt.flip_batch(0, initial.size)
    )


def test_tabu_adopts_a_consistent_improvement_and_discards_later_walk() -> None:
    tracker = NegacyclicTracker(_sequences(5, 8))
    initial_energy = tracker.energy

    assert 0 < tracker.tabu(10, np.random.default_rng(2), tenure=5.0, decay=0.7, noise=0.2) <= 10
    assert tracker.energy == _matrix_energy(tracker.sequences) == 0 < initial_energy
    best = tracker.sequences.copy()
    scores = NegacyclicTracker(best).flip_batch(0, best.size)
    np.testing.assert_array_equal(tracker.flip_batch(0, best.size), scores)

    assert tracker.tabu(3, np.random.default_rng(1), tenure=5.0, decay=0.7, noise=0.0) == 3
    np.testing.assert_array_equal(tracker.sequences, best)
    np.testing.assert_array_equal(tracker.flip_batch(0, best.size), scores)
    assert tracker.energy == 0


@pytest.mark.parametrize("tenure", [5.0, 1e308])
def test_extreme_finite_tabu_weights_preserve_delta_and_energy_caches(tenure: float) -> None:
    rng = np.random.default_rng(2)
    initial = rng.choice(np.asarray((-1, 1), dtype=np.int8), size=(4, 17))
    tracker = NegacyclicTracker(initial)

    assert 0 < tracker.tabu(80, rng, tenure=tenure, decay=0.7, noise=1e308) <= 80

    rebuilt = NegacyclicTracker(tracker.sequences)
    assert tracker.energy == _matrix_energy(tracker.sequences) == rebuilt.energy
    np.testing.assert_array_equal(
        tracker.flip_batch(0, initial.size), rebuilt.flip_batch(0, initial.size)
    )


def test_tabu_accumulator_widths_cover_the_partial_sum_bound() -> None:
    assert _tabu_accumulator_dtype(181) is np.int16
    assert _tabu_accumulator_dtype(182) is np.int32
    assert _tabu_accumulator_dtype(46_341) is np.int32
    assert _tabu_accumulator_dtype(46_342) is np.int64


@pytest.mark.parametrize("n", (181, 182))
def test_narrow_tabu_accumulator_matches_int64_when_total_score_is_wider(n: int) -> None:
    initial = np.ones((4, n), dtype=np.int8)
    narrow, wide = NegacyclicTracker(initial), NegacyclicTracker(initial)
    steps = 12
    assert narrow.energy // (64 * n) > np.iinfo(np.int16).max
    samples = np.random.default_rng(42).random((steps, initial.size)) * 0.2

    assert narrow.tabu(steps, np.random.default_rng(42), tenure=5.0, decay=0.7, noise=0.2) == (
        wide._walk(samples, np.empty(initial.size, dtype=np.int64), 5.0, 0.7)
    )

    assert narrow.energy == wide.energy
    np.testing.assert_array_equal(narrow.sequences, wide.sequences)
    np.testing.assert_array_equal(
        narrow.flip_batch(0, initial.size), wide.flip_batch(0, initial.size)
    )


def test_tracker_rejects_empty_or_nonbinary_state() -> None:
    with pytest.raises(ValueError, match="shape"):
        NegacyclicTracker(np.empty((4, 0), dtype=np.int8))
    with pytest.raises(ValueError, match="only -1 and 1"):
        NegacyclicTracker(np.zeros((4, 1), dtype=np.int8))


def test_tracker_exposes_a_read_only_live_view() -> None:
    initial = _sequences(4, 42)
    tracker = NegacyclicTracker(initial)
    view = tracker.sequences

    with pytest.raises(ValueError, match="read-only"):
        view[0, 0] *= -1
    with pytest.raises(ValueError, match="WRITEABLE"):
        view.setflags(write=True)

    tracker.accept(0)
    assert view[0, 0] == -initial[0, 0]
    np.testing.assert_array_equal(view, tracker.sequences)


def test_reduced_residual_norm_can_exceed_int32() -> None:
    n = 2400
    # Four all-ones rows give reduced residual n - 2*lag at each stored lag.
    residual = np.arange(n - 2, 0, -2, dtype=np.int32)
    expected = sum(int(value) ** 2 for value in residual)
    assert expected > np.iinfo(np.int32).max
    assert _squared_residual_norm(residual) == expected


def test_targeted_columns_spread_the_limit_over_feasible_lags_in_order() -> None:
    n = 20
    residual = np.asarray([1, 0, -1, 2], dtype=np.int32)
    deltas = np.zeros((4 * n, residual.size), dtype=np.int8)
    for row in range(4):
        deltas[row * n : row * n + 6, 0] = -1
        deltas[row * n + 10 : row * n + 16, 2] = 1
    first_lag = list(product(range(5), repeat=4))
    second_lag = list(product(range(10, 15), repeat=4))

    candidates = targeted_columns(deltas, residual, n)

    assert candidates == first_lag[::2] + [second_lag[index * 624 // 311] for index in range(312)]
    assert len(set(candidates)) == 625


def test_targeted_columns_backfill_duplicate_lag_proposals() -> None:
    n = 8
    residual = np.ones(2, dtype=np.int32)
    deltas = np.zeros((4 * n, residual.size), dtype=np.int8)
    for row in range(4):
        deltas[row * n : row * n + 5] = -1
    all_candidates = list(product(range(5), repeat=4))

    candidates = targeted_columns(deltas, residual, n)

    assert candidates[:313] == all_candidates[::2]
    assert len(candidates) == 625
    assert set(candidates) == set(all_candidates)


def test_targeted_starts_keep_a_snapshot_and_yield_independent_arrays() -> None:
    initial = _sequences(7, 107)
    tracker = NegacyclicTracker(initial)
    starts = tracker.targeted_starts()

    first = next(starts)
    np.testing.assert_array_equal(np.nonzero(first != initial), ((0, 1, 2, 3), (0, 5, 2, 1)))
    np.testing.assert_array_equal(tracker.sequences, initial)

    first[0, 0] *= -1
    tracker.accept(0)
    second = next(starts)
    np.testing.assert_array_equal(np.nonzero(second != initial), ((0, 1, 2, 3), (0, 5, 3, 1)))
    assert not np.shares_memory(first, second)
    assert not np.shares_memory(tracker.sequences, second)


def test_targeted_trackers_match_rebuilt_caches_and_own_their_state() -> None:
    initial = _sequences(7, 107)
    parent = NegacyclicTracker(initial)
    starts = list(parent.targeted_starts())
    children = parent.targeted_trackers()

    for index, (start, child) in enumerate(zip(starts, children, strict=True)):
        rebuilt = NegacyclicTracker(start)
        np.testing.assert_array_equal(child.sequences, start)
        np.testing.assert_array_equal(
            child.flip_batch(0, start.size), rebuilt.flip_batch(0, start.size)
        )
        assert child.energy == rebuilt.energy
        child.accept(0)
        if index == 0:
            np.testing.assert_array_equal(parent.sequences, initial)
            parent.accept(0)
