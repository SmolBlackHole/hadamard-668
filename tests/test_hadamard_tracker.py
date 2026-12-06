"""Check the new tracker against independent GS4 matrix energies."""

import numpy as np
import pytest

from hadamard.models import SequenceArray
from hadamard.negacyclic_gs4.tracker import NegacyclicTracker, _squared_residual_norm
from src.builder import build_gs4


def _matrix_energy(sequences: SequenceArray) -> int:
    matrix = build_gs4(sequences).astype(np.int64)
    gram = matrix @ matrix.T
    np.fill_diagonal(gram, 0)
    return int(np.sum(gram * gram) // 2)


def _sequences(n: int, seed: int) -> SequenceArray:
    return np.random.default_rng(seed).choice(np.asarray((-1, 1), dtype=np.int8), size=(4, n))


@pytest.mark.parametrize("n", (1, 4, 7))
def test_flip_batches_and_accepted_updates_match_the_matrix(n: int) -> None:
    initial = _sequences(n, 100 + n)
    tracker = NegacyclicTracker(initial)
    expected = initial.copy()
    assert not np.shares_memory(initial, tracker.sequences)

    for accepted in (0, n, 4 * n - 1):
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


def test_tracker_rejects_empty_or_nonbinary_state() -> None:
    with pytest.raises(ValueError, match="shape"):
        NegacyclicTracker(np.empty((4, 0), dtype=np.int8))
    with pytest.raises(ValueError, match="-1 or 1"):
        NegacyclicTracker(np.zeros((4, 1), dtype=np.int8))


def test_reduced_residual_norm_can_exceed_int32() -> None:
    n = 2400
    # Four all-ones rows give reduced residual n - 2*lag at each stored lag.
    residual = np.arange(n - 2, 0, -2, dtype=np.int32)
    expected = sum(int(value) ** 2 for value in residual)
    assert expected > np.iinfo(np.int32).max
    assert _squared_residual_norm(residual) == expected
