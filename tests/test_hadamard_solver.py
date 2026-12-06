"""Exercise the injected solver's work accounting and state ownership."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest

from hadamard.models import Phase, PhaseEvent, SearchConfig, SequenceArray, SolveRequest
from hadamard.solver import Solver


class ScriptedTracker:
    def __init__(
        self,
        sequences: SequenceArray,
        move_energies: tuple[int, ...],
        improving_index: int | None = None,
    ) -> None:
        self.sequences = sequences.copy()
        self.energy = 9
        self.accepted: list[int] = []
        self._move_energies = move_energies
        self._improving_index = improving_index

    @property
    def reduced_score(self) -> int:
        return self.energy

    def flip_batch(self, start: int, stop: int) -> npt.NDArray[np.int64]:
        energies = np.full(stop - start, self.energy, dtype=np.int64)
        index = self._improving_index
        if index is not None and start <= index < stop:
            energies[index - start] = self._move_energies[len(self.accepted)]
        return energies

    def accept(self, index: int) -> None:
        row, column = divmod(index, self.sequences.shape[1])
        self.sequences[row, column] *= -1
        self.energy = self._move_energies[len(self.accepted)]
        self.accepted.append(index)
        self._improving_index = None


def all_positive(n: int, _rng: np.random.Generator) -> SequenceArray:
    return np.ones((4, n), dtype=np.int8)


def test_greedy_charges_entire_batch_and_verifies_result() -> None:
    events: list[PhaseEvent] = []
    verified: list[SequenceArray] = []
    solver = Solver(
        tracker_factory=lambda initial: ScriptedTracker(initial, (0,), improving_index=65),
        initial_state=all_positive,
        verify=verified.append,
        config=SearchConfig(tabu_steps=0, kick=False),
        observers=(events.append,),
    )

    result = solver.solve(SolveRequest(n=20, seed=3, candidate_budget=70))

    assert result.energy == 0 and result.verified
    assert result.candidate_evals == 70
    expected = np.ones((4, 20), dtype=np.int8)
    expected[3, 5] = -1
    np.testing.assert_array_equal(result.sequences, expected)
    assert len(verified) == 1
    np.testing.assert_array_equal(verified[0], expected)
    assert [event.phase for event in events] == [Phase.INITIALIZE, Phase.GREEDY]
    assert events[1].evaluations == 70
    assert events[1].accepted_moves == 1


def test_low_score_handoff_keeps_best_state_before_kick() -> None:
    events: list[PhaseEvent] = []
    verified: list[SequenceArray] = []

    def make_solver(
        observers: tuple[Callable[[PhaseEvent], None], ...] = (),
    ) -> Solver[ScriptedTracker]:
        return Solver(
            tracker_factory=lambda initial: ScriptedTracker(initial, (5, 10, 12), 0),
            initial_state=all_positive,
            verify=verified.append,
            config=SearchConfig(tabu_steps=0),
            observers=observers,
        )

    request = SolveRequest(n=1, seed=11, candidate_budget=5)
    measured = make_solver((events.append,)).solve(request)
    quiet = make_solver().solve(request)

    assert measured.energy == quiet.energy == 5
    assert measured.candidate_evals == quiet.candidate_evals == 5
    np.testing.assert_array_equal(measured.sequences, [[-1], [1], [1], [1]])
    np.testing.assert_array_equal(measured.sequences, quiet.sequences)
    assert not verified and not measured.verified
    assert [event.phase for event in events] == [Phase.INITIALIZE, Phase.GREEDY, Phase.RANDOM_KICK]
    assert events[-1].energy_after == 12


@pytest.mark.parametrize(("budget", "expected_work", "expected_steps"), [(7, 4, []), (12, 8, [2])])
def test_tabu_preparation_and_work_require_a_full_step(
    budget: int, expected_work: int, expected_steps: list[int]
) -> None:
    prepared: list[bool] = []
    requests: list[int] = []

    def walk(tracker: ScriptedTracker, steps: int, _rng: np.random.Generator) -> int:
        requests.append(steps)
        assert prepared == [True]
        tracker.accept(0)
        return 1

    solver = Solver(
        tracker_factory=lambda initial: ScriptedTracker(initial, (0,)),
        initial_state=all_positive,
        verify=lambda sequences: None,
        config=SearchConfig(tabu_steps=3, kick=False),
        tabu_walk=walk,
        prepare_tabu=lambda: prepared.append(True),
    )

    result = solver.solve(SolveRequest(n=1, seed=4, candidate_budget=budget))

    assert requests == expected_steps
    assert bool(prepared) == bool(expected_steps)
    assert result.verified == bool(expected_steps)
    assert result.candidate_evals == expected_work
