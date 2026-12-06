"""Exercise the injected solver's work accounting and state ownership."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pickle import dumps, loads

import numpy as np
import numpy.typing as npt
import pytest

from hadamard.models import (
    Phase,
    PhaseEvent,
    SearchConfig,
    SequenceArray,
    SolveRequest,
    SolveResult,
)
from hadamard.monitoring import RunMetrics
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


def test_solution_snapshot_is_owned_and_read_only_after_worker_pickle() -> None:
    request = SolveRequest(n=2, seed=3, candidate_budget=70)
    sequences = np.ones((4, 2), dtype=np.int8)
    sequences[1, 0] = -1
    expected = sequences[:, ::-1].copy()
    result = SolveResult.from_sequences(request, sequences[:, ::-1], 0, 0, 0.1, True)

    sequences[1, 0] = 1
    restored = loads(dumps(result))
    assert isinstance(restored, SolveResult)
    np.testing.assert_array_equal(result.sequences, expected)
    np.testing.assert_array_equal(restored.sequences, expected)
    assert restored.solved and restored.sequence_bytes == expected.tobytes()

    view = restored.sequences
    with pytest.raises(ValueError, match="read-only"):
        view[1, 1] = 1
    with pytest.raises(ValueError, match="WRITEABLE"):
        view.setflags(write=True)
    assert restored.sequences is not view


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


def test_greedy_continues_after_improvement_and_keeps_best_state_before_kick() -> None:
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

    request = SolveRequest(n=1, seed=11, candidate_budget=9)
    measured = make_solver((events.append,)).solve(request)
    quiet = make_solver().solve(request)

    assert measured.energy == quiet.energy == 5
    assert measured.candidate_evals == quiet.candidate_evals == 9
    np.testing.assert_array_equal(measured.sequences, [[-1], [1], [1], [1]])
    np.testing.assert_array_equal(measured.sequences, quiet.sequences)
    assert not verified and not measured.verified
    assert [event.phase for event in events] == [
        Phase.INITIALIZE,
        Phase.GREEDY,
        Phase.GREEDY,
        Phase.RANDOM_KICK,
    ]
    assert events[-1].energy_after == 12
    assert events[-1].best_energy == 5


@pytest.mark.parametrize(
    ("budget", "quench_cap", "expected_work", "expected_energy", "expected_starts"),
    [(11, 3, 11, 4, 1), (17, 3, 14, 0, 2), (25, 12, 23, 0, 2)],
)
def test_targeted_quenches_share_budget_and_report_one_phase(
    budget: int, quench_cap: int, expected_work: int, expected_energy: int, expected_starts: int
) -> None:
    events: list[PhaseEvent] = []
    metrics = RunMetrics()
    verified: list[SequenceArray] = []
    trackers: list[ScriptedTracker] = []
    generated: list[SequenceArray] = []

    def make_tracker(initial: SequenceArray) -> ScriptedTracker:
        energy = (9_000, 4, 0)[len(trackers)]
        tracker = ScriptedTracker(initial, (energy,) * 4)
        tracker.energy = energy
        trackers.append(tracker)
        return tracker

    def propose(_tracker: ScriptedTracker) -> Iterator[SequenceArray]:
        for rows in range(1, 4):
            start = np.ones((4, 1), dtype=np.int8)
            start[:rows] = -1
            generated.append(start)
            yield start

    solver = Solver(
        tracker_factory=make_tracker,
        initial_state=all_positive,
        verify=verified.append,
        config=SearchConfig(tabu_steps=0, escape_quench_budget=quench_cap),
        observers=(events.append, metrics.record),
        targeted_starts=propose,
    )

    result = solver.solve(SolveRequest(n=1, seed=11, candidate_budget=budget))

    assert result.candidate_evals == sum(event.evaluations for event in events) == expected_work
    assert result.energy == expected_energy
    assert len(generated) == expected_starts
    assert len(trackers) == expected_starts + 1
    assert trackers[0].energy == 9_000
    np.testing.assert_array_equal(result.sequences, generated[-1])
    (targeted,) = [event for event in events if event.phase is Phase.TARGETED]
    assert targeted.evaluations == expected_work - 9
    assert targeted.energy_before == targeted.energy_after == 9_000
    assert targeted.best_energy == expected_energy
    assert [event.phase for event in events[:-1]] == [
        Phase.INITIALIZE,
        Phase.GREEDY,
        Phase.RANDOM_KICK,
        Phase.GREEDY,
    ]
    assert len(verified) == int(expected_energy == 0)
    assert metrics.solve_phase is (Phase.TARGETED if expected_energy == 0 else None)


@pytest.mark.parametrize(
    ("n", "budget", "expected_work", "expected_steps"),
    [(1, 7, 4, []), (1, 12, 8, [2]), (17, 135, 68, []), (17, 136, 136, [1])],
)
def test_tabu_preparation_and_work_require_a_full_step(
    n: int, budget: int, expected_work: int, expected_steps: list[int]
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

    result = solver.solve(SolveRequest(n=n, seed=4, candidate_budget=budget))

    assert requests == expected_steps
    assert bool(prepared) == bool(expected_steps)
    assert result.verified == bool(expected_steps)
    assert result.candidate_evals == expected_work


def test_stalled_tabu_stops_when_budget_cannot_fund_another_scan_and_step() -> None:
    requests: list[int] = []
    events: list[PhaseEvent] = []

    def walk(_tracker: ScriptedTracker, steps: int, _rng: np.random.Generator) -> int:
        requests.append(steps)
        return steps

    solver = Solver(
        tracker_factory=lambda initial: ScriptedTracker(initial, ()),
        initial_state=all_positive,
        verify=lambda sequences: None,
        config=SearchConfig(tabu_steps=1, kick=False),
        observers=(events.append,),
        tabu_walk=walk,
    )

    result = solver.solve(SolveRequest(n=17, seed=4, candidate_budget=268))

    assert requests == [1]
    assert result.candidate_evals == 136
    assert [event.phase for event in events] == [Phase.INITIALIZE, Phase.GREEDY, Phase.TABU]
