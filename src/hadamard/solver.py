"""Serial first-improvement search with an injected tracker and verifier."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

import numpy as np
import numpy.typing as npt

from .models import Phase, PhaseEvent, SearchConfig, SequenceArray, SolveRequest, SolveResult

_SCAN_BATCH_SIZE = 64


class Tracker(Protocol):
    """Own the mutable search state and score row-major singleton flips."""

    @property
    def sequences(self) -> SequenceArray:
        """Borrow the nonempty current sequences for reading."""
        ...

    @property
    def energy(self) -> int:
        """Return the energy of the current sequences."""
        ...

    def flip_batch(self, start: int, stop: int) -> npt.NDArray[np.int64]:
        """Score the given range of flat flips without changing the state."""
        ...

    def accept(self, index: int) -> None:
        """Apply one flat flip and update the state and energy."""
        ...


TrackerT = TypeVar("TrackerT", bound=Tracker)


@dataclass(frozen=True, slots=True, eq=False)
class _SearchOutcome:
    sequences: SequenceArray
    energy: int
    evaluations: int
    moves: int
    proposals: int = 0


class Solver(Generic[TrackerT]):
    """Search with a fresh tracker per run and verify any zero-energy result.

    The optional Tabu operation belongs to the tracker representation. It may
    adopt a strict improvement and returns the number of steps it evaluated.
    The optional targeted-start provider supplies states for independent searches.
    """

    def __init__(
        self,
        *,
        tracker_factory: Callable[[SequenceArray], TrackerT],
        initial_state: Callable[[int, np.random.Generator], SequenceArray],
        verify: Callable[[SequenceArray], None],
        config: SearchConfig,
        observers: tuple[Callable[[PhaseEvent], None], ...] = (),
        tabu_walk: Callable[[TrackerT, int, np.random.Generator], int] | None = None,
        prepare_tabu: Callable[[], None] | None = None,
        targeted_starts: Callable[[TrackerT], Iterable[SequenceArray]] | None = None,
    ) -> None:
        self._tracker_factory = tracker_factory
        self._initial_state = initial_state
        self._verify = verify
        self._config = config
        self._observers = observers
        self._tabu_walk = tabu_walk
        self._prepare_tabu = prepare_tabu
        self._targeted_starts = targeted_starts

    def solve(self, request: SolveRequest) -> SolveResult:
        """Return the best state within the candidate budget."""
        initialization_started = time.perf_counter()
        rng = np.random.default_rng(request.seed)
        tracker = self._tracker_factory(self._initial_state(request.n, rng))
        candidate_count = tracker.sequences.size
        initial_energy = tracker.energy
        initialization_elapsed = time.perf_counter() - initialization_started

        if (
            initial_energy > 0
            and self._config.tabu_steps > 0
            and self._tabu_walk is not None
            and self._prepare_tabu is not None
            and request.candidate_budget >= self._first_tabu_cost(candidate_count)
        ):
            self._prepare_tabu()

        search_started = time.perf_counter()
        self._emit(
            Phase.INITIALIZE,
            initial_energy,
            initial_energy,
            0,
            0,
            initialization_elapsed if self._observers else None,
        )
        outcome = self._search(tracker, rng, request.candidate_budget)
        verified = outcome.energy == 0
        if verified:
            self._verify(outcome.sequences)
        return SolveResult.from_sequences(
            request=request,
            sequences=outcome.sequences,
            energy=outcome.energy,
            candidate_evals=outcome.evaluations,
            elapsed_seconds=initialization_elapsed + (time.perf_counter() - search_started),
            verified=verified,
        )

    def _search(
        self,
        tracker: TrackerT,
        rng: np.random.Generator,
        budget: int,
        *,
        nested: bool = False,
    ) -> _SearchOutcome:
        candidate_count = tracker.sequences.size
        tabu_walk = self._tabu_walk if self._config.tabu_steps > 0 else None
        targeted_starts = (
            self._targeted_starts if self._config.targeted_escape and not nested else None
        )
        observed = bool(self._observers) and not nested
        best_sequences = tracker.sequences.copy()
        best_energy = tracker.energy
        plateau_energy = best_energy
        plateau_visits = 0
        evaluations = 0
        moves = 0

        def remember_improvement() -> None:
            nonlocal best_sequences, best_energy
            if tracker.energy < best_energy:
                best_sequences = tracker.sequences.copy()
                best_energy = tracker.energy

        while evaluations < budget and best_energy > 0:
            remaining = budget - evaluations
            phase_started = time.perf_counter() if observed else None
            before = tracker.energy
            scan_cost = self._greedy_scan(tracker, min(remaining, candidate_count))
            improved = tracker.energy < before
            evaluations += scan_cost
            moves += improved
            self._emit(
                Phase.GREEDY,
                before,
                tracker.energy,
                scan_cost,
                int(improved),
                self._phase_elapsed(phase_started),
            )
            remember_improvement()
            remaining -= scan_cost
            if best_energy == 0 or remaining == 0:
                break

            if improved:
                continue

            tabu_steps = min(self._config.tabu_steps, remaining // candidate_count)
            if tabu_walk is not None and tabu_steps > 0:
                phase_started = time.perf_counter() if observed else None
                before = tracker.energy
                steps = tabu_walk(tracker, tabu_steps, rng)
                if not 0 <= steps <= tabu_steps:
                    raise ValueError("Tabu walk reported work outside its step limit")
                tabu_cost = steps * candidate_count
                evaluations += tabu_cost
                moves += steps
                remaining -= tabu_cost
                self._emit(
                    Phase.TABU,
                    before,
                    tracker.energy,
                    tabu_cost,
                    steps,
                    self._phase_elapsed(phase_started),
                )
                remember_improvement()
                if tracker.energy < before:
                    continue

            if remaining == 0:
                break
            if not self._config.kick:
                if tabu_walk is not None and remaining >= self._first_tabu_cost(candidate_count):
                    continue
                break

            if targeted_starts is not None and tracker.energy <= plateau_energy:
                plateau_visits = plateau_visits + 1 if tracker.energy == plateau_energy else 0
                plateau_energy = tracker.energy
                if plateau_visits >= 2 and remaining > 1:
                    phase_started = time.perf_counter() if observed else None
                    quenched = self._quench(tracker, targeted_starts(tracker), rng, remaining)
                    targeted_starts = None
                    evaluations += quenched.evaluations
                    moves += quenched.moves
                    if quenched.energy < best_energy:
                        best_sequences, best_energy = quenched.sequences, quenched.energy
                    self._emit(
                        Phase.TARGETED,
                        plateau_energy,
                        0 if quenched.energy == 0 else tracker.energy,
                        quenched.evaluations,
                        quenched.moves,
                        self._phase_elapsed(phase_started),
                        proposals=quenched.proposals,
                    )
                    continue

            phase_started = time.perf_counter() if observed else None
            before = tracker.energy
            self._random_kick(tracker, rng)
            evaluations += 1
            moves += 1
            self._emit(
                Phase.RANDOM_KICK,
                before,
                tracker.energy,
                1,
                1,
                self._phase_elapsed(phase_started),
            )
            remember_improvement()

        return _SearchOutcome(best_sequences, best_energy, evaluations, moves)

    def _quench(
        self,
        tracker: TrackerT,
        starts: Iterable[SequenceArray],
        rng: np.random.Generator,
        budget: int,
    ) -> _SearchOutcome:
        """Search starts independently and charge each start and its nested work."""
        best_sequences = tracker.sequences.copy()
        best_energy = tracker.energy
        evaluations = 0
        moves = 0
        proposals = 0
        proposed = iter(starts)
        while budget - evaluations > 1 and best_energy > 0:
            start = next(proposed, None)
            if start is None:
                break
            limit = min(self._config.escape_quench_budget, budget - evaluations - 1)
            outcome = self._search(self._tracker_factory(start), rng, limit, nested=True)
            evaluations += 1 + outcome.evaluations
            moves += 1 + outcome.moves
            proposals += 1
            if outcome.energy < best_energy:
                best_sequences, best_energy = outcome.sequences, outcome.energy
        return _SearchOutcome(best_sequences, best_energy, evaluations, moves, proposals)

    @staticmethod
    def _first_tabu_cost(candidate_count: int) -> int:
        return min(_SCAN_BATCH_SIZE, candidate_count) + candidate_count

    @staticmethod
    def _greedy_scan(tracker: Tracker, limit: int) -> int:
        """Visit batches in order and charge every score in the accepted batch."""
        before = tracker.energy
        for start in range(0, limit, _SCAN_BATCH_SIZE):
            stop = min(start + _SCAN_BATCH_SIZE, limit)
            improving = np.flatnonzero(tracker.flip_batch(start, stop) < before)
            if improving.size:
                tracker.accept(start + int(improving[0]))
                return stop
        return limit

    @staticmethod
    def _random_kick(tracker: Tracker, rng: np.random.Generator) -> None:
        n_rows, n_columns = tracker.sequences.shape
        columns = np.asarray(rng.integers(0, n_columns, size=n_rows), dtype=np.intp)
        rows = rng.choice(n_rows, size=min(2, n_rows), replace=False)
        for row in rows:
            tracker.accept(int(row) * n_columns + int(columns[row]))

    @staticmethod
    def _phase_elapsed(started: float | None) -> float | None:
        return time.perf_counter() - started if started is not None else None

    def _emit(
        self,
        phase: Phase,
        before: int,
        after: int,
        evaluations: int,
        moves: int,
        elapsed: float | None,
        *,
        proposals: int = 0,
    ) -> None:
        if elapsed is None:
            return
        event = PhaseEvent(
            phase=phase,
            energy_before=before,
            energy_after=after,
            evaluations=evaluations,
            accepted_moves=moves,
            elapsed_seconds=elapsed,
            proposals=proposals,
        )
        for observer in self._observers:
            observer(event)
