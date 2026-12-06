"""Serial first-improvement search with an injected tracker and verifier."""

from __future__ import annotations

import time
from collections.abc import Callable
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

    @property
    def reduced_score(self) -> int:
        """Return the score used for the low-score escape threshold."""
        ...

    def flip_batch(self, start: int, stop: int) -> npt.NDArray[np.int64]:
        """Score the given range of flat flips without changing the state."""
        ...

    def accept(self, index: int) -> None:
        """Apply one flat flip and update the state and energy."""
        ...


TrackerT = TypeVar("TrackerT", bound=Tracker)


class Solver(Generic[TrackerT]):
    """Search with a fresh tracker per run and verify any zero-energy result.

    The optional Tabu operation belongs to the tracker representation. It may
    adopt a strict improvement and returns the number of steps it evaluated.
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
    ) -> None:
        self._tracker_factory = tracker_factory
        self._initial_state = initial_state
        self._verify = verify
        self._config = config
        self._observers = observers
        self._tabu_walk = tabu_walk
        self._prepare_tabu = prepare_tabu

    def solve(self, request: SolveRequest) -> SolveResult:
        """Return the best state within the candidate budget."""
        initialization_started = time.perf_counter()
        rng = np.random.default_rng(request.seed)
        tracker = self._tracker_factory(self._initial_state(request.n, rng))
        candidate_count = tracker.sequences.size
        initial_energy = tracker.energy
        initialization_elapsed = time.perf_counter() - initialization_started

        tabu_walk = self._tabu_walk if self._config.tabu_steps > 0 else None
        first_tabu_cost = min(_SCAN_BATCH_SIZE, candidate_count) + candidate_count
        if (
            initial_energy > 0
            and tabu_walk is not None
            and self._prepare_tabu is not None
            and request.candidate_budget >= first_tabu_cost
        ):
            self._prepare_tabu()

        search_started = time.perf_counter()
        self._emit(Phase.INITIALIZE, initial_energy, initial_energy, 0, 0, initialization_elapsed)
        best_sequences = tracker.sequences.copy()
        best_energy = initial_energy
        evaluations = 0

        def remember_improvement() -> None:
            nonlocal best_sequences, best_energy
            if tracker.energy < best_energy:
                best_sequences = tracker.sequences.copy()
                best_energy = tracker.energy

        while evaluations < request.candidate_budget and best_energy > 0:
            remaining = request.candidate_budget - evaluations
            phase_started = self._phase_start()
            before = tracker.energy
            scan_cost = self._greedy_scan(tracker, min(remaining, candidate_count))
            improved = tracker.energy < before
            evaluations += scan_cost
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

            tabu_steps = min(self._config.tabu_steps, remaining // candidate_count)
            can_escape = self._config.kick or (tabu_walk is not None and tabu_steps > 0)
            low_score = self._config.qwindow_high > 0 and (
                tracker.reduced_score <= self._config.qwindow_high
            )
            if improved and (not low_score or not can_escape):
                continue

            if tabu_walk is not None and tabu_steps > 0:
                phase_started = self._phase_start()
                before = tracker.energy
                steps = tabu_walk(tracker, tabu_steps, rng)
                if not 0 <= steps <= tabu_steps:
                    raise ValueError("Tabu walk reported work outside its step limit")
                tabu_cost = steps * candidate_count
                evaluations += tabu_cost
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
                if improved or (tabu_walk is not None and remaining >= first_tabu_cost):
                    continue
                break

            phase_started = self._phase_start()
            before = tracker.energy
            self._random_kick(tracker, rng)
            evaluations += 1
            self._emit(
                Phase.RANDOM_KICK,
                before,
                tracker.energy,
                1,
                1,
                self._phase_elapsed(phase_started),
            )
            remember_improvement()

        verified = best_energy == 0
        if verified:
            self._verify(best_sequences)
        return SolveResult(
            request=request,
            sequences=best_sequences,
            energy=best_energy,
            candidate_evals=evaluations,
            elapsed_seconds=initialization_elapsed + (time.perf_counter() - search_started),
            verified=verified,
        )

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

    def _phase_start(self) -> float | None:
        return time.perf_counter() if self._observers else None

    @staticmethod
    def _phase_elapsed(started: float | None) -> float:
        return time.perf_counter() - started if started is not None else 0.0

    def _emit(
        self,
        phase: Phase,
        before: int,
        after: int,
        evaluations: int,
        moves: int,
        elapsed: float,
    ) -> None:
        if not self._observers:
            return
        event = PhaseEvent(
            phase=phase,
            energy_before=before,
            energy_after=after,
            evaluations=evaluations,
            accepted_moves=moves,
            elapsed_seconds=elapsed,
        )
        for observer in self._observers:
            observer(event)
