"""Compose the negacyclic GS4 application at its entry point."""

from __future__ import annotations

from functools import lru_cache, partial
from time import perf_counter

import numpy as np

from .models import PhaseObserver, SearchConfig, SequenceArray, SolveRequest, SolveResult
from .negacyclic_gs4.construction import paley_ng_sequences
from .negacyclic_gs4.starts import StartKind, initial_sequences
from .negacyclic_gs4.tracker import NegacyclicTracker, prepare_greedy_kernel, prepare_tabu_kernel
from .negacyclic_gs4.verification import verify_candidate
from .solver import Solver

_DEFAULT_CONFIG = SearchConfig()


def create_solver(
    config: SearchConfig = _DEFAULT_CONFIG,
    *,
    start_kind: StartKind = StartKind.RANDOM,
    observers: tuple[PhaseObserver, ...] = (),
) -> Solver[NegacyclicTracker]:
    """Build the serial GS4 search with a fresh tracker for each solve request."""
    build_start = partial(initial_sequences, start_kind)

    def tabu_walk(tracker: NegacyclicTracker, steps: int, rng: np.random.Generator) -> int:
        return tracker.tabu(
            steps, rng, tenure=config.tabu_tenure, decay=config.tabu_decay, noise=config.tabu_noise
        )

    return Solver(
        tracker_factory=NegacyclicTracker,
        initial_state=build_start,
        verify=verify_candidate,
        config=config,
        observers=observers,
        greedy_flip=NegacyclicTracker.greedy_flip,
        prepare_greedy=prepare_greedy_kernel,
        tabu_walk=tabu_walk,
        prepare_tabu=prepare_tabu_kernel,
        targeted_starts=NegacyclicTracker.targeted_trackers,
    )


@lru_cache(maxsize=8)
def _verified_paley_sequences(n: int) -> SequenceArray:
    sequences = paley_ng_sequences(n)
    verify_candidate(sequences)
    return np.frombuffer(sequences.tobytes(), dtype=np.int8).reshape(sequences.shape)


def solve_paley(request: SolveRequest) -> SolveResult:
    """Return the verified Paley/Ito construction for this length."""
    started = perf_counter()
    sequences = _verified_paley_sequences(request.n)
    return SolveResult.from_sequences(request, sequences, 0, 0, perf_counter() - started, True)
