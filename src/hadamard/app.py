"""Compose the negacyclic GS4 application at its entry point."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import numpy as np

from .models import PhaseEvent, SearchConfig
from .negacyclic_gs4.starts import StartKind, initial_sequences
from .negacyclic_gs4.tracker import NegacyclicTracker, prepare_tabu_kernel
from .negacyclic_gs4.verification import verify_candidate
from .solver import Solver

_DEFAULT_CONFIG = SearchConfig()


def create_solver(
    config: SearchConfig = _DEFAULT_CONFIG,
    *,
    start_kind: StartKind | str = StartKind.RANDOM,
    observers: tuple[Callable[[PhaseEvent], None], ...] = (),
) -> Solver[NegacyclicTracker]:
    """Build the serial GS4 search with a fresh tracker for each solve request."""
    build_start = partial(initial_sequences, StartKind(start_kind))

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
        tabu_walk=tabu_walk,
        prepare_tabu=prepare_tabu_kernel,
        targeted_starts=NegacyclicTracker.targeted_starts,
    )
