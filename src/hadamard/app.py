"""Compose the negacyclic GS4 application at its entry point."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Protocol

import numpy as np

from .models import PhaseEvent, SearchConfig, SolveRequest, SolveResult
from .monitoring import PhaseTimings
from .negacyclic_gs4.starts import StartKind, initial_sequences
from .negacyclic_gs4.tracker import NegacyclicTracker, prepare_tabu_kernel
from .negacyclic_gs4.verification import verify_candidate
from .solver import Solver

_DEFAULT_CONFIG = SearchConfig()


class SolveMethod(Protocol):
    """Present a selected search method to the application entry point."""

    def solve(self, request: SolveRequest) -> SolveResult:
        """Execute one request and report its best verified outcome."""
        ...


@dataclass(frozen=True, slots=True)
class Application:
    """The selected search method and its optional monitoring outputs."""

    solver: SolveMethod
    timings: PhaseTimings | None
    trace: list[PhaseEvent] | None


def create_app(
    config: SearchConfig = _DEFAULT_CONFIG,
    *,
    start_kind: StartKind | str = StartKind.RANDOM,
    timings: bool = False,
    trace_phases: bool = False,
    observers: tuple[Callable[[PhaseEvent], None], ...] = (),
) -> Application:
    """Build the serial GS4 search with a fresh tracker for each solve request."""
    callbacks = list(observers)
    phase_timings = PhaseTimings() if timings else None
    phase_trace: list[PhaseEvent] | None = [] if trace_phases else None
    if phase_timings is not None:
        callbacks.append(phase_timings.record)
    if phase_trace is not None:
        callbacks.append(phase_trace.append)
    build_start = partial(initial_sequences, StartKind(start_kind))

    def tabu_walk(tracker: NegacyclicTracker, steps: int, rng: np.random.Generator) -> int:
        return tracker.tabu(
            steps, rng, tenure=config.tabu_tenure, decay=config.tabu_decay, noise=config.tabu_noise
        )

    solver = Solver(
        tracker_factory=NegacyclicTracker,
        initial_state=build_start,
        verify=verify_candidate,
        config=config,
        observers=tuple(callbacks),
        tabu_walk=tabu_walk if config.tabu_steps else None,
        prepare_tabu=prepare_tabu_kernel if config.tabu_steps else None,
        targeted_starts=NegacyclicTracker.targeted_starts
        if config.kick and config.targeted_escape
        else None,
    )
    return Application(solver, phase_timings, phase_trace)
