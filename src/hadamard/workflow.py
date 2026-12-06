"""Execute a single search or exact construction."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from time import perf_counter
from typing import Literal, assert_never

from .app import create_solver
from .models import SearchConfig, SolveRequest, SolveResult
from .monitoring import RunMetrics
from .negacyclic_gs4.construction import paley_ng_sequences
from .negacyclic_gs4.starts import StartKind
from .negacyclic_gs4.verification import verify_candidate


class Strategy(StrEnum):
    """Choose how to obtain four negacyclic GS4 sequences."""

    GS4 = "gs4"
    PALEY_NG = "paley-ng"


@dataclass(frozen=True, slots=True)
class SearchOptions:
    """Configure heuristic GS4 search and its initial sequences."""

    config: SearchConfig = field(default_factory=SearchConfig)
    start_kind: StartKind = StartKind.RANDOM


RunMethod = SearchOptions | Literal[Strategy.PALEY_NG]


def strategy_for(method: RunMethod) -> Strategy:
    """Return the public name of the selected run method."""
    return Strategy.GS4 if isinstance(method, SearchOptions) else method


@dataclass(frozen=True, slots=True)
class RunTask:
    """Describe one run so a worker can configure it independently."""

    request: SolveRequest
    method: RunMethod
    trace_phases: bool = False


@dataclass(frozen=True, slots=True, eq=False)
class RunRecord:
    """Retain a result together with its method and measurements."""

    result: SolveResult
    method: RunMethod
    metrics: RunMetrics


def execute(task: RunTask) -> RunRecord:
    """Execute one task and collect its phase metrics."""
    metrics = RunMetrics(trace_phases=task.trace_phases)
    match task.method:
        case SearchOptions(config=config, start_kind=start_kind):
            solver = create_solver(config, start_kind=start_kind, observers=(metrics.record,))
            result = solver.solve(task.request)
        case Strategy.PALEY_NG:
            started = perf_counter()
            sequences = paley_ng_sequences(task.request.n)
            verify_candidate(sequences)
            result = SolveResult.from_sequences(
                task.request, sequences, 0, 0, perf_counter() - started, True
            )
        case _ as method:
            assert_never(method)
    return RunRecord(result, task.method, metrics)
