"""Execute a single search or exact construction."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from time import perf_counter

from .app import create_app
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
class RunTask:
    """Describe one run so a worker can configure it independently."""

    strategy: Strategy
    request: SolveRequest
    config: SearchConfig
    start_kind: StartKind = StartKind.RANDOM
    trace_phases: bool = False


@dataclass(frozen=True, slots=True, eq=False)
class RunRecord:
    """Retain the task, its result and the measurements for reporting."""

    task: RunTask
    result: SolveResult
    metrics: RunMetrics


def execute(task: RunTask) -> RunRecord:
    """Execute one task and collect its phase metrics."""
    metrics = RunMetrics(trace_phases=task.trace_phases)
    if task.strategy is Strategy.PALEY_NG:
        started = perf_counter()
        sequences = paley_ng_sequences(task.request.n)
        verify_candidate(sequences)
        result = SolveResult(task.request, sequences, 0, 0, perf_counter() - started, True)
    else:
        app = create_app(task.config, start_kind=task.start_kind, observers=(metrics.record,))
        result = app.solver.solve(task.request)
    return RunRecord(task, result, metrics)
