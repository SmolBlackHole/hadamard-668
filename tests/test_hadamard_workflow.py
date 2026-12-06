"""Verify that the workflow returns the solver result and observes its work."""

from dataclasses import replace

import numpy as np

from hadamard.models import Phase, SearchConfig, SolveRequest
from hadamard.negacyclic_gs4.verification import verify_candidate
from hadamard.workflow import RunTask, SearchOptions, Strategy, execute, plan_runs


def test_plan_runs_pairs_seeds_across_lengths_in_request_order() -> None:
    method = SearchOptions()
    tasks = plan_runs(
        (17, 1), method, runs=2, first_seed=7, candidate_budget=123, trace_phases=True
    )

    assert [(task.request.n, task.request.seed) for task in tasks] == [
        (17, 7),
        (17, 8),
        (1, 7),
        (1, 8),
    ]
    assert all(task.request.candidate_budget == 123 for task in tasks)
    assert all(task.method is method and task.trace_phases for task in tasks)


def test_workflow_partitions_targeted_work_and_collects_trace_on_request() -> None:
    task = RunTask(
        request=SolveRequest(n=43, seed=0, candidate_budget=1_000_000),
        method=SearchOptions(config=SearchConfig(escape_quench_budget=1)),
    )
    traced = execute(replace(task, trace_phases=True))
    quiet = execute(task)
    stats = traced.metrics.to_dict()
    events = traced.metrics.events
    (targeted,) = (event for event in events if event.phase is Phase.TARGETED)

    assert traced.result.energy == quiet.result.energy == 5_504
    assert traced.result.candidate_evals == quiet.result.candidate_evals
    assert traced.result.candidate_evals == traced.metrics.total_candidate_evals
    np.testing.assert_array_equal(traced.result.sequences, quiet.result.sequences)
    assert targeted.evaluations == 1_250 and targeted.proposals == 625
    assert stats["stats_schema_version"] == 4
    assert stats["targeted_quenches"] == stats["quench_candidate_evals"] == 625
    assert sum(event.evaluations for event in events) == traced.result.candidate_evals
    assert quiet.metrics.to_dict()["phase_events"] == []


def test_workflow_returns_a_verified_paley_reference() -> None:
    task = RunTask(
        request=SolveRequest(n=52, seed=42, candidate_budget=1),
        method=Strategy.PALEY_NG,
    )
    record = execute(task)

    assert record.method is Strategy.PALEY_NG and record.result.request is task.request
    assert record.result.solved and record.result.sequences.shape == (4, 52)
    assert record.result.candidate_evals == record.metrics.total_candidate_evals == 0
    verify_candidate(record.result.sequences)
