"""Exercise the CLI, including an actual two-worker sweep."""

from __future__ import annotations

import json
import os
import signal
import sqlite3
import subprocess
import sys
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future
from contextlib import closing
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Self

import numpy as np
import pytest

from hadamard import batch, cli
from hadamard.models import SearchConfig, SolveRequest, SolveResult
from hadamard.monitoring import RunMetrics
from hadamard.negacyclic_gs4.starts import StartKind
from hadamard.workflow import RunRecord, RunTask, SearchOptions, Strategy, execute
from scripts import bench_starts


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    return subprocess.run(
        [sys.executable, "run.py", *args],
        cwd=Path(__file__).parents[1],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def test_run_help_works() -> None:
    result = _run_cli("--help")
    assert result.returncode == 0, result.stderr
    assert "--symmetric-bs" not in result.stdout
    for flag in ("--order", "--runs", "--candidate-budget", "--no-targeted-escape", "--timings"):
        assert flag in result.stdout
    for obsolete in (
        "--sweep",
        "--seeds",
        "--tabu-",
        "--no-tabu",
        "--no-kick",
        "--escape-quench-budget",
    ):
        assert obsolete not in result.stdout
    assert "SQLite" in result.stdout


def test_format_time() -> None:
    assert cli._format_time(0.0005) == "500us"
    assert cli._format_time(0.5) == "500ms"
    assert cli._format_time(5.0) == "5.0s"


@pytest.mark.parametrize("fail_cyclic", [False, True])
def test_start_benchmark_groups_one_batch_by_mode(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], fail_cyclic: bool
) -> None:
    calls: list[int] = []

    def run_task(task: RunTask) -> RunRecord:
        if (
            fail_cyclic
            and isinstance(task.method, SearchOptions)
            and task.method.start_kind is StartKind.CYCLIC
            and task.request.seed == 42
        ):
            raise ValueError("bad start")
        return execute(task)

    def run_batch(tasks: tuple[RunTask, ...], *, workers: int) -> batch.BatchResult:
        calls.append(workers)
        return batch.run_batch(tasks, execute_task=run_task)

    monkeypatch.setattr(bench_starts, "run_batch", run_batch)
    if fail_cyclic:
        with pytest.raises(RuntimeError, match="cyclic: 1/2 runs failed: seed=42: bad start"):
            bench_starts.run_sweep(1, 2, 1, workers=4)
    else:
        records = bench_starts.run_sweep(1, 2, 1, workers=4)
        assert [record.result.request.seed for record in records] == [42, 43, 42, 43]
        assert [record.method for record in records] == [
            SearchOptions(SearchConfig(targeted_escape=False), kind)
            for kind in (StartKind.RANDOM, StartKind.CYCLIC)
            for _ in range(2)
        ]

    assert calls == [4]
    assert "random: n=1 2/2 solved" in capsys.readouterr().out


def test_execute_single_smoke() -> None:
    run = execute(RunTask(SolveRequest(5, 42, 200_000), SearchOptions()))
    assert run.result.solved
    assert run.metrics.to_dict()["stats_schema_version"] == 4


def test_execute_single_paley_ng_smoke() -> None:
    run = execute(RunTask(SolveRequest(52, 42, 1), Strategy.PALEY_NG))
    assert run.result.solved
    assert run.result.sequences.shape == (4, 52)


def test_recursive_construct_is_outside_the_production_cli() -> None:
    result = _run_cli("--strategy", "construct", "--no-output")
    assert result.returncode == 2
    assert "invalid choice" in result.stderr


def test_parallel_sweep_saves_runs_with_optional_phase_metrics(tmp_path: Path) -> None:
    db = tmp_path / "sweep.db"
    result = _run_cli(
        "--order",
        "4",
        "68",
        "--runs",
        "2",
        "--workers",
        "2",
        "--candidate-budget",
        "30000",
        "--trace-phases",
        "--output",
        str(db),
    )
    assert result.returncode == 0, result.stderr
    assert "Auditing database" not in result.stdout

    with closing(sqlite3.connect(db)) as connection:
        rows = connection.execute(
            "SELECT states.n, runs.seed, runs.candidate_evals, runs.stats_json "
            "FROM runs JOIN states ON states.id = runs.state_id ORDER BY runs.id"
        ).fetchall()
    assert [(n, seed) for n, seed, _, _ in rows] == [(1, 42), (1, 43), (17, 42), (17, 43)]
    assert rows[2][2] == 6_948
    for _, _, evaluations, stats_json in rows:
        stats = json.loads(stats_json)
        assert stats["stats_schema_version"] == 4
        assert sum(event["evaluations"] for event in stats["phase_events"]) == evaluations
    audit = _run_cli("--check", str(db))
    assert audit.returncode == 0, audit.stderr
    assert "states valid, 0 quarantined" in audit.stdout


@pytest.mark.parametrize("workers", [1, 2])
def test_sweep_reports_partial_failure_and_keeps_saved_successes(
    tmp_path: Path, workers: int
) -> None:
    db = tmp_path / "partial.db"
    result = _run_cli(
        "--strategy",
        "paley-ng",
        "--order",
        "8",
        "--order",
        "12",
        "--workers",
        str(workers),
        "--start-kind",
        "cyclic",
        "--output",
        str(db),
    )

    assert result.returncode == 1, result.stderr
    assert "n=3 FAILED:" in result.stdout
    assert "1/2 runs failed." in result.stdout
    assert "start=" not in result.stdout
    with closing(sqlite3.connect(db)) as connection:
        rows = connection.execute(
            "SELECT states.n, runs.seed, states.verified, runs.start_kind, "
            "runs.solver_config_json, runs.stats_json "
            "FROM runs JOIN states ON states.id = runs.state_id"
        ).fetchall()
    assert rows == [(2, None, 1, None, None, None)]
    audit = _run_cli("--check", str(db))
    assert audit.returncode == 0, audit.stderr
    assert "1/1 states valid, 0 quarantined" in audit.stdout


def test_legacy_or_foreign_output_is_rejected_before_solving(tmp_path: Path) -> None:
    db = tmp_path / "foreign.db"
    with closing(sqlite3.connect(db)) as connection:
        connection.execute("CREATE TABLE unrelated (id INTEGER PRIMARY KEY)")
    original = db.read_bytes()

    result = _run_cli("--order", "4", "--output", str(db))

    assert result.returncode == 1
    assert "Database error:" in result.stderr
    assert result.stdout == ""
    assert db.read_bytes() == original


def test_windows_worker_limit_uses_the_effective_worker_count(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(batch, "sys", SimpleNamespace(platform="win32"))
    flags = ["--strategy", "paley-ng", "--order", "8", "--workers", "62", "--no-output"]

    assert cli.main(flags) == 0
    capsys.readouterr()

    with pytest.raises(SystemExit) as error:
        cli.main([*flags, "--runs", "62"])

    assert error.value.code == 2
    assert "Windows supports at most 61 worker processes" in capsys.readouterr().err


def test_parallel_progress_is_compact_and_preserves_result_order(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class ImmediatePool:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def submit(
            self, function: Callable[[RunTask], RunRecord], task: RunTask
        ) -> Future[RunRecord]:
            future: Future[RunRecord] = Future()
            try:
                future.set_result(function(task))
            except Exception as error:
                future.set_exception(error)
            return future

    def fake_execute(task: RunTask) -> RunRecord:
        request = task.request
        if request.seed == 2:
            raise RuntimeError("boom")
        energy = 0 if request.seed == 1 else 64 * request.n
        result = SolveResult.from_sequences(
            request=request,
            sequences=np.ones((4, request.n), dtype=np.int8),
            energy=energy,
            candidate_evals=request.candidate_budget,
            elapsed_seconds=1.0,
            verified=energy == 0,
        )
        return RunRecord(result, task.method, RunMetrics())

    def reverse_futures(
        futures: Iterable[Future[RunRecord]],
    ) -> Iterator[Future[RunRecord]]:
        return reversed(list(futures))

    times = iter((0.0, 0.6, 1.2, 1.8))
    monkeypatch.setattr(batch, "ProcessPoolExecutor", ImmediatePool)
    monkeypatch.setattr(batch, "as_completed", reverse_futures)
    monkeypatch.setattr(cli, "run_batch", partial(batch.run_batch, execute_task=fake_execute))
    monkeypatch.setattr(cli.time, "perf_counter", lambda: next(times))
    tasks = [RunTask(SolveRequest(5, seed, 100), SearchOptions()) for seed in (1, 2, 3)]

    results = cli._run_tasks(tasks, workers=2, timings=False)
    output = capsys.readouterr().out

    assert [record.result.request.seed for record in results.records] == [1, 3]
    (failure,) = results.failures
    assert failure.task is tasks[1]
    assert failure.message == "boom"
    assert "[3/3] solved=1 failed=1 best_e=0" in output
    assert "seed=2 FAILED: boom" in output


def test_serial_batch_notifies_observer_before_starting_the_next_task() -> None:
    tasks = [RunTask(SolveRequest(n, 42, 1), Strategy.PALEY_NG) for n in (2, 3, 4)]
    log: list[tuple[str, int]] = []

    def run_task(task: RunTask) -> RunRecord:
        log.append(("start", task.request.n))
        return execute(task)

    def observe(completed: int, outcome: batch.RunOutcome) -> None:
        kind = "failure" if isinstance(outcome, batch.RunFailure) else "record"
        log.append((kind, completed))

    result = batch.run_batch(tasks, execute_task=run_task, on_complete=observe)

    assert log == [
        ("start", 2),
        ("record", 1),
        ("start", 3),
        ("failure", 2),
        ("start", 4),
        ("record", 3),
    ]
    assert [record.result.request.n for record in result.records] == [2, 4]
    assert [failure.task.request.n for failure in result.failures] == [3]


def test_worker_ignores_sigint(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[signal.Signals, signal.Handlers]] = []

    def record_signal(sig: signal.Signals, handler: signal.Handlers) -> signal.Handlers:
        calls.append((sig, handler))
        return signal.SIG_DFL

    monkeypatch.setattr(batch.signal, "signal", record_signal)

    batch._ignore_sigint()

    assert calls == [(signal.SIGINT, signal.SIG_IGN)]


def test_run_plan_and_saved_count(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "runs.db"
    result = cli.main(
        [
            "--order",
            "4",
            "--seed",
            "7",
            "--candidate-budget",
            "100",
            "--start-kind",
            StartKind.CYCLIC,
            "--output",
            str(path),
        ]
    )
    output = capsys.readouterr().out

    assert result == 0
    assert "Search: strategy=gs4 n=1 order=4 runs=1 seeds=7" in output
    assert "budget=100 candidate evaluations/run workers=1" in output
    assert f"Saving 1 run to {path}" in output
    assert f"Saved 1 run to {path}." in output


def test_terminal_failure_after_commit_is_not_reported_as_database_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "runs.db"

    def print_without_save_confirmation(*values: object, **_kwargs: object) -> None:
        if values and str(values[0]).startswith("Saved"):
            raise OSError("output unavailable")

    monkeypatch.setattr(cli, "print", print_without_save_confirmation, raising=False)

    with pytest.raises(OSError, match="output unavailable"):
        cli.main(["--strategy", "paley-ng", "--order", "8", "--output", str(db)])

    assert "Database error" not in capsys.readouterr().err
    with closing(sqlite3.connect(db)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM runs").fetchone() == (1,)
