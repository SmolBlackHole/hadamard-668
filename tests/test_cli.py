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
from pathlib import Path
from typing import Self

import numpy as np
import pytest

from hadamard import cli
from hadamard.models import SearchConfig, SolveRequest, SolveResult
from hadamard.monitoring import RunMetrics
from hadamard.negacyclic_gs4.starts import StartKind
from hadamard.workflow import RunRecord, RunTask, Strategy, execute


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
    assert "--candidate-budget" in result.stdout
    assert "SQLite" in result.stdout


def test_format_time() -> None:
    assert cli._format_time(0.0005) == "500us"
    assert cli._format_time(0.5) == "500ms"
    assert cli._format_time(5.0) == "5.0s"


def test_execute_single_smoke() -> None:
    run = execute(RunTask(Strategy.GS4, SolveRequest(5, 42, 200_000), SearchConfig()))
    assert run.result.solved
    assert run.metrics.to_dict()["stats_schema_version"] == 3


def test_execute_single_paley_ng_smoke() -> None:
    run = execute(RunTask(Strategy.PALEY_NG, SolveRequest(52, 42, 1), SearchConfig()))
    assert run.result.solved
    assert run.result.sequences.shape == (4, 52)


def test_recursive_construct_is_outside_the_production_cli() -> None:
    result = _run_cli("--strategy", "construct", "--no-output")
    assert result.returncode == 2
    assert "invalid choice" in result.stderr


def test_parallel_sweep_persists_rewrite_results_and_audits_them(tmp_path: Path) -> None:
    db = tmp_path / "sweep.db"
    result = _run_cli(
        "--sweep",
        "gs4",
        "1",
        "17",
        "--seeds",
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
    assert "DB audit: 8/8 valid" in result.stdout

    with closing(sqlite3.connect(db)) as connection:
        rows = connection.execute(
            "SELECT n, seed, candidate_evals, stats_json FROM runs ORDER BY id"
        ).fetchall()
    assert [(n, seed) for n, seed, _, _ in rows] == [(1, 42), (1, 43), (17, 42), (17, 43)]
    assert rows[2][2] == 6_948
    for _, _, evaluations, stats_json in rows:
        stats = json.loads(stats_json)
        assert stats["stats_schema_version"] == 3
        assert sum(event["evaluations"] for event in stats["phase_events"]) == evaluations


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
        result = SolveResult(
            request=request,
            sequences=np.ones((4, request.n), dtype=np.int8),
            energy=energy,
            candidate_evals=request.candidate_budget,
            elapsed_seconds=1.0,
            verified=energy == 0,
        )
        return RunRecord(task, result, RunMetrics())

    def reverse_futures(
        futures: Iterable[Future[RunRecord]],
    ) -> Iterator[Future[RunRecord]]:
        return reversed(list(futures))

    times = iter((0.0, 0.6, 1.2, 1.8))
    monkeypatch.setattr(cli, "ProcessPoolExecutor", ImmediatePool)
    monkeypatch.setattr(cli, "as_completed", reverse_futures)
    monkeypatch.setattr(cli, "execute", fake_execute)
    monkeypatch.setattr(cli.time, "perf_counter", lambda: next(times))
    tasks = [
        RunTask(Strategy.GS4, SolveRequest(5, seed, 100), SearchConfig()) for seed in (1, 2, 3)
    ]

    results = cli._execute_all(tasks, workers=2)
    output = capsys.readouterr().out

    assert [record.result.request.seed for record in results] == [1, 3]
    assert "[3/3] solved=1 failed=1 best_e=0" in output
    assert "seed=2 FAILED: boom" in output


def test_worker_ignores_sigint(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[signal.Signals, signal.Handlers]] = []

    def record_signal(sig: signal.Signals, handler: signal.Handlers) -> signal.Handlers:
        calls.append((sig, handler))
        return signal.SIG_DFL

    monkeypatch.setattr(cli.signal, "signal", record_signal)

    cli._ignore_sigint()

    assert calls == [(signal.SIGINT, signal.SIG_IGN)]


def test_run_plan_and_save_progress(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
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
    assert "DB write [1/1]" in output
