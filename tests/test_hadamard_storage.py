"""Compatibility and transaction checks for the maintained SQLite boundary."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from hadamard.models import SearchConfig, SolveRequest, SolveResult
from hadamard.monitoring import RunMetrics
from hadamard.storage import audit_database, save_runs
from hadamard.workflow import RunRecord, RunTask, Strategy
from src.models import RunResult, SearchStats
from src.output import load_runs, save_run


def _record(seed: int, sign: int = 1) -> RunRecord:
    request = SolveRequest(n=1, seed=seed, candidate_budget=17)
    task = RunTask(Strategy.GS4, request, SearchConfig(tabu_steps=5))
    sequences = np.full((4, 1), sign, dtype=np.int8)
    result = SolveResult(request, sequences, 0, 5, 1.23456, True)
    return RunRecord(task, result, RunMetrics(greedy_moves=3, greedy_candidate_evals=5))


def test_existing_database_and_legacy_reader(tmp_path: Path) -> None:
    path = tmp_path / "history.db"
    save_run(
        path,
        RunResult(
            strategy="gs4",
            n=1,
            seed=1,
            sequences=np.ones((4, 1), dtype=np.int8),
            energy=0,
            candidate_evals=0,
            elapsed_seconds=0.0,
            stats=SearchStats(),
            verified=True,
        ),
    )
    before_audit = path.read_bytes()
    report = audit_database(path)
    assert report.ok and report.checked == report.valid == 2
    assert path.read_bytes() == before_audit

    with closing(sqlite3.connect(path)) as connection, connection:
        for table in ("runs", "solutions"):
            connection.execute(f"ALTER TABLE {table} DROP COLUMN candidate_budget")

    first, second = _record(2), _record(3, -1)
    save_runs(path, [first, second])
    archived, same, other = load_runs(path)["gs4"]["1"]
    assert [row["seed"] for row in (archived, same, other)] == [1, 2, 3]
    assert archived["candidate_budget"] is None
    assert same["candidate_budget"] == 17
    assert same["candidate_evals"] == 5
    assert same["elapsed_s"] == 1.235
    assert same["construction"] == "random"
    assert same["solver_config"] == asdict(first.task.config)
    assert same["stats"] == first.metrics.to_dict()
    assert same["solved"] and same["valid"]
    assert same["seqs_b64"] == archived["seqs_b64"]
    assert same["sha256"] == same["validation_hash"] == archived["sha256"]
    assert other["sha256"] != same["sha256"]
    assert other["class"] == other["orbit_hash"] == same["orbit_hash"] == archived["orbit_hash"]
    assert other["canonicalizer"] == "gs4-quick-orbit-v1"
    with closing(sqlite3.connect(path)) as connection:
        solution_seeds = connection.execute("SELECT seed FROM solutions ORDER BY id").fetchall()
    assert solution_seeds == [(1,), (3,)]
    report = audit_database(path)
    assert report.ok and report.checked == report.valid == 5


def test_audit_reports_malformed_rows_and_known_quarantine(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    save_runs(path, [_record(seed) for seed in range(4)])
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("UPDATE runs SET n = 1.5 WHERE seed = 1")
        connection.execute("UPDATE runs SET solved = 'broken' WHERE seed = 2")
        connection.execute(
            "UPDATE runs SET seqs_b64 = ?, valid = 0, validation_error = ? WHERE seed = 3",
            (b"broken", "invalid base64 payload"),
        )

    progress: list[tuple[int, int]] = []
    report = audit_database(path, lambda checked, total: progress.append((checked, total)))
    assert (report.checked, report.valid, report.quarantined) == (5, 2, 1)
    assert not report.ok
    assert report.failures == (
        "runs id=2 gs4 n=1.5 seed=1: invalid sequence length",
        "runs id=3 gs4 n=1 seed=2: invalid solved flag",
    )
    assert progress == [(checked, 5) for checked in range(1, 6)]


def test_missing_database_is_left_untouched(tmp_path: Path) -> None:
    path = tmp_path / "missing.db"
    save_runs(path, [])
    report = audit_database(path)
    assert not report.ok
    assert (report.checked, report.valid, report.quarantined, report.failures) == (0, 0, 0, ())
    assert not path.exists()


@pytest.mark.parametrize(("fail_after", "stored"), [(1, 0), (2, 2)])
def test_callback_failure_respects_transaction_boundary(
    tmp_path: Path, fail_after: int, stored: int
) -> None:
    path = tmp_path / "runs.db"
    failure = RuntimeError("progress callback failed")

    def progress(saved: int, total: int) -> None:
        assert total == 2
        if saved == fail_after:
            assert len(load_runs(path).get("gs4", {}).get("1", [])) == stored
            raise failure

    with pytest.raises(RuntimeError, match="progress callback failed") as raised:
        save_runs(path, [_record(1), _record(2)], progress)
    assert raised.value is failure
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM runs").fetchone() == (stored,)
        assert connection.execute("SELECT COUNT(*) FROM solutions").fetchone() == (int(stored > 0),)
