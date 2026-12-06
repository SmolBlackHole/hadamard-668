"""Compatibility and transaction checks for the maintained SQLite boundary."""

from __future__ import annotations

import sqlite3
from base64 import b64encode
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
from json import loads
from pathlib import Path

import numpy as np
import pytest

from hadamard.models import SearchConfig, SolveRequest, SolveResult
from hadamard.monitoring import RunMetrics
from hadamard.storage import audit_database, migrate_database, save_runs
from hadamard.workflow import RunRecord, RunTask, SearchOptions, Strategy, execute


def _record(seed: int, sign: int = 1) -> RunRecord:
    request = SolveRequest(n=1, seed=seed, candidate_budget=17)
    sequences = np.full((4, 1), sign, dtype=np.int8)
    result = SolveResult.from_sequences(request, sequences, 0, 5, 1.23456, True)
    return RunRecord(
        result,
        SearchOptions(config=SearchConfig(tabu_steps=5)),
        RunMetrics(greedy_moves=3, greedy_candidate_evals=5),
    )


def _create_pre_identity_archive(path: Path) -> None:
    columns = """
        id INTEGER PRIMARY KEY,
        strategy TEXT NOT NULL,
        n INTEGER NOT NULL,
        seed INTEGER NOT NULL,
        sha256 TEXT NOT NULL,
        seqs_b64 TEXT NOT NULL,
        energy INTEGER NOT NULL DEFAULT 0,
        solver_e INTEGER NOT NULL DEFAULT 0,
        elapsed_s REAL NOT NULL DEFAULT 0,
        iterations INTEGER NOT NULL DEFAULT 0,
        class_hash TEXT,
        stats_json TEXT
    """
    payload = bytes([1, 1, 1, 1])
    digest = sha256(payload).hexdigest()
    encoded = b64encode(payload).decode("ascii")
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(f"CREATE TABLE runs ({columns}, solved INTEGER NOT NULL)")
        connection.execute(f"CREATE TABLE solutions ({columns}, UNIQUE (sha256))")
        connection.execute(
            "INSERT INTO runs (strategy, n, seed, sha256, seqs_b64, solved, stats_json) "
            "VALUES ('gs4', 1, 1, ?, ?, 1, '{\"stats_schema_version\": 2}')",
            (digest, encoded),
        )
        connection.execute(
            "INSERT INTO solutions (strategy, n, seed, sha256, seqs_b64, class_hash) "
            "VALUES ('gs4', 1, 1, ?, ?, 'old-class')",
            (digest, encoded),
        )
        connection.execute(
            "INSERT INTO solutions (strategy, n, seed, sha256, seqs_b64, class_hash) "
            "VALUES ('gs4', 1, 9, ?, 'AAAAAA==', 'bad-state')",
            (sha256(bytes(4)).hexdigest(),),
        )


def test_migrate_pre_identity_database_and_append_new_runs(tmp_path: Path) -> None:
    path = tmp_path / "history.db"
    _create_pre_identity_archive(path)

    migration = migrate_database(path)
    assert (migration.checked, migration.valid, migration.quarantined) == (3, 2, 1)
    before_audit = path.read_bytes()
    report = audit_database(path)
    assert report == migration and report.ok
    assert path.read_bytes() == before_audit
    assert migrate_database(path) == migration

    with closing(sqlite3.connect(path)) as connection:
        rejected = connection.execute(
            "SELECT seqs_b64, class_hash, valid, validation_error FROM solutions WHERE seed=9"
        ).fetchone()
    assert rejected == ("AAAAAA==", "bad-state", 0, "GS4 state must contain only -1 and 1")

    first, second = _record(2), _record(3, -1)
    save_runs(path, [first, second])
    with closing(sqlite3.connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        archived, same, other = connection.execute("SELECT * FROM runs ORDER BY id").fetchall()
        solution_seeds = connection.execute(
            "SELECT seed FROM solutions WHERE valid=1 ORDER BY id"
        ).fetchall()

    assert [row["seed"] for row in (archived, same, other)] == [1, 2, 3]
    assert loads(archived["stats_json"]) == {"stats_schema_version": 2}
    assert archived["candidate_budget"] is None
    assert same["candidate_budget"] == 17
    assert same["candidate_evals"] == 5
    assert same["elapsed_s"] == 1.235
    assert same["construction"] == "random"
    assert loads(same["solver_config_json"]) == asdict(SearchConfig(tabu_steps=5))
    assert loads(same["stats_json"]) == first.metrics.to_dict()
    assert same["solved"] and same["valid"]
    assert same["seqs_b64"] == archived["seqs_b64"]
    assert same["sha256"] == same["validation_hash"] == archived["sha256"]
    assert other["sha256"] != same["sha256"]
    assert (
        other["class_hash"] == other["orbit_hash"] == same["orbit_hash"] == archived["orbit_hash"]
    )
    assert other["canonicalizer"] == "gs4-quick-orbit-v1"
    assert [row["seed"] for row in solution_seeds] == [1, 3]
    report = audit_database(path)
    assert report.ok
    assert (report.checked, report.valid, report.quarantined) == (6, 5, 1)


def test_paley_records_use_the_result_request_without_search_options(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    request = SolveRequest(n=4, seed=42, candidate_budget=17)
    save_runs(path, [execute(RunTask(request, Strategy.PALEY_NG))])
    expected = ("paley-ng", request.n, request.seed, request.candidate_budget, None, None)

    with closing(sqlite3.connect(path)) as connection:
        for table in ("runs", "solutions"):
            (row,) = connection.execute(
                "SELECT strategy, n, seed, candidate_budget, construction, solver_config_json "
                f"FROM {table}"
            ).fetchall()
            assert row == expected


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
            with closing(sqlite3.connect(path)) as connection:
                assert connection.execute("SELECT COUNT(*) FROM runs").fetchone() == (stored,)
            raise failure

    with pytest.raises(RuntimeError, match="progress callback failed") as raised:
        save_runs(path, [_record(1), _record(2)], progress)
    assert raised.value is failure
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM runs").fetchone() == (stored,)
        assert connection.execute("SELECT COUNT(*) FROM solutions").fetchone() == (int(stored > 0),)
