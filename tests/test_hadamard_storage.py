"""Verify normalized snapshots, measured runs, and safe SQLite transactions."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
from hashlib import sha256
from json import loads
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest

from hadamard.models import SearchConfig, SolveRequest, SolveResult
from hadamard.monitoring import RunMetrics
from hadamard.storage import (
    DatabaseFormatError,
    audit_database,
    check_database,
    load_valid_solutions,
    prepare_state,
    save_runs,
    write_database,
    write_state,
)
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


def test_repeated_runs_share_raw_snapshot_and_retain_separate_measurements(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    first, second = _record(1), _record(2)
    assert save_runs(path, [first], include_metrics=True) == 1
    assert save_runs(path, [second, _record(3, -1)]) == 2

    with closing(sqlite3.connect(path)) as connection:
        states = connection.execute(
            "SELECT id, n, sequence_bytes, exact_hash FROM states ORDER BY id"
        ).fetchall()
        runs = connection.execute(
            """
            SELECT state_id, seed, candidate_budget, candidate_evals, elapsed_s,
                   start_kind, solver_config_json, stats_json FROM runs ORDER BY id
            """
        ).fetchall()
    assert states == [
        (1, 1, bytes([1] * 4), sha256(bytes([1] * 4)).hexdigest()),
        (2, 1, bytes([255] * 4), sha256(bytes([255] * 4)).hexdigest()),
    ]
    assert [(row[0], row[1]) for row in runs] == [(1, 1), (1, 2), (2, 3)]
    assert runs[0][2:6] == (17, 5, 1.23456, "random")
    assert loads(runs[0][6]) == asdict(SearchConfig(tabu_steps=5))
    assert loads(runs[0][7]) == first.metrics.to_dict()
    assert runs[1][7] is None

    assert [(item.id, item.strategy, item.seed) for item in load_valid_solutions(path)] == [
        (1, "gs4", 1),
        (2, "gs4", 3),
    ]
    report = audit_database(path)
    assert report.ok and (report.checked, report.valid, report.quarantined) == (2, 2, 0)


def test_paley_records_only_provenance_used_by_the_exact_construction(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    request = SolveRequest(n=4, seed=42, candidate_budget=17)
    save_runs(path, [execute(RunTask(request, Strategy.PALEY_NG))])
    with closing(sqlite3.connect(path)) as connection:
        row = connection.execute(
            """
            SELECT strategy, seed, candidate_budget, candidate_evals, start_kind, solver_config_json
            FROM runs
            """
        ).fetchone()
    assert row == ("paley-ng", None, None, 0, None, None)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        ({"request": SolveRequest(n=2, seed=2, candidate_budget=17)}, "snapshot shape"),
        ({"energy": 64, "verified": False}, "result energy"),
        ({"candidate_evals": 18}, "candidate budget"),
    ],
)
def test_invalid_result_is_rejected_before_writing(
    tmp_path: Path, edit: dict[str, int | bool | SolveRequest], message: str
) -> None:
    path = tmp_path / "runs.db"
    valid = _record(1)
    bad = replace(valid, result=replace(valid.result, **edit))

    with pytest.raises(ValueError, match=message):
        save_runs(path, [valid, bad])

    assert not path.exists()


def test_corrupt_state_is_quarantined_when_rediscovered(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    save_runs(path, [_record(1)])
    damaged = bytes([0] * 4)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("UPDATE states SET sequence_bytes = ?", (damaged,))

    before_audit = path.read_bytes()
    report = audit_database(path)
    assert not report.ok and report.checked == 1
    assert report.failures == ("states id=1: GS4 state must contain only -1 and 1",)
    assert path.read_bytes() == before_audit
    with pytest.raises(ValueError, match="states id=1"):
        load_valid_solutions(path)

    save_runs(path, [_record(2), _record(3)])

    with closing(sqlite3.connect(path)) as connection:
        states = connection.execute(
            "SELECT id, sequence_bytes, quarantine_reason FROM states ORDER BY id"
        ).fetchall()
        references = connection.execute("SELECT state_id FROM runs ORDER BY id").fetchall()
    assert states == [
        (1, damaged, "GS4 state must contain only -1 and 1"),
        (2, bytes([1] * 4), None),
    ]
    assert references == [(1,), (2,), (2,)]
    assert [item.id for item in load_valid_solutions(path)] == [2]
    report = audit_database(path)
    assert report.ok and (report.checked, report.valid, report.quarantined) == (2, 1, 1)


def test_foreign_keys_are_enforced_and_audited(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    save_runs(path, [_record(1)])

    with (
        pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"),
        write_database(path) as connection,
    ):
        connection.execute("UPDATE runs SET state_id = 99")

    # A connection from another application can bypass foreign key enforcement.
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("PRAGMA foreign_keys=OFF")
        connection.execute("UPDATE runs SET state_id = 99")

    report = audit_database(path)
    assert not report.ok
    assert report.failures == ("runs id=1: missing reference to states",)


def test_missing_database_is_left_untouched_until_a_write(tmp_path: Path) -> None:
    path = tmp_path / "missing.db"
    assert save_runs(path, []) == 0
    for read in (check_database, audit_database):
        with pytest.raises(FileNotFoundError, match="database does not exist"):
            read(path)
    assert not path.exists()

    with write_database(path):
        pass
    check_database(path)
    report = audit_database(path)
    assert report.ok and report.checked == 0


def test_new_schema_is_visible_during_first_write_and_survives_rollback(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    state = prepare_state(1, bytes([1] * 4))
    with pytest.raises(RuntimeError, match="abort first batch"), write_database(path) as connection:
        write_state(connection, state)
        report = audit_database(path)
        assert report.ok and report.checked == 0
        raise RuntimeError("abort first batch")

    assert audit_database(path).checked == 0
    assert save_runs(path, [_record(1)]) == 1
    assert audit_database(path).checked == 1


def test_two_writers_can_save_to_the_same_new_database(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    ready = Barrier(2, timeout=10)

    def save(seed: int) -> int:
        ready.wait()
        return save_runs(path, [_record(seed)])

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(save, (1, 2))) == [1, 1]

    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT seed FROM runs ORDER BY seed").fetchall() == [(1,), (2,)]
        assert connection.execute("SELECT COUNT(*) FROM states").fetchone() == (1,)


def test_foreign_database_is_rejected_without_changes(tmp_path: Path) -> None:
    path = tmp_path / "foreign.db"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("CREATE TABLE unrelated (id INTEGER PRIMARY KEY)")
    original = path.read_bytes()

    with pytest.raises(DatabaseFormatError, match="expected a Hadamard states database"):
        check_database(path)
    with pytest.raises(DatabaseFormatError, match="expected a Hadamard states database"):
        save_runs(path, [_record(1)])

    assert path.read_bytes() == original


def test_failed_batch_rolls_back_new_snapshots_and_runs(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    assert save_runs(path, [_record(1)]) == 1
    with write_database(path) as connection:
        connection.execute(
            """
            CREATE TRIGGER reject_third_seed BEFORE INSERT ON runs
            WHEN NEW.seed = 3
            BEGIN
                SELECT RAISE(ABORT, 'rejected run');
            END
            """
        )

    with pytest.raises(sqlite3.IntegrityError, match="rejected run"):
        save_runs(path, [_record(2, -1), _record(3)])

    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT seed FROM runs").fetchall() == [(1,)]
        assert connection.execute("SELECT sequence_bytes FROM states").fetchall() == [
            (bytes([1] * 4),)
        ]
