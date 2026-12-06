"""Compatibility and destination-safety checks for historical imports."""

from __future__ import annotations

import sqlite3
from base64 import b64encode
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import pytest

from hadamard import legacy_import
from hadamard.legacy_import import import_legacy_database
from hadamard.negacyclic_gs4.construction import paley_ng_sequences
from hadamard.storage import DatabaseFormatError, RunWrite, audit_database, write_database
from scripts.migrate_database import main


def _legacy_archive(path: Path) -> None:
    columns = """
        id INTEGER PRIMARY KEY,
        strategy TEXT NOT NULL,
        n INTEGER NOT NULL,
        seed INTEGER NOT NULL,
        sha256 TEXT NOT NULL,
        seqs_b64 TEXT NOT NULL
    """
    payload = b"\x01" * 4
    digest = sha256(payload).hexdigest()
    encoded = b64encode(payload).decode("ascii")
    corrupt = bytes(4)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            f"""
            CREATE TABLE runs (
                {columns}, solved INTEGER NOT NULL, candidate_budget INTEGER,
                candidate_evals INTEGER, elapsed_s REAL, construction TEXT,
                solver_config_json TEXT, code_revision TEXT, stats_json TEXT, created_at TEXT
            )
            """
        )
        connection.execute(f"CREATE TABLE solutions ({columns})")
        connection.executemany(
            """
            INSERT INTO runs (strategy, n, seed, sha256, seqs_b64, solved,
                              candidate_budget, candidate_evals, elapsed_s, construction,
                              solver_config_json, code_revision, stats_json, created_at)
            VALUES ('gs4', 1, ?, ?, ?, 1, 200, 201, 0.125, 'cyclic',
                    '{"tabu_steps":10}', 'old-revision', '{"stats_schema_version":2}', '2022-01-02')
            """,
            [(7, digest, encoded), (8, digest, encoded)],
        )
        connection.executemany(
            """
            INSERT INTO runs (strategy, n, seed, sha256, seqs_b64, solved)
            VALUES ('gs4', ?, ?, ?, ?, ?)
            """,
            [
                (3, 10, sha256(b"\x01" * 12).hexdigest(), "AQEBAQEBAQEBAQEB", 0),
                (1, 11, sha256(corrupt).hexdigest(), "AAAAAA==", 1),
                (1, 12, digest, "???", 1),
            ],
        )
        standalone = paley_ng_sequences(4).tobytes()
        false_solution = b"\x01" * 16
        connection.executemany(
            """
            INSERT INTO solutions (strategy, n, seed, sha256, seqs_b64)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                ("gs4", 1, 7, digest, encoded),
                (
                    "paley-ng",
                    4,
                    42,
                    sha256(standalone).hexdigest(),
                    b64encode(standalone).decode("ascii"),
                ),
                (
                    "gs4",
                    4,
                    13,
                    sha256(false_solution).hexdigest(),
                    b64encode(false_solution).decode("ascii"),
                ),
            ],
        )


def test_import_preserves_runs_and_validates_standalone_solutions(tmp_path: Path) -> None:
    archive = tmp_path / "archived # experiment.db"
    destination = tmp_path / "states.db"
    _legacy_archive(archive)
    original = archive.read_bytes()

    report = import_legacy_database(archive, destination)

    assert (report.runs, report.solutions, report.quarantined, report.skipped) == (4, 3, 2, 1)
    assert any("invalid base64 payload" in issue for issue in report.issues)
    assert any("residual at lag" in issue for issue in report.issues)
    assert archive.read_bytes() == original
    with closing(sqlite3.connect(destination)) as connection:
        shared = connection.execute(
            "SELECT state_id FROM runs WHERE seed IN (7, 8) ORDER BY seed"
        ).fetchall()
        assert len(shared) == 2 and shared[0] == shared[1]
        assert connection.execute("SELECT COUNT(*) FROM states").fetchone() == (5,)
        assert connection.execute(
            """
            SELECT s.n, s.verified FROM states s
            WHERE NOT EXISTS (SELECT 1 FROM runs r WHERE r.state_id = s.id)
            ORDER BY s.verified
            """
        ).fetchall() == [(4, 0), (4, 1)]
        assert connection.execute(
            """
            SELECT start_kind, candidate_budget, candidate_evals, elapsed_s, solver_config_json,
                   code_revision, stats_json, created_at
            FROM runs WHERE seed=7
            """
        ).fetchone() == (
            "cyclic",
            200,
            201,
            0.125,
            '{"tabu_steps":10}',
            "old-revision",
            '{"stats_schema_version":2}',
            "2022-01-02",
        )
        assert connection.execute("SELECT created_at FROM runs WHERE seed=10").fetchone() == (None,)
    audit = audit_database(destination)
    assert (audit.checked, audit.valid, audit.quarantined) == (5, 3, 2)
    assert audit.ok


def test_import_rejects_missing_foreign_or_current_source_without_writes(tmp_path: Path) -> None:
    source = tmp_path / "foreign.db"
    destination = tmp_path / "unused" / "states.db"
    with pytest.raises(FileNotFoundError, match="source database does not exist"):
        import_legacy_database(source, destination)
    assert not destination.parent.exists()
    with closing(sqlite3.connect(source)) as connection:
        connection.execute("CREATE TABLE runs (id INTEGER PRIMARY KEY)")
    original = source.read_bytes()
    with pytest.raises(DatabaseFormatError, match="legacy runs format"):
        import_legacy_database(source, destination)
    assert source.read_bytes() == original
    assert not destination.parent.exists()
    current = tmp_path / "current.db"
    with write_database(current):
        pass
    before = current.read_bytes()
    with pytest.raises(DatabaseFormatError, match="legacy runs format"):
        import_legacy_database(current, destination)
    assert current.read_bytes() == before
    assert not destination.parent.exists()


def test_import_refuses_same_or_existing_destination(tmp_path: Path) -> None:
    source = tmp_path / "archive.db"
    destination = tmp_path / "existing.db"
    _legacy_archive(source)
    original = source.read_bytes()
    destination.write_bytes(b"keep")
    with pytest.raises(ValueError, match="must differ"):
        import_legacy_database(source, source)
    with pytest.raises(FileExistsError, match="destination database already exists"):
        import_legacy_database(source, destination)
    assert source.read_bytes() == original
    assert destination.read_bytes() == b"keep"


def test_failed_import_leaves_no_destination_or_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "archive.db"
    destination = tmp_path / "new.db"
    _legacy_archive(source)
    original = source.read_bytes()

    def fail_write(*_args: object) -> None:
        raise sqlite3.OperationalError("simulated write failure")

    monkeypatch.setattr(legacy_import, "write_run", fail_write)
    with pytest.raises(sqlite3.OperationalError, match="simulated write failure"):
        import_legacy_database(source, destination)
    assert list(tmp_path.iterdir()) == [source]
    assert source.read_bytes() == original


def test_import_does_not_replace_a_destination_created_during_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "archive.db"
    destination = tmp_path / "new.db"
    _legacy_archive(source)
    original = legacy_import.write_run

    def write_run(connection: sqlite3.Connection, state_id: int, run: RunWrite) -> None:
        if not destination.exists():
            destination.write_bytes(b"other writer")
        original(connection, state_id, run)

    monkeypatch.setattr(legacy_import, "write_run", write_run)
    with pytest.raises(FileExistsError):
        import_legacy_database(source, destination)
    assert destination.read_bytes() == b"other writer"
    assert set(tmp_path.iterdir()) == {source, destination}


def test_import_cli_reports_skipped_rows_and_leaves_result_available(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "archive.db"
    destination = tmp_path / "new.db"
    _legacy_archive(source)
    assert main([str(source), str(destination)]) == 1
    assert "2 quarantined, 1 skipped" in capsys.readouterr().out
    assert destination.is_file()
