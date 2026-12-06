"""Persist measured runs and deduplicated GS4 snapshots in SQLite."""

from __future__ import annotations

import json
import sqlite3
import subprocess
from collections.abc import Callable, Generator, Sequence
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import cache
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Literal

import numpy as np

from .negacyclic_gs4.verification import exact_energy
from .workflow import RunRecord, SearchOptions, strategy_for

_APPLICATION_ID = 0x4841444D  # HADM
_SCHEMA_VERSION = 1
_SCHEMA = (
    """
    CREATE TABLE states (
        id INTEGER PRIMARY KEY,
        n INTEGER NOT NULL CHECK (n > 0),
        sequence_bytes BLOB NOT NULL,
        exact_hash TEXT NOT NULL,
        energy INTEGER,
        verified INTEGER NOT NULL CHECK (verified IN (0, 1)),
        quarantine_reason TEXT,
        CHECK (
            quarantine_reason IS NOT NULL OR (
                length(sequence_bytes) = 4 * n AND energy IS NOT NULL AND energy >= 0
                AND (verified = 0 OR energy = 0)
            )
        )
    )
    """,
    """
    CREATE UNIQUE INDEX idx_active_state_hash ON states(exact_hash)
    WHERE quarantine_reason IS NULL
    """,
    """
    CREATE TABLE runs (
        id INTEGER PRIMARY KEY,
        state_id INTEGER NOT NULL REFERENCES states(id),
        strategy TEXT NOT NULL,
        seed INTEGER,
        candidate_budget INTEGER,
        candidate_evals INTEGER,
        elapsed_s REAL,
        start_kind TEXT,
        solver_config_json TEXT,
        code_revision TEXT,
        stats_json TEXT,
        created_at TEXT
    )
    """,
    "CREATE INDEX idx_runs_state ON runs(state_id)",
)
_STATE_COLUMNS = "id, n, sequence_bytes, exact_hash, energy, verified, quarantine_reason"


class DatabaseFormatError(ValueError):
    """Report a database that does not use this repository's current schema."""


@dataclass(frozen=True, slots=True)
class StateWrite:
    """Hold one prepared snapshot, including the status of quarantined bytes."""

    n: int
    sequence_bytes: bytes
    exact_hash: str
    energy: int | None
    verified: bool
    quarantine_reason: str | None = None


@dataclass(frozen=True, slots=True)
class RunWrite:
    """Hold a run's provenance and measurements independently of its snapshot."""

    strategy: str
    seed: int | None
    candidate_budget: int | None
    candidate_evals: int | None
    elapsed_s: float | None
    start_kind: str | None
    solver_config_json: str | None
    code_revision: str | None
    stats_json: str | None
    created_at: str | None = None


@dataclass(frozen=True, slots=True)
class AuditReport:
    """Count states checked, accepted, and excluded while reporting new failures."""

    checked: int
    valid: int
    quarantined: int = 0
    failures: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """Return whether every active state and run reference passed the audit."""
        return self.valid + self.quarantined == self.checked and not self.failures


@dataclass(frozen=True, slots=True)
class StoredSolution:
    """Expose one verified snapshot and its first recorded discovery, if known."""

    id: int
    n: int
    sequence_bytes: bytes
    exact_hash: str
    strategy: str | None
    seed: int | None


@dataclass(frozen=True, slots=True)
class StoredRunSummary:
    """Expose the small subset of a run used for start comparisons."""

    seed: int | None
    solved: bool
    energy: int
    elapsed_s: float | None


def _connect(path: Path, mode: Literal["ro", "rw"]) -> sqlite3.Connection:
    uri = f"{path.resolve().as_uri()}?mode={mode}"
    connection = sqlite3.connect(uri, uri=True, timeout=30, isolation_level=None)
    connection.row_factory = sqlite3.Row
    return connection


def _check_schema(connection: sqlite3.Connection) -> None:
    try:
        application_id = connection.execute("PRAGMA application_id").fetchone()[0]
        schema_version = connection.execute("PRAGMA user_version").fetchone()[0]
    except sqlite3.DatabaseError as error:
        raise DatabaseFormatError(f"cannot read the SQLite format: {error}") from error
    if application_id != _APPLICATION_ID or schema_version != _SCHEMA_VERSION:
        raise DatabaseFormatError(
            "expected a Hadamard states database; import legacy data into a new file"
        )
    try:
        connection.execute(f"SELECT {_STATE_COLUMNS} FROM states LIMIT 0")
        connection.execute(
            "SELECT id, state_id, strategy, seed, candidate_budget, candidate_evals, elapsed_s,"
            " start_kind, solver_config_json, code_revision, stats_json, created_at FROM runs LIMIT 0"
        )
    except sqlite3.DatabaseError as error:
        raise DatabaseFormatError(f"incomplete Hadamard database schema: {error}") from error


@contextmanager
def _read_database(path: Path) -> Generator[sqlite3.Connection, None, None]:
    if not path.is_file():
        raise FileNotFoundError(f"database does not exist: {path}")
    with closing(_connect(path, "ro")) as connection:
        _check_schema(connection)
        yield connection


def check_database(path: Path) -> None:
    """Validate an existing database's format without opening a writer."""
    with _read_database(path):
        pass


@contextmanager
def write_database(path: Path) -> Generator[sqlite3.Connection, None, None]:
    """Open one write transaction on the current schema, creating it for a new file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb"):
            pass
        created = True
    except FileExistsError:
        created = False

    try:
        with closing(_connect(path, "rw")) as connection:
            if not created:
                _check_schema(connection)
            connection.execute("PRAGMA foreign_keys=ON")
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                if created:
                    for statement in _SCHEMA:
                        connection.execute(statement)
                    connection.execute(f"PRAGMA application_id={_APPLICATION_ID}")
                    connection.execute(f"PRAGMA user_version={_SCHEMA_VERSION}")
                yield connection
    except BaseException:
        if created:
            path.unlink(missing_ok=True)
        raise


@cache
def _code_revision() -> str | None:
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return None
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False
        )
        if revision.returncode:
            return None
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=False
        )
    except FileNotFoundError:
        return None
    suffix = "-dirty" if status.returncode == 0 and status.stdout else ""
    return revision.stdout.strip() + suffix


def prepare_state(n: int, sequence_bytes: bytes, *, verified: bool = False) -> StateWrite:
    """Validate raw int8 sequences and derive their exact identity and energy."""
    if n <= 0 or len(sequence_bytes) != 4 * n:
        raise ValueError(
            f"expected a state of length {4 * n} bytes for positive n, got {len(sequence_bytes)}"
        )
    sequences = np.frombuffer(sequence_bytes, dtype=np.int8).reshape(4, n)
    energy = exact_energy(sequences)
    if verified and energy != 0:
        raise ValueError("verified state must have zero energy")
    return StateWrite(n, sequence_bytes, sha256(sequence_bytes).hexdigest(), energy, verified)


def _checked_state(row: sqlite3.Row) -> StateWrite:
    n, raw, verified = row["n"], row["sequence_bytes"], row["verified"]
    if not isinstance(n, int) or not isinstance(raw, bytes):
        raise ValueError("invalid state length or payload type")
    if verified not in (0, 1):
        raise ValueError("invalid verification status")
    state = prepare_state(n, raw, verified=bool(verified))
    if state.exact_hash != row["exact_hash"]:
        raise ValueError("exact hash does not match the snapshot")
    if state.energy != row["energy"]:
        raise ValueError("stored energy does not match the snapshot")
    return state


def write_state(connection: sqlite3.Connection, state: StateWrite) -> int:
    """Reuse an intact snapshot or insert it, retaining a damaged predecessor."""
    if state.quarantine_reason is None:
        existing = connection.execute(
            f"""
            SELECT {_STATE_COLUMNS} FROM states
            WHERE exact_hash = ? AND quarantine_reason IS NULL
            """,
            (state.exact_hash,),
        ).fetchone()
        if existing is not None:
            if (
                existing["n"] == state.n
                and existing["sequence_bytes"] == state.sequence_bytes
                and existing["energy"] == state.energy
                and existing["verified"] in (0, 1)
                and (not existing["verified"] or state.energy == 0)
            ):
                if state.verified and not existing["verified"]:
                    connection.execute(
                        "UPDATE states SET verified = 1 WHERE id = ?", (existing["id"],)
                    )
                return int(existing["id"])
            try:
                _checked_state(existing)
            except ValueError as error:
                connection.execute(
                    "UPDATE states SET quarantine_reason = ? WHERE id = ?",
                    (str(error), existing["id"]),
                )
            else:
                raise ValueError("different snapshots have the same exact hash")
    cursor = connection.execute(
        """
        INSERT INTO states (n, sequence_bytes, exact_hash, energy, verified, quarantine_reason)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            state.n,
            state.sequence_bytes,
            state.exact_hash,
            state.energy,
            state.verified,
            state.quarantine_reason,
        ),
    )
    assert cursor.lastrowid is not None
    return cursor.lastrowid


def write_run(connection: sqlite3.Connection, state_id: int, run: RunWrite) -> None:
    """Append one run referencing an existing snapshot."""
    connection.execute(
        """
        INSERT INTO runs (
            state_id, strategy, seed, candidate_budget, candidate_evals, elapsed_s,
            start_kind, solver_config_json, code_revision, stats_json, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            state_id,
            run.strategy,
            run.seed,
            run.candidate_budget,
            run.candidate_evals,
            run.elapsed_s,
            run.start_kind,
            run.solver_config_json,
            run.code_revision,
            run.stats_json,
            run.created_at,
        ),
    )


def _prepare_record(
    record: RunRecord, revision: str | None, *, include_metrics: bool
) -> tuple[StateWrite, RunWrite]:
    result = record.result
    request = result.request
    if result.sequences.shape != (4, request.n):
        raise ValueError(f"snapshot shape does not match the requested length n={request.n}")
    state = prepare_state(request.n, result.sequence_bytes, verified=result.verified)
    if result.energy != state.energy:
        raise ValueError("result energy does not match the snapshot")
    if not 0 <= result.candidate_evals <= request.candidate_budget:
        raise ValueError("result work is outside its candidate budget")
    if not isfinite(result.elapsed_seconds) or result.elapsed_seconds < 0:
        raise ValueError("result duration must be finite and non-negative")
    search = record.method if isinstance(record.method, SearchOptions) else None
    run = RunWrite(
        strategy=strategy_for(record.method).value,
        seed=request.seed if search is not None else None,
        candidate_budget=request.candidate_budget if search is not None else None,
        candidate_evals=result.candidate_evals,
        elapsed_s=result.elapsed_seconds,
        start_kind=search.start_kind.value if search is not None else None,
        solver_config_json=json.dumps(asdict(search.config), sort_keys=True) if search else None,
        code_revision=revision,
        stats_json=(
            json.dumps(record.metrics.to_dict())
            if include_metrics or record.metrics.trace_phases
            else None
        ),
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    return state, run


def save_runs(
    db_path: Path,
    results: Sequence[RunRecord],
    progress: Callable[[int, int], None] | None = None,
    *,
    include_metrics: bool = False,
) -> None:
    """Validate a batch before appending its snapshots and runs in one transaction."""
    if not results:
        return
    revision = _code_revision()
    prepared = [
        _prepare_record(record, revision, include_metrics=include_metrics) for record in results
    ]
    total = len(prepared)
    with write_database(db_path) as connection:
        for saved, (state, run) in enumerate(prepared, 1):
            write_run(connection, write_state(connection, state), run)
            if progress is not None and saved < total:
                progress(saved, total)
    if progress is not None:
        progress(total, total)


def audit_database(path: Path, progress: Callable[[int, int], None] | None = None) -> AuditReport:
    """Check stored snapshots and foreign keys through a consistent read-only snapshot."""
    valid = quarantined = 0
    failures: list[str] = []
    with _read_database(path) as connection:
        connection.execute("BEGIN")
        total = int(connection.execute("SELECT COUNT(*) FROM states").fetchone()[0])
        rows = connection.execute(f"SELECT {_STATE_COLUMNS} FROM states ORDER BY id")
        for checked, row in enumerate(rows, 1):
            if row["quarantine_reason"] is not None:
                quarantined += 1
            else:
                try:
                    _checked_state(row)
                except ValueError as error:
                    failures.append(f"states id={row['id']}: {error}")
                else:
                    valid += 1
            if progress is not None:
                progress(checked, total)
        for row in connection.execute("PRAGMA foreign_key_check"):
            failures.append(f"{row[0]} id={row[1]}: missing reference to {row[2]}")
    return AuditReport(total, valid, quarantined, tuple(failures))


def load_valid_solutions(db_path: Path) -> list[StoredSolution]:
    """Read verified, intact solutions with provenance from their first linked run."""
    with _read_database(db_path) as connection:
        rows = connection.execute(
            """
            SELECT s.*, r.strategy, r.seed FROM states AS s
            LEFT JOIN runs AS r ON r.id = (
                SELECT MIN(id) FROM runs WHERE state_id = s.id
            )
            WHERE s.verified = 1 AND s.quarantine_reason IS NULL
            ORDER BY s.n, s.id
            """
        )
        solutions: list[StoredSolution] = []
        for row in rows:
            try:
                state = _checked_state(row)
            except ValueError as error:
                raise ValueError(f"states id={row['id']}: {error}") from error
            solutions.append(
                StoredSolution(
                    row["id"],
                    state.n,
                    state.sequence_bytes,
                    state.exact_hash,
                    row["strategy"],
                    row["seed"],
                )
            )
    return solutions


def load_run_summaries(path: Path, n: int, strategy: str = "gs4") -> list[StoredRunSummary]:
    """Read run measurements and state scores for one length and strategy."""
    with _read_database(path) as connection:
        return [
            StoredRunSummary(row["seed"], bool(row["verified"]), row["energy"], row["elapsed_s"])
            for row in connection.execute(
                """
                SELECT r.seed, s.verified, s.energy, r.elapsed_s FROM runs AS r
                JOIN states AS s ON s.id = r.state_id
                WHERE s.n = ? AND r.strategy = ? AND s.quarantine_reason IS NULL
                ORDER BY r.seed, r.id
                """,
                (n, strategy),
            )
        ]
