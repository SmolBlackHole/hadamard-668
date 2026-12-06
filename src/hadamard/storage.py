"""Persist search runs and audit stored GS4 identities in SQLite."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
from base64 import b64decode, b64encode
from binascii import Error as Base64Error
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import TypedDict, cast

import numpy as np

from .models import SequenceArray
from .negacyclic_gs4.identity import StateIdentity, identify_state
from .negacyclic_gs4.verification import InvalidMatrix, verify_gs4_sequences
from .workflow import RunRecord, SearchOptions, strategy_for

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy TEXT NOT NULL,
    n INTEGER NOT NULL,
    seed INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    seqs_b64 TEXT NOT NULL,
    solved INTEGER NOT NULL DEFAULT 0,
    energy INTEGER NOT NULL,
    solver_e INTEGER NOT NULL DEFAULT 0,
    elapsed_s REAL NOT NULL DEFAULT 0.0,
    iterations INTEGER NOT NULL DEFAULT 0,
    candidate_evals INTEGER,
    candidate_budget INTEGER,
    construction TEXT,
    solver_config_json TEXT,
    code_revision TEXT,
    class_hash TEXT,
    validation_hash TEXT,
    orbit_hash TEXT,
    canonical_b64 TEXT,
    canonicalizer TEXT,
    valid INTEGER,
    validation_error TEXT,
    stats_json TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS solutions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy TEXT NOT NULL,
    n INTEGER NOT NULL,
    seed INTEGER NOT NULL,
    sha256 TEXT NOT NULL UNIQUE,
    seqs_b64 TEXT NOT NULL,
    energy INTEGER NOT NULL DEFAULT 0,
    solver_e INTEGER NOT NULL DEFAULT 0,
    elapsed_s REAL NOT NULL DEFAULT 0.0,
    iterations INTEGER NOT NULL DEFAULT 0,
    candidate_evals INTEGER,
    candidate_budget INTEGER,
    construction TEXT,
    solver_config_json TEXT,
    code_revision TEXT,
    class_hash TEXT NOT NULL,
    validation_hash TEXT,
    orbit_hash TEXT,
    canonical_b64 TEXT,
    canonicalizer TEXT,
    valid INTEGER,
    validation_error TEXT,
    stats_json TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_runs_strategy_n ON runs(strategy, n);
CREATE INDEX IF NOT EXISTS idx_runs_sha256 ON runs(sha256);
CREATE INDEX IF NOT EXISTS idx_solutions_class ON solutions(class_hash);
CREATE TABLE IF NOT EXISTS solution_features (
    solution_id INTEGER NOT NULL REFERENCES solutions(id),
    feature_version TEXT NOT NULL,
    features_json TEXT NOT NULL,
    computed_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (solution_id, feature_version)
);
"""

_IDENTITY_AND_PROVENANCE_COLUMNS = {
    "validation_hash": "TEXT",
    "orbit_hash": "TEXT",
    "canonical_b64": "TEXT",
    "canonicalizer": "TEXT",
    "valid": "INTEGER",
    "validation_error": "TEXT",
    "candidate_evals": "INTEGER",
    "candidate_budget": "INTEGER",
    "construction": "TEXT",
    "solver_config_json": "TEXT",
    "code_revision": "TEXT",
}

_AUDIT_COLUMNS = (
    "id, strategy, n, seed, sha256, seqs_b64, class_hash, "
    "validation_hash, orbit_hash, canonical_b64, canonicalizer, valid, validation_error"
)


@dataclass(frozen=True, slots=True)
class AuditReport:
    """Count matching records, known invalid records, and unexpected failures."""

    checked: int
    valid: int
    quarantined: int = 0
    failures: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """Return whether every record in a nonempty database matches its stored status."""
        return (
            self.checked > 0 and self.valid + self.quarantined == self.checked and not self.failures
        )


class SolutionMetadata(TypedDict):
    """Persisted solution fields exported with the feature catalog."""

    id: int
    strategy: str
    n: int
    seed: int
    validation_hash: str
    orbit_hash: str
    seqs_b64: str


@dataclass(frozen=True, slots=True, eq=False)
class StoredSolution:
    """A verified state and its persisted catalog metadata."""

    metadata: SolutionMetadata
    sequences: SequenceArray


def _read_only(path: Path) -> sqlite3.Connection:
    uri = f"{path.resolve().as_uri()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True, timeout=30)
    connection.row_factory = sqlite3.Row
    return connection


def _initialize_writer(connection: sqlite3.Connection) -> None:
    connection.execute("PRAGMA journal_mode=WAL")
    connection.executescript(_SCHEMA)
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        for table in ("runs", "solutions"):
            present = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
            for name, sql_type in _IDENTITY_AND_PROVENANCE_COLUMNS.items():
                if name not in present:
                    connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")
            connection.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{table}_orbit ON {table}(orbit_hash)"
            )


@contextmanager
def _write_transaction(path: Path) -> Generator[sqlite3.Connection, None, None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=30, isolation_level=None)) as connection:
        connection.row_factory = sqlite3.Row
        _initialize_writer(connection)
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            yield connection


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


def _save_record(connection: sqlite3.Connection, record: RunRecord, revision: str | None) -> None:
    result, method = record.result, record.method
    request = result.request
    identity = identify_state(result.sequences)
    search = method if isinstance(method, SearchOptions) else None
    values = {
        "strategy": strategy_for(method).value,
        "n": request.n,
        "seed": request.seed,
        "sha256": identity.validation_hash,
        "seqs_b64": b64encode(result.sequence_bytes).decode("ascii"),
        "energy": result.energy,
        "solver_e": result.energy,
        "elapsed_s": round(result.elapsed_seconds, 3),
        "iterations": 0,
        "candidate_evals": result.candidate_evals,
        "candidate_budget": request.candidate_budget,
        "construction": search.start_kind.value if search is not None else None,
        "solver_config_json": (
            json.dumps(asdict(search.config), sort_keys=True) if search is not None else None
        ),
        "code_revision": revision,
        "class_hash": identity.orbit_hash,
        "validation_hash": identity.validation_hash,
        "orbit_hash": identity.orbit_hash,
        "canonical_b64": identity.canonical_b64,
        "canonicalizer": identity.canonicalizer,
        "valid": 1,
        "validation_error": None,
        "stats_json": json.dumps(record.metrics.to_dict()),
    }
    columns = ", ".join(values)
    bindings = ", ".join(f":{column}" for column in values)
    connection.execute(
        f"INSERT INTO runs ({columns}, solved) VALUES ({bindings}, :solved)",
        {**values, "solved": int(result.solved)},
    )
    if result.solved:
        connection.execute(
            f"INSERT OR IGNORE INTO solutions ({columns}) VALUES ({bindings})", values
        )


def save_runs(
    db_path: Path,
    results: Sequence[RunRecord],
    progress: Callable[[int, int], None] | None = None,
) -> None:
    """Append a batch atomically and index verified solutions by exact hash.

    Intermediate progress runs inside the transaction. Final progress runs
    after the commit and after the writer is closed.
    """
    if not results:
        return
    revision = _code_revision()
    total = len(results)
    with _write_transaction(db_path) as connection:
        for saved, record in enumerate(results, 1):
            _save_record(connection, record, revision)
            if progress is not None and saved < total:
                progress(saved, total)
    if progress is not None:
        progress(total, total)


def _validate_record(
    record: Mapping[str, object], *, check_identity: bool
) -> tuple[StateIdentity | None, str | None]:
    encoded = record["seqs_b64"]
    if not isinstance(encoded, str):
        return None, "invalid base64 payload"
    try:
        raw = b64decode(encoded, validate=True)
    except (Base64Error, ValueError):
        return None, "invalid base64 payload"
    n = record["n"]
    if not isinstance(n, int):
        return None, "invalid sequence length"
    if len(raw) != 4 * n:
        return None, f"payload has {len(raw)} bytes, expected {4 * n}"
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        return None, "sha256 mismatch"
    sequences = np.frombuffer(raw, dtype=np.int8).reshape(4, n)
    try:
        identity = identify_state(sequences)
    except ValueError as error:
        return None, str(error)
    if check_identity:
        for column, expected, message in (
            ("validation_hash", identity.validation_hash, "validation_hash mismatch"),
            ("orbit_hash", identity.orbit_hash, "orbit_hash mismatch"),
            ("canonical_b64", identity.canonical_b64, "canonical payload mismatch"),
            ("canonicalizer", identity.canonicalizer, "canonicalizer mismatch"),
        ):
            if record[column] != expected:
                return identity, message
    solved = record["solved"]
    if solved not in (0, 1):
        return identity, "invalid solved flag"
    if solved:
        try:
            verify_gs4_sequences(sequences)
        except InvalidMatrix as error:
            return identity, str(error)
    return identity, None


def _audit_rows(connection: sqlite3.Connection) -> list[sqlite3.Row]:
    return connection.execute(
        f"SELECT 'runs' AS source_table, solved, {_AUDIT_COLUMNS} FROM runs "
        f"UNION ALL SELECT 'solutions', 1, {_AUDIT_COLUMNS} FROM solutions "
        "ORDER BY source_table, id"
    ).fetchall()


def audit_database(path: Path, progress: Callable[[int, int], None] | None = None) -> AuditReport:
    """Check all stored run and solution identities through a read-only connection."""
    if not path.exists():
        return AuditReport(checked=0, valid=0)

    with closing(_read_only(path)) as connection:
        rows = _audit_rows(connection)

    total = len(rows)
    valid = quarantined = 0
    failures: list[str] = []
    for checked, row in enumerate(rows, 1):
        _, error = _validate_record(dict(row), check_identity=True)
        if error is None and row["valid"] == 1:
            valid += 1
        elif error is not None and row["valid"] == 0 and error == row["validation_error"]:
            quarantined += 1
        else:
            label = f"{row['source_table']} id={row['id']} {row['strategy']} n={row['n']} seed={row['seed']}"
            message = "valid record is quarantined" if error is None else error
            failures.append(f"{label}: {message}")
        if progress is not None:
            progress(checked, total)

    return AuditReport(total, valid, quarantined, tuple(failures))


def migrate_database(path: Path) -> AuditReport:
    """Backfill historical identities and quarantine invalid rows in place."""
    valid = 0
    with _write_transaction(path) as connection:
        rows = _audit_rows(connection)
        for row in rows:
            identity, error = _validate_record(dict(row), check_identity=False)
            valid += error is None
            table = row["source_table"]
            connection.execute(
                f"UPDATE {table} SET validation_hash=?, orbit_hash=?, canonical_b64=?, "
                "canonicalizer=?, class_hash=?, valid=?, validation_error=? WHERE id=?",
                (
                    identity.validation_hash if identity is not None else row["sha256"],
                    identity.orbit_hash if identity is not None else None,
                    identity.canonical_b64 if identity is not None else None,
                    identity.canonicalizer if identity is not None else None,
                    identity.orbit_hash if identity is not None else row["class_hash"],
                    int(error is None),
                    error,
                    row["id"],
                ),
            )
    return AuditReport(len(rows), valid, len(rows) - valid)


def load_valid_solutions(db_path: Path) -> list[StoredSolution]:
    """Load the catalog's verified rows through a read-only connection."""
    if not db_path.is_file():
        raise FileNotFoundError(f"database does not exist: {db_path}")
    with closing(_read_only(db_path)) as connection:
        return [
            StoredSolution(
                metadata=cast(SolutionMetadata, dict(row)),
                sequences=np.frombuffer(b64decode(row["seqs_b64"]), dtype=np.int8)
                .reshape(4, row["n"])
                .copy(),
            )
            for row in connection.execute(
                "SELECT id, strategy, n, seed, validation_hash, orbit_hash, seqs_b64 "
                "FROM solutions WHERE valid=1 ORDER BY n, id"
            )
        ]


def store_solution_features(
    db_path: Path, feature_version: str, features: Sequence[tuple[int, Mapping[str, object]]]
) -> None:
    """Upsert one version of catalog features for verified solutions."""
    if not features:
        return
    with _write_transaction(db_path) as connection:
        connection.executemany(
            "INSERT INTO solution_features (solution_id, feature_version, features_json) VALUES (?, ?, ?) "
            "ON CONFLICT(solution_id, feature_version) DO UPDATE SET "
            "features_json=excluded.features_json, computed_at=datetime('now')",
            (
                (solution_id, feature_version, json.dumps(dict(values)))
                for solution_id, values in features
            ),
        )
