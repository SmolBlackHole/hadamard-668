"""Import historical run and solution tables into a separate state database."""

from __future__ import annotations

import sqlite3
from base64 import b64decode
from binascii import Error as Base64Error
from contextlib import closing
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .negacyclic_gs4.verification import verify_candidate
from .storage import (
    DatabaseFormatError,
    RunWrite,
    StateWrite,
    prepare_state,
    write_database,
    write_run,
    write_state,
)

_LEGACY_COLUMNS = {"id", "strategy", "n", "seed", "sha256", "seqs_b64"}
_TABLES = ("runs", "solutions")


@dataclass(frozen=True, slots=True)
class ImportReport:
    """Count imported legacy rows and retain their quarantine or skip reasons."""

    runs: int
    solutions: int
    quarantined: int
    skipped: int
    issues: tuple[str, ...]


def _check_legacy_schema(connection: sqlite3.Connection) -> None:
    tables = {
        row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    for table in _TABLES:
        if table not in tables:
            raise DatabaseFormatError(f"source is missing the legacy {table} table")
        columns = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
        required = _LEGACY_COLUMNS | {"solved"} if table == "runs" else _LEGACY_COLUMNS
        if missing := required - columns:
            raise DatabaseFormatError(
                f"source does not have the legacy {table} format (missing {', '.join(sorted(missing))})"
            )


def _state_from_legacy(
    record: dict[str, object], solved: object, verified_hashes: set[str]
) -> StateWrite:
    n = record["n"]
    if not isinstance(n, int) or n <= 0:
        raise ValueError("invalid sequence length")
    encoded = record["seqs_b64"]
    if not isinstance(encoded, str):
        raise ValueError("invalid base64 payload")
    try:
        raw = b64decode(encoded, validate=True)
    except (Base64Error, ValueError):
        raise ValueError("invalid base64 payload") from None

    digest = sha256(raw).hexdigest()
    error: str
    if record.get("valid") == 0:
        error = str(record.get("validation_error") or "historical quarantine")
    elif digest != record["sha256"]:
        error = "sha256 mismatch"
    elif solved not in (0, 1):
        error = "invalid solved flag"
    else:
        try:
            state = prepare_state(n, raw)
            if not solved:
                return state
            if digest not in verified_hashes:
                verify_candidate(np.frombuffer(raw, dtype=np.int8).reshape(4, n))
                verified_hashes.add(digest)
            return replace(state, verified=True)
        except ValueError as invalid:
            error = str(invalid)
    return StateWrite(n, raw, digest, None, False, error)


def _run_from_legacy(row: sqlite3.Row) -> RunWrite:
    columns = dict(row)
    strategy = columns["strategy"]
    if not isinstance(strategy, str) or not strategy:
        raise ValueError("invalid run strategy")
    return RunWrite(
        strategy=strategy,
        seed=columns.get("seed"),
        candidate_budget=columns.get("candidate_budget"),
        candidate_evals=columns.get("candidate_evals"),
        elapsed_s=columns.get("elapsed_s"),
        start_kind=columns.get("construction"),
        solver_config_json=columns.get("solver_config_json"),
        code_revision=columns.get("code_revision"),
        stats_json=columns.get("stats_json"),
        created_at=columns.get("created_at"),
    )


def _copy_rows(source: sqlite3.Connection, destination: sqlite3.Connection) -> ImportReport:
    counts = dict.fromkeys(_TABLES, 0)
    verified_hashes: set[str] = set()
    quarantined = skipped = 0
    issues: list[str] = []
    for table in _TABLES:
        for row in source.execute(f"SELECT * FROM {table} ORDER BY id"):
            label = f"{table} id={row['id']}"
            try:
                run = _run_from_legacy(row) if table == "runs" else None
                solved = row["solved"] if table == "runs" else 1
                state = _state_from_legacy(dict(row), solved, verified_hashes)
            except ValueError as error:
                skipped += 1
                issues.append(f"{label} skipped: {error}")
                continue
            state_id = write_state(destination, state)
            if run is not None:
                write_run(destination, state_id, run)
            counts[table] += 1
            if state.quarantine_reason is not None:
                quarantined += 1
                issues.append(f"{label} quarantined: {state.quarantine_reason}")
    return ImportReport(counts["runs"], counts["solutions"], quarantined, skipped, tuple(issues))


def import_legacy_database(source: Path, destination: Path) -> ImportReport:
    """Read an old database and publish its imported copy at a new path."""
    if not source.is_file():
        raise FileNotFoundError(f"source database does not exist: {source}")
    if source.resolve() == destination.resolve():
        raise ValueError("source and destination databases must differ")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"destination database already exists: {destination}")

    uri = f"{source.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=30, isolation_level=None)) as legacy:
        legacy.row_factory = sqlite3.Row
        legacy.execute("BEGIN")
        _check_legacy_schema(legacy)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".hadamard-import-", dir=destination.parent) as directory:
            staged = Path(directory) / "states.db"
            with write_database(staged) as target:
                report = _copy_rows(legacy, target)
            destination.hardlink_to(staged)
    return report
