"""Tests for versioned GS4 solution features."""

from __future__ import annotations

import json
import sqlite3
from base64 import b64encode
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from hadamard.models import SolveRequest
from hadamard.negacyclic_gs4.construction import paley_ng_sequences
from hadamard.negacyclic_gs4.identity import identify_state
from hadamard.solution_analysis import FEATURE_VERSION, analyze_solution_database, solution_features
from hadamard.storage import prepare_state, save_runs, write_database, write_state
from hadamard.workflow import RunTask, Strategy, execute
from scripts.analyze_solutions import main as analyze_main


def test_solution_features_for_order_four() -> None:
    sequences = np.ones((4, 1), dtype=np.int8)

    features = solution_features(sequences)

    assert features["strong_split"]
    assert features["has_complementary_pairing"]
    assert features["basis_minus"] == 0
    assert features["basis_transitions_cyclic"] == 0
    assert sum(features["symbol_histogram"]) == 1


def test_analysis_exports_versioned_catalog_without_writing_to_database(tmp_path: Path) -> None:
    database = tmp_path / "runs.db"
    output = tmp_path / "catalog.json"
    run = execute(RunTask(SolveRequest(4, 1, 1), Strategy.PALEY_NG))
    save_runs(database, [run])
    original = database.read_bytes()

    result = analyze_solution_database(database, output)

    assert database.read_bytes() == original
    assert result["valid_solutions"] == 1
    assert json.loads(output.read_text(encoding="utf-8")) == result
    assert result["feature_version"] == FEATURE_VERSION
    assert result["by_n"]["4"]["paley_orbit"] == 1
    (entry,) = result["solutions"]
    assert entry["strategy"] == "paley-ng"
    assert entry["seed"] is None
    assert entry["seqs_b64"] == b64encode(run.result.sequence_bytes).decode("ascii")
    assert entry["validation_hash"] == sha256(run.result.sequence_bytes).hexdigest()
    assert entry["orbit_hash"] == identify_state(run.result.sequences).orbit_hash
    features = entry["features"]
    assert features == solution_features(paley_ng_sequences(4))
    assert features["neighbor_q_histogram"] == {"0": 8, "1": 8}
    assert features["pair_separator_norms_full"] == [0, 0, 32]
    assert features["quick_orbit_size"] == 24_576
    assert features["quick_orbit_stabilizer"] == 64


def test_analysis_preserves_standalone_state_without_run_provenance(tmp_path: Path) -> None:
    database = tmp_path / "states.db"
    output = tmp_path / "catalog.json"
    snapshot = paley_ng_sequences(4).tobytes()
    with write_database(database) as connection:
        state_id = write_state(connection, prepare_state(4, snapshot, verified=True))

    (entry,) = analyze_solution_database(database, output)["solutions"]

    assert entry["id"] == state_id
    assert entry["strategy"] is None
    assert entry["seed"] is None
    assert entry["features"]["paley_orbit"]


def test_analysis_rejects_corrupted_snapshot_before_replacing_catalog(tmp_path: Path) -> None:
    database = tmp_path / "states.db"
    output = tmp_path / "catalog.json"
    original = b'{"valid_solutions": 7}'
    output.write_bytes(original)
    sequences = paley_ng_sequences(4)
    with write_database(database) as connection:
        state_id = write_state(connection, prepare_state(4, sequences.tobytes(), verified=True))
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute(
            "UPDATE states SET sequence_bytes=? WHERE id=?",
            ((-sequences).tobytes(), state_id),
        )

    with pytest.raises(ValueError, match=r"(?i)hash|sha"):
        analyze_solution_database(database, output)

    assert output.read_bytes() == original


def test_analysis_cli_does_not_replace_catalog_without_database(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    database = tmp_path / "missing.db"
    output = tmp_path / "catalog.json"

    with pytest.raises(SystemExit) as error:
        analyze_main(["--database", str(database), "--output", str(output)])

    assert error.value.code == 2
    assert "database does not exist" in capsys.readouterr().err
    assert not output.exists()


def test_analysis_preserves_existing_catalog_without_database(tmp_path: Path) -> None:
    database = tmp_path / "missing.db"
    output = tmp_path / "catalog.json"
    original = b'{"valid_solutions": 7}'
    output.write_bytes(original)

    with pytest.raises(FileNotFoundError, match="database does not exist"):
        analyze_solution_database(database, output)

    assert output.read_bytes() == original
    assert not database.exists()


def test_analysis_cannot_replace_the_database(tmp_path: Path) -> None:
    db_path = tmp_path / "runs.db"
    run = execute(RunTask(SolveRequest(4, 1, 1), Strategy.PALEY_NG))
    save_runs(db_path, [run])
    original = db_path.read_bytes()

    with pytest.raises(ValueError, match="catalog output must differ"):
        analyze_solution_database(db_path, tmp_path / "." / "runs.db")

    assert db_path.read_bytes() == original
