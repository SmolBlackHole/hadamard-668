"""Tests for versioned GS4 solution features."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from hadamard.models import SolveRequest
from hadamard.negacyclic_gs4.construction import paley_ng_sequences
from hadamard.solution_analysis import FEATURE_VERSION, analyze_solution_database, solution_features
from hadamard.storage import save_runs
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


def test_analysis_persists_versioned_features_and_catalog(tmp_path: Path) -> None:
    database = tmp_path / "runs.db"
    output = tmp_path / "catalog.json"
    run = execute(RunTask(SolveRequest(4, 1, 1), Strategy.PALEY_NG))
    save_runs(database, [run])

    result = analyze_solution_database(database, output)

    assert result["valid_solutions"] == 1
    assert json.loads(output.read_text(encoding="utf-8")) == result
    assert result["feature_version"] == FEATURE_VERSION
    assert result["by_n"]["4"]["paley_orbit"] == 1
    with closing(sqlite3.connect(database)) as connection:
        connection.row_factory = sqlite3.Row
        metadata = connection.execute(
            "SELECT id, strategy, n, seed, validation_hash, orbit_hash, seqs_b64 FROM solutions"
        ).fetchone()
        row = connection.execute(
            "SELECT feature_version, features_json FROM solution_features"
        ).fetchone()
    assert metadata is not None
    assert row is not None
    assert row[0] == FEATURE_VERSION
    features = result["solutions"][0]["features"]
    assert result["solutions"][0] == {**dict(metadata), "features": features}
    assert json.loads(row[1]) == features
    assert features == solution_features(paley_ng_sequences(4))
    assert features["neighbor_q_histogram"] == {"0": 8, "1": 8}
    assert features["pair_separator_norms_full"] == [0, 0, 32]
    assert features["quick_orbit_size"] == 24_576
    assert features["quick_orbit_stabilizer"] == 64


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
