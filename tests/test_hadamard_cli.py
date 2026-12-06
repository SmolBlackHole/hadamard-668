"""Acceptance checks for the parallel Hadamard solver and installed CLI."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hadamard.app import create_app
from hadamard.models import Phase, SolveRequest
from src.verify import verify_candidate


@pytest.mark.parametrize(
    ("n", "budget", "energy", "evaluations", "digest"),
    [
        (
            167,
            6_000,
            15_604_480,
            6_000,
            "bb773147104133e2c29903c2011f0fbf46acb01ef718721dd14c0aa953d889a0",
        ),
        (17, 30_000, 0, 1_452, "c33796fa663d428e15fcd2bc17384f2688ad5b672379738135bc5a9b98e1d862"),
    ],
)
def test_serial_solver_matches_seeded_references(
    n: int, budget: int, energy: int, evaluations: int, digest: str
) -> None:
    result = create_app().solver.solve(SolveRequest(n, 42, budget))

    assert result.energy == energy
    assert result.candidate_evals == evaluations
    assert result.solved == result.verified == (energy == 0)
    assert hashlib.sha256(result.sequences.tobytes()).hexdigest() == digest
    if result.solved:
        verify_candidate(result.sequences)


def test_monitoring_preserves_the_tabu_result_and_accounts_for_search_work() -> None:
    request = SolveRequest(17, 42, 30_000)
    plain = create_app()
    monitored = create_app(timings=True, trace_phases=True)

    expected = plain.solver.solve(request)
    actual = monitored.solver.solve(request)

    assert plain.timings is None
    assert plain.trace is None
    assert monitored.timings is not None
    assert monitored.trace is not None
    assert np.array_equal(actual.sequences, expected.sequences)
    assert (actual.energy, actual.candidate_evals) == (expected.energy, expected.candidate_evals)
    assert sum(event.evaluations for event in monitored.trace) == actual.candidate_evals
    assert sum(event.evaluations for event in monitored.trace if event.phase is Phase.TABU) == 748


def _run_cli(directory: Path, *args: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    return subprocess.run(
        [sys.executable, "-m", "hadamard", *args],
        cwd=directory,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("flag", "shown", "hidden"),
    [
        ("--timings", "Phase timings", "Phase trace"),
        ("--trace-phases", "Phase trace", "Phase timings"),
    ],
)
def test_installed_cli_solves_order_four_with_independent_monitoring_flags(
    tmp_path: Path, flag: str, shown: str, hidden: str
) -> None:
    result = _run_cli(
        tmp_path, "--order", "4", "--start-kind", "cyclic", "--candidate-budget", "1", flag
    )

    assert result.returncode == 0, result.stderr
    assert "solved" in result.stdout.lower()
    assert "energy=0" in result.stdout
    assert "evaluations=0" in result.stdout
    assert shown in result.stdout
    assert hidden not in result.stdout


def test_installed_cli_reports_invalid_order(tmp_path: Path) -> None:
    result = _run_cli(tmp_path, "--order", "6")

    assert result.returncode == 2
    assert "order" in result.stderr
