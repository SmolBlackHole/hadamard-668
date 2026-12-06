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
from hadamard.negacyclic_gs4.verification import verify_candidate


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
        (17, 30_000, 0, 6_948, "ceaf33f588d2913f52e8a4b8201622ece829660875e7f48d6569afca5f36a548"),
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
    assert sum(event.evaluations for event in monitored.trace if event.phase is Phase.TABU) == 5_984


def test_monitoring_accounts_for_a_targeted_phase_without_changing_the_result() -> None:
    request = SolveRequest(43, 0, 1_000_000)
    plain = create_app().solver.solve(request)
    monitored = create_app(timings=True, trace_phases=True)
    actual = monitored.solver.solve(request)

    assert monitored.timings is not None
    assert monitored.trace is not None
    assert np.array_equal(actual.sequences, plain.sequences)
    assert (actual.energy, actual.candidate_evals) == (plain.energy, plain.candidate_evals)
    targeted = [event for event in monitored.trace if event.phase is Phase.TARGETED]
    assert len(targeted) == 1
    assert 0 < targeted[0].evaluations < actual.candidate_evals <= request.candidate_budget
    assert sum(event.evaluations for event in monitored.trace) == actual.candidate_evals
    assert Phase.TARGETED in monitored.timings.seconds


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
    assert not list(tmp_path.iterdir())


def test_installed_cli_runs_paley_and_audits_the_database(tmp_path: Path) -> None:
    db = tmp_path / "hadamard.db"
    result = _run_cli(
        tmp_path,
        "--strategy",
        "paley-ng",
        "--order",
        "208",
        "--runs",
        "2",
        "--candidate-budget",
        "1",
        "--output",
        str(db),
    )
    assert result.returncode == 0, result.stderr
    assert "paley-ng order=208 seed=42 solved energy=0 evaluations=0/1" in result.stdout
    assert "paley-ng order=208 seed=43 solved energy=0 evaluations=0/1" in result.stdout

    audit = _run_cli(tmp_path, "--check", str(db))
    assert audit.returncode == 0, audit.stderr
    assert "3/3 valid, 0 quarantined" in audit.stdout


@pytest.mark.parametrize(
    ("escape_args", "expected_work"),
    [(("--no-targeted-escape",), []), (("--escape-quench-budget", "1"), [1_250])],
)
def test_installed_cli_controls_targeted_escape(
    tmp_path: Path, escape_args: tuple[str, ...], expected_work: list[int]
) -> None:
    result = _run_cli(
        tmp_path,
        "--order",
        "172",
        "--seed",
        "0",
        "--candidate-budget",
        "1000000",
        "--trace-phases",
        *escape_args,
    )

    assert result.returncode == 0, result.stderr
    assert "energy=5504" in result.stdout.splitlines()[0]
    targeted_work = [
        int(line.split("evaluations=", 1)[1].split()[0])
        for line in result.stdout.splitlines()
        if line.strip().startswith("targeted ")
    ]
    assert targeted_work == expected_work


@pytest.mark.parametrize(
    ("flag", "value", "message"),
    [("--order", "6", "order"), ("--escape-quench-budget", "0", "quench budget")],
)
def test_installed_cli_reports_invalid_input(
    tmp_path: Path, flag: str, value: str, message: str
) -> None:
    result = _run_cli(tmp_path, flag, value)

    assert result.returncode == 2
    assert message in result.stderr
