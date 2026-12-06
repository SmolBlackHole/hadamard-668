"""Benchmark: random vs cyclic starts (SQLite-backed, worker-safe)."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

PROJ = Path(__file__).resolve().parent.parent


class SweepEntry(TypedDict):
    """Persisted outcome fields used by the start-state benchmark."""

    seed: int
    solved: bool
    energy: int
    elapsed_s: float


def run_sweep(
    n: int,
    seeds: int,
    candidate_budget: int,
    extra_args: Sequence[str],
    label: str,
) -> list[SweepEntry]:
    """Run one isolated start-state sweep and remove its temporary database.

    Args:
        n: GS4 sequence length.
        seeds: Number of consecutive seeds to run.
        candidate_budget: Candidate evaluations allowed per seed.
        extra_args: Additional arguments forwarded to ``run.py``.
        label: Label for terminal output.

    Returns:
        Outcomes loaded from the temporary result database.

    Note:
        ``run_sweep()`` starts a full solver benchmark. Importing the module
        does not execute it; invoke the script explicitly when the cost is
        intended.
    """
    with TemporaryDirectory(prefix="hadamard-starts-") as directory:
        out = Path(directory) / "benchmark.db"
        cmd: list[str] = [
            sys.executable,
            str(PROJ / "run.py"),
            "--sweep",
            "gs4",
            str(n),
            "--seeds",
            str(seeds),
            "--candidate-budget",
            str(candidate_budget),
            "--workers",
            "8",
            "--output",
            str(out),
            "--no-verify",
            *extra_args,
        ]
        subprocess.run(cmd, check=True, cwd=PROJ)
        with closing(sqlite3.connect(out)) as con:
            con.row_factory = sqlite3.Row
            rows = con.execute(
                "SELECT seed, solved, energy, elapsed_s FROM runs "
                "WHERE strategy='gs4' AND n=? ORDER BY seed",
                (n,),
            ).fetchall()

    entries = [
        SweepEntry(
            seed=int(row["seed"]),
            solved=bool(row["solved"]),
            energy=int(row["energy"]),
            elapsed_s=float(row["elapsed_s"]),
        )
        for row in rows
    ]
    solved = sum(entry["solved"] for entry in entries)
    best_energy = min((entry["energy"] for entry in entries), default=None)
    total_seconds = sum(entry["elapsed_s"] for entry in entries)
    print(
        f"  {label}: n={n} {solved}/{len(entries)} solved "
        f"best_energy={best_energy} {total_seconds:.1f}s"
    )
    return entries


if __name__ == "__main__":
    for n, seeds, candidate_budget in [(44, 30, 100_000_000)]:
        print(f"\n=== n={n} ===")
        run_sweep(n, seeds, candidate_budget, ["--no-targeted-escape"], "random")
        run_sweep(
            n,
            seeds,
            candidate_budget,
            ["--start-kind", "cyclic", "--no-targeted-escape"],
            "cyclic",
        )
