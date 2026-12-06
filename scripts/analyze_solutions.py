"""Canonicalize and analyze the verified GS4 solution catalog."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from hadamard.solution_analysis import analyze_solution_database


def main(argv: Sequence[str] | None = None) -> None:
    """Export a canonical solution catalog from an existing read-only database.

    Args:
        argv: Optional argument vector. Uses process arguments when omitted.

    Note:
        The input must be a readable Hadamard database.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path("data/hadamard.db"))
    parser.add_argument("--output", type=Path, default=Path("runs/solution-catalog.json"))
    args = parser.parse_args(argv)
    try:
        result = analyze_solution_database(args.database, args.output)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    print(f"{result['valid_solutions']} valid solutions, {result['quick_orbits']} quick orbits")
    print(f"Catalog: {args.output}")


if __name__ == "__main__":
    main()
