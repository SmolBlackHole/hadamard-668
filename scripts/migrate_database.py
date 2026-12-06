"""Import a historical SQLite result database into a new file."""

from __future__ import annotations

import argparse
import sqlite3
from collections.abc import Sequence
from pathlib import Path

from hadamard.legacy_import import import_legacy_database


def main(argv: Sequence[str] | None = None) -> int:
    """Import one historical database and print the conversion report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Historical Hadamard database to read")
    parser.add_argument("destination", type=Path, help="New state database to write")
    args = parser.parse_args(argv)
    try:
        report = import_legacy_database(args.source, args.destination)
    except (OSError, sqlite3.Error, ValueError) as error:
        parser.error(str(error))

    print(
        f"Imported {report.runs} runs and {report.solutions} solution rows, "
        f"{report.quarantined} quarantined, {report.skipped} skipped."
    )
    for issue in report.issues:
        print(f"  {issue}")
    return int(report.skipped > 0)


if __name__ == "__main__":
    raise SystemExit(main())
