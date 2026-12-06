"""Launch the Hadamard CLI with the repository's default database."""

from pathlib import Path

from hadamard.cli import main

if __name__ == "__main__":
    raise SystemExit(main(default_output=Path("data/hadamard.db")))
