# Hadamard-668

[![Quality](https://github.com/SmolBlackHole/hadamard-668/actions/workflows/quality.yml/badge.svg)](https://github.com/SmolBlackHole/hadamard-668/actions/workflows/quality.yml)
[![Python 3.15](https://img.shields.io/badge/python-3.15-blue)](https://www.python.org/downloads/)
[![License: MPL-2.0](https://img.shields.io/badge/license-MPL--2.0-blue)](LICENSE)

CPU-based research software for finding real Hadamard matrices in the negacyclic
Goethals-Seidel family. The long-term target is order 668: four binary sequences
of length `n = 167`.

**This project has not found a matrix of order 668.** It provides heuristic
GS4 search, an exact Paley/Ito reference, independent verification, and
SQLite-backed experiments. A search can finish without a solution.

## Quick start

Clone the repository and install it with Python 3.15:

```bash
git clone https://github.com/SmolBlackHole/hadamard-668.git
cd hadamard-668
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or
`source .venv/bin/activate` in bash, then run:

```bash
python -m pip install -e ".[dev]"
python run.py --strategy paley-ng --order 208 --no-output
```

This deterministic construction builds and verifies an order-208 matrix. For
a seeded heuristic search:

```bash
python run.py --strategy gs4 --order 128 --candidate-budget 6000000 --seed 42 --no-output
```

`--order` takes the matrix order `4n`. Use `--sweep` with sequence lengths `n`,
`--seeds` to repeat each length, and `--workers` for parallel runs.
Omit `--no-output` to store runs in the local `data/hadamard.db` database.

### Installed CLI

The installed module has the same commands as `run.py`. Use `--output` to save
results from the installed module.

```bash
python -m hadamard --order 668 --seed 42 --candidate-budget 6000 --timings
```

Use `--trace-phases` for per-phase moves and evaluation counts. The
search includes greedy scans, Tabu, random kicks and targeted quenches. Use
`--no-targeted-escape` to skip quenches or `--escape-quench-budget` to cap each
quench. Quenches use the selected search settings, so `--no-tabu` disables Tabu
inside them as well.

## Documentation

Start at the [documentation index](docs/README.md):

- [Mathematics](docs/mathematics.md): GS4 equations, energy and flip algebra.
- [Solver](docs/solver.md): search phases, settings and candidate budgets.
- [Constructions](docs/constructions.md): exact paths and their limits.
- [Experiments](docs/experiments.md): persistence, analysis and reproducibility.
- [Development](docs/development.md): installation, checks and contribution workflow.

## Contributing

Run `python scripts/quality.py check` before proposing changes. See
[CONTRIBUTING.md](CONTRIBUTING.md) for the contribution contract and
[SECURITY.md](SECURITY.md) for reporting security issues.

Citation metadata is available in [CITATION.cff](CITATION.cff). When reporting
experimental results, include the commit, configuration, seeds and budget.

## License

This Source Code Form is subject to the terms of the Mozilla Public License,
v. 2.0. See [LICENSE](LICENSE) for the complete license text.
