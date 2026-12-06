# Development

Parent: [Documentation index](README.md)

## Contents

- [Development](#development)
  - [Contents](#contents)
  - [Environment](#environment)
  - [Quality checks](#quality-checks)
  - [Build distributions](#build-distributions)
  - [Continuous integration](#continuous-integration)
  - [Research utilities](#research-utilities)

## Environment

Run commands from the repository root. The project supports Python 3.15.
NumPy and Numba provide the numerical runtime. The [README](../README.md#quick-start)
shows a standard virtual environment and pip installation. Both uv and CI
read the interpreter version from `.python-version`.

For the dependency versions recorded in `uv.lock`, use uv:

```bash
uv sync --locked --extra dev
uv run --locked --extra dev python scripts/quality.py check
```

To update dependencies deliberately, run `uv lock`, review the lockfile diff
and rerun the quality checks.

VS Code recommendations are optional. The workspace points at `.venv`, allowing
the Python extension to resolve the platform-specific interpreter path.

Install development dependencies in the environment selected by your editor, too:

```bash
python -m pip install -e ".[dev]"
python -m pyright
```

An environment containing only runtime dependencies cannot resolve test helpers
such as `pytest.raises` or the documentation tooling. This can produce many unknown
type warnings even when checks in a separate environment pass. Select
`.venv/Scripts/python.exe` on Windows or `.venv/bin/python` on Linux and macOS.
After installing missing packages, restart the editor's language server if stale
diagnostics remain. Keep the strict checks enabled.

## Quality checks

With the development environment activated:

```bash
python scripts/quality.py check
```

The command runs documentation checks, Ruff formatting and lint checks, strict Pyright, pytest and
`compileall`, stopping at the first failure. Its authoritative command list is
[`scripts/quality.py`](../scripts/quality.py). Test output stays under `runs/`.

Useful focused commands:

```bash
python scripts/quality.py docs
python -m pytest tests/test_hadamard_math.py tests/test_hadamard_workflow.py -q
python scripts/quality.py coverage
python scripts/quality.py mutate
```

Mutation testing is optional and can take substantially longer than the standard
checks. `python scripts/quality.py fix` applies formatting and automatic lint fixes;
review its diff before committing.

## Build distributions

```bash
uv build
```

This produces a source archive and wheel under ignored `dist/`. The wheel
includes the `hadamard` package and the `run` launcher. The command examples
for research scripts use a repository checkout.

## Continuous integration

The [quality workflow](../.github/workflows/quality.yml) runs the locked dependency
installation, standard checks, distribution build and an exact order-208 construction
on Windows and Linux with Python 3.15.

## Research utilities

| Command | Purpose |
| --- | --- |
| `python -m scripts.analyze_solutions --help` | Generate a catalog from an existing database |
| `python -m scripts.migrate_database --help` | Import an older SQLite archive into a fresh database |
| `python -m scripts.bench_starts` | Run the predefined random-versus-cyclic benchmark |

The start benchmark runs both start modes in one batch and reports each mode
in order. It uses the same batch runner as the CLI. Inspect
[`scripts/bench_starts.py`](../scripts/bench_starts.py) before running it.
Use [paired sweeps](experiments.md#ablations) to compare solver settings. The old
ablation, Q=1 and interleaving experiments remain available at commit `cb3a4a1`.
