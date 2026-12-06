# Architecture

Parent: [Documentation index](README.md)

## Contents

- [Architecture](#architecture)
  - [Contents](#contents)
  - [Execution flow](#execution-flow)
  - [Ownership](#ownership)
  - [Acceptance boundary](#acceptance-boundary)
  - [Solver composition](#solver-composition)

## Execution flow

```mermaid
flowchart TD
    Launcher["run.py"] --> CLI["hadamard.cli"]
    Installed["python -m hadamard"] --> CLI
    CLI --> Batch["hadamard.batch.run_batch"]
    Bench["Start benchmark"] --> Batch
    Batch -->|RunTask| Pipeline["hadamard.workflow.execute"]
    CLI --> Audit["SQLite audit"]
    Pipeline --> Strategy{"Strategy"}
    Strategy -->|gs4| App["app.create_solver"]
    App --> Search["Heuristic search"]
    Strategy -->|paley-ng| Exact["Paley/Ito or input error"]
    Search --> Candidate{"Energy = 0?"}
    Candidate -->|yes| Verify["Residual and full matrix verification"]
    Candidate -->|no| Result["RunRecord"]
    Exact --> Verify
    Verify --> Result
    Result -->|RunRecord| Batch
    Batch -->|ordered outcomes| CLI
    CLI -->|completed runs| Store["Optional SQLite write preparation"]
    Store --> Transaction["Resolve state and append run in one transaction"]
```

The batch CLI supports `gs4` and `paley-ng`. The latter runs the deterministic
order-208 reference described in [Constructions](constructions.md).
The CLI and the start benchmark both use `workflow.plan_runs` to turn sequence
lengths and a seed range into an ordered tuple of `RunTask` instances.

## Ownership

| Module | Responsibility |
| --- | --- |
| `run.py` | Repository launcher for `hadamard.cli` with a default database path |
| `src/hadamard/cli.py` | Argument parsing, selection of execution settings and terminal output |
| `src/hadamard/batch.py` | Ordered execution, worker pool and typed run failures |
| `src/hadamard/workflow.py` | Run planning, strategy dispatch and typed run records |
| `src/hadamard/app.py` | Solver, tracker, verifier and observer composition |
| `src/hadamard/models.py` | Search requests, configuration, results and phase events |
| `src/hadamard/solver.py` | Search phases and candidate accounting |
| `src/hadamard/monitoring.py` | Observer-based phase timings and run statistics |
| `src/hadamard/negacyclic_gs4/` | GS4 starts, construction, independent verification, state identity, tracker and kernels |
| `src/hadamard/storage.py` | SQLite state preparation, run transactions and read-only audit |
| `src/hadamard/legacy_import.py` | Explicit import of historical SQLite files |
| `src/hadamard/solution_analysis.py` | Versioned structural features and JSON catalog export |

The historical workflow and its experimental tools are available at commit
`cb3a4a1`. See [Development](development.md#research-utilities) for current tools.

## Acceptance boundary

The search operates on four binary sequences. A zero-energy candidate must
pass independent verification before the workflow accepts it as a solution.
The verifier checks the sequence equations, builds the matrix and checks row
norms and pairwise orthogonality. It encodes each row as a bit mask. For two
rows of order `m` with `d` differing signs, their exact dot product is `m - 2d`.

The workflow also records the best state reached on unsolved runs. The SQLite
adapter stores each distinct snapshot once and records every run that reached
it. The explicit database audit checks stored snapshots and foreign keys. See
[Experiments](experiments.md) for its exact contract.

## Solver composition

The CLI creates one `RunTask` per seed. A GS4 task carries `SearchOptions`
with its configuration and start kind. A Paley/Ito task selects the exact
construction directly. `hadamard.app.create_solver` supplies the GS4 start
generator, tracker factory, independent verifier and optional observers.

`SolveResult` owns the request and a read-only sequence snapshot. `RunRecord`
adds the selected method and the run's metrics for the CLI and SQLite writer.
One `RunMetrics` collector aggregates phase work and timings, with an optional
per-phase trace.

The batch runner takes a sequence of tasks and a task executor. The CLI and
start benchmark supply tasks to the same runner. The runner reports each
finished task and returns outcomes in input order. The SQLite writer returns
the number of committed runs to the CLI.

The solver controls candidate order and budget. The negacyclic GS4 tracker owns
the working sequence array and caches. Its Tabu kernel consumes an isolated
snapshot and hands back an improved state. The solver prepares that kernel before
the run timer when the budget can fund a Tabu step.

For targeted escape, the backend supplies candidate start states and the solver
runs the same search loop with a fresh tracker for each quench. The outer budget
covers each proposed start and every nested evaluation. One aggregate phase event
accounts for the targeted work.
