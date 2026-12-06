# Solver

Parent: [Documentation index](README.md)

The production solver searches four binary sequences of length `n`.
`hadamard.app.create_solver` supplies the start generator, tracker factory,
independent verifier, and optional observers. `Solver.solve()` takes a request
with a fixed seed and candidate budget and returns a snapshot of the best
observed state.
The [mathematical model](mathematics.md) derives the exact energy.

## Contents

- [Solver](#solver)
  - [Contents](#contents)
  - [State flow](#state-flow)
  - [Configuration](#configuration)
  - [Tracker state](#tracker-state)
  - [Greedy phase](#greedy-phase)
  - [Tabu walk](#tabu-walk)
  - [Targeted escape](#targeted-escape)
  - [Random kick](#random-kick)
  - [Candidate budget](#candidate-budget)
  - [Pipeline and verification](#pipeline-and-verification)
  - [CLI examples](#cli-examples)

## State flow

```mermaid
flowchart TD
    Init["Build tracker from seeded start"] --> Stop{"Zero energy or budget used?"}
    Stop -->|yes| Done["Return best state"]
    Stop -->|no| Greedy["Greedy single-flip scan"]
    Greedy --> Improved{"Energy improved?"}
    Improved -->|yes| Stop
    Improved -->|no| Tabu["Tabu walk if enabled and affordable"]
    Tabu --> Better{"Energy improved?"}
    Better -->|yes| Stop
    Better -->|no| Escape{"Escape enabled and budget remains?"}
    Escape -->|no| Retry{"Can Tabu retry within budget?"}
    Retry -->|yes| Stop
    Retry -->|no| Done
    Escape -->|yes| Target{"Targeted escape eligible?"}
    Target -->|yes| Quench["Try targeted starts"]
    Target -->|no| Kick["Apply random kick"]
    Quench --> Stop
    Kick --> Stop
```

An unaccepted Tabu excursion or an unsolved nested quench leaves the current
state intact. The solver tracks the best state separately.

## Configuration

| `run.py` option | Default | Meaning |
| --- | --- | --- |
| `--start-kind` | `random` | Start with independent random signs or cyclic shifts |
| `--tabu-steps` | `400` | Maximum steps per Tabu walk |
| `--tabu-tenure` | `5.0` | Initial soft Tabu penalty |
| `--tabu-decay` | `0.7` | Multiplicative penalty decay |
| `--tabu-noise` | `0.2` | Scale of the random score perturbation |
| `--escape-quench-budget` | `10000000` | Evaluation limit per nested quench |
| `--no-tabu` | Off | Disable Tabu throughout the search |
| `--no-kick` | Off | Disable random and targeted escapes |
| `--no-targeted-escape` | Off | Skip targeted quenches |
| `--trace-phases` | Off | Store phase events in the run statistics |

## Tracker state

The negacyclic GS4 tracker owns the current sequences, the reduced residual
`u`, its squared norm `Q`, and the energy `E = 64nQ`. It caches each of the
`4n` single-flip deltas as `int8` along with its squared norm and update
geometry. Each accepted flip updates the affected cache entries.

## Greedy phase

The solver evaluates flips in sequence-major order, in batches of at most 64.
It accepts the first improving flip in the first successful batch. An
improvement leads to another scan. A scan without an improvement passes
control to the available escape phases.

## Tabu walk

Each Tabu step evaluates all `4n` flips. The compiled kernel ranks candidate
`i` with

```math
Q_i'\left(1+\mathrm{tabu}_i+\mathrm{noise}_i\right).
```

The walk explores an isolated tracker snapshot, including sideways and uphill
steps. The outer tracker adopts the best visited state if it strictly improves
on the starting energy. The statistics include every executed Tabu step.
The tracker scales extreme finite weights together before passing them to
the kernel. Kernel preparation runs before the search timer when the budget
can fund a full stalled greedy scan and one Tabu step, totaling `8n` scores.

## Targeted escape

The solver can try targeted escape once per run after repeatedly reaching the
same lowest stalled energy. For each violated lag `k`, the tracker considers
up to five flips per sequence with `d[s,c,k] = -u[k]`. It combines one flip per
sequence and spreads up to 625 starts across the eligible lags. The solver
quenches each selected start with a fresh tracker and the remaining budget.

Quenches inherit the selected search settings and skip recursive targeting.
A better result can update the global best. An unsolved quench leaves the
outer tracker intact.

## Random kick

The random escape flips one column in each of two distinct sequences and
resumes greedy descent from the resulting state.

## Candidate budget

| Work | Evaluations |
| --- | --: |
| One greedy single-flip score | 1 |
| One Tabu step | `4n` |
| One random kick | 1 |
| One targeted start | 1 |
| Nested quench | All of its candidate evaluations |
| Tracker construction | 0 |

An accepted flip costs the entire batch that found it. Each quench charges
its proposed start and evaluated candidates to the same parent budget.
Search can also stop at a local minimum when the remaining budget and
settings offer no escape.

## Pipeline and verification

`hadamard.workflow.execute` composes the production GS4 search for each
seed or verifies an exact Paley/Ito construction directly. A zero-energy
search result passes `verify_candidate()` before acceptance. The verifier
checks the residual equations, builds the full matrix, and audits row
orthogonality independently.

`hadamard.storage` can save each result in SQLite. Verified solutions also enter
the deduplicated solution catalog. Both CLI launchers support SQLite output.
See [Experiments and data](experiments.md) for the storage and audit contracts.

## CLI examples

```bash
python run.py --strategy gs4 --order 668 --candidate-budget 6000 --seed 42 --no-output
python run.py --sweep gs4 40 44 52 --seeds 100 --candidate-budget 6000000 --workers 12
python -m hadamard --order 208 --candidate-budget 6000000 --timings --trace-phases
```

See [Architecture](architecture.md) for the module boundaries.
