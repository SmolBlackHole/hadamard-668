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
| `--no-targeted-escape` | Off | Skip targeted quenches |
| `--timings` | Off | Show aggregate phase timings |
| `--trace-phases` | Off | Store phase events in the run statistics |

Set `SearchOptions(config=SearchConfig(...))` in Python to tune Tabu, kicks,
or the nested quench budget. `tabu_steps=0` disables Tabu, including in
quenches. `kick=False` disables random and targeted escapes.

## Tracker state

The negacyclic GS4 tracker owns the current sequences, the reduced residual
`u`, its squared norm `Q`, and the energy `E = 64nQ`. It caches each of the
`4n` single-flip deltas as `int8` along with its squared norm and update
geometry. Tracker construction uses one table of signed forward products to
derive both the residual and the deltas. Construction and accepted flips reuse
the same length-dependent neighbor geometry.

## Greedy phase

GS4 scans flips in sequence-major order. Its compiled Greedy path stops at the
first negative score change and applies that flip directly. A successful scan
still charges through the end of the corresponding block of up to 64 candidates.
An improvement leads to another scan. A scan without an improvement passes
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
the kernel. Penalties and noise use the same flat candidate order as the delta
columns, so the kernel only decodes the chosen flip. The private Tabu snapshot
groups its deltas by lag and skips any lag whose residual is zero. The temporary
score array uses the smallest signed dtype that fits the worst-case partial
sum `m(2n + 1)`, with `m = floor((n - 1) / 2)`. The total score uses `int64`.
On adoption, the tracker converts the deltas back to the candidate-major layout
used by greedy search. The matching kernel specialization is prepared before
the search timer when the budget can fund a full stalled greedy scan and one
Tabu step, totaling `8n` scores.

## Targeted escape

The solver can try targeted escape once per run after repeatedly reaching the
same lowest stalled energy. For each violated lag `k`, the tracker considers
up to five flips per sequence with `d[s,c,k] = -u[k]`. It combines one flip per
sequence and spreads up to 625 starts across the eligible lags. Each quench
gets an independent tracker and its share of the remaining budget. The GS4
tracker reuses a bounded cache of flipped row blocks across those starts and
adds the four singleton residual changes, since the flips are in distinct rows.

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
orthogonality independently. Both checks use exact XOR and population counts.
The residual check shifts each packed sequence and reverses the signs of the
wrapped entries before counting mismatches. It checks the independent lags,
since the mirrored residual has opposite sign and the even midpoint is zero.
The matrix audit packs its NumPy rows directly. For larger arrays it checks
row blocks with NumPy's vectorized population count when available.

`hadamard.storage` can save each result in SQLite. Verified solutions also enter
the deduplicated solution catalog. Both CLI launchers support SQLite output.
See [Experiments and data](experiments.md) for the storage and audit contracts.

## CLI examples

```bash
python run.py --strategy gs4 --order 668 --candidate-budget 6000 --seed 42 --no-output
python run.py --order 160 176 208 --runs 100 --candidate-budget 6000000 --workers 12
python -m hadamard --order 208 --candidate-budget 6000000 --timings --trace-phases
```

See [Architecture](architecture.md) for the module boundaries.
