# Experiments and data

Parent: [Documentation index](README.md)

A solver run can be evaluated only if its instance, seed, budget,
configuration, code revision, and acceptance checks are preserved. This
document defines that contract. Historical aggregates without raw artifacts
are not part of the canonical evidence.

## Contents

- [Experiments and data](#experiments-and-data)
  - [Contents](#contents)
  - [Runs and states](#runs-and-states)
  - [State identities](#state-identities)
    - [Exact state](#exact-state)
    - [Quick orbit](#quick-orbit)
  - [Persistence and verification](#persistence-and-verification)
  - [Candidate evaluations](#candidate-evaluations)
  - [Statistics schema v4](#statistics-schema-v4)
  - [Statistics schema v3](#statistics-schema-v3)
  - [Statistics schema v2](#statistics-schema-v2)
  - [Phase traces](#phase-traces)
  - [Ablations](#ablations)
  - [Comparing other solvers](#comparing-other-solvers)
  - [Local solution catalog](#local-solution-catalog)
  - [Database migration](#database-migration)

## Runs and states

The SQLite database records two kinds of data:

- `states` owns the raw `int8` sequences, their exact SHA-256 hash, energy and
  verification status. It includes the best states from unsolved runs.
- `runs` records the method, effective search options, code revision, measured
  time and candidate evaluations. Each run references its best state.

```mermaid
erDiagram
    STATES ||--o{ RUNS : "best state"
    STATES {
        int id PK
        int n
        blob sequence_bytes
        string exact_hash
        int energy
        boolean verified
        string quarantine_reason
    }

    RUNS {
        int id PK
        int state_id FK
        string strategy
        int seed
        int candidate_evals
        int candidate_budget
        float elapsed_s
        string start_kind
        string solver_config_json
        string code_revision
        string stats_json
    }
```

When two runs reach the same snapshot, they keep separate measurements and
reference the same state. The solution catalog reads verified states. A
quarantined state remains available for inspection, and a valid rediscovery
can be stored under the same exact hash.

## State identities

The database stores the exact identity. The catalog derives the quick orbit.

### Exact state

`exact_hash` is the SHA-256 hash of the raw `(4, n)` bytes in `int8` format.
It identifies one exact stored representative and provides an integrity check
for `sequence_bytes`. The catalog exports the digest as `validation_hash`.

### Quick orbit

`orbit_hash` is the SHA-256 hash of a canonical representative under:

- independent negashifts of the four sequences;
- independent reversals of the four sequences;
- permutations of the four sequences.

The canonicalizer is named `gs4-quick-orbit-v1`. Decimation is not part of this
equivalence relation. `orbit_hash` therefore does not fully classify all
mathematically equivalent Hadamard matrices.

## Persistence and verification

`hadamard.storage.save_runs()` prepares each snapshot and checks its length,
alphabet and exact energy before writing. It resolves the state and inserts
the run in one transaction. The workflow checks the residual equations and
the full matrix before accepting a solution.

A new database becomes visible after its schema is committed. A failed batch
rolls back its states and runs. If it was the first batch, the empty database
is ready for a retry.

Seed, candidate budget, start kind and solver configuration describe
heuristic runs. For an exact Paley/Ito run, the strategy identifies the
construction and the search options are empty.

```bash
python run.py --check data/hadamard.db
```

Saving a sweep validates the new results. Run `--check` for a read-only audit
of stored state bytes, hashes, exact residual energy, and foreign keys. The
full matrix check belongs to the
[pipeline acceptance boundary](solver.md#pipeline-and-verification).

## Candidate evaluations

Candidate evaluations are logical work units of the current solver:

- a computed greedy single-flip score counts as 1;
- a tabu step counts as `4n`;
- a random kick counts as 1;
- a targeted proposal counts as 1 plus the work of its quench.

`candidate_budget` is the configured limit; `candidate_evals` is the work
actually evaluated. These values support paired comparisons within the same
solver revision. They are not hardware-independent operations or directly
comparable to candidate counts from other implementations.

Historical results from the recursive `construct` strategy have a separate
[budget limitation](constructions.md#recursive-budget-limitation).

## Statistics schema v4

With `--timings` or `--trace-phases`, the SQLite writer stores
`stats_json.stats_schema_version = 4`. Observers accumulate work, moves, and
elapsed time from completed phases. Runs always keep total candidate
evaluations and elapsed time.
The evaluation fields are `greedy_candidate_evals`, `tabu_candidate_evals`,
`escape_candidate_evals`, and `quench_candidate_evals`. Their sum equals
`total_candidate_evals` and the run's `candidate_evals` column. Targeted
proposals count as escape work, and search inside them counts as quench work.

`solve_phase` records the phase that reached zero energy. The exact Paley/Ito
path records zero search evaluations.

## Statistics schema v3

Version 3 used the same aggregate counters. During targeted escape,
`energy_after` used the working tracker's energy for unsolved quenches and
zero for a successful quench. Existing statistics retain their recorded version.

## Statistics schema v2

The historical workflow at `cb3a4a1` wrote `stats_json.stats_schema_version = 2`.
These records separate work, accepted transitions, and solution origin.

| Group | Fields |
| --- | --- |
| Work | `greedy_candidate_evals`, `tabu_candidate_evals`, `escape_candidate_evals`, `quench_candidate_evals` |
| Transitions | `greedy_moves`, `tabu_moves`, `random_kicks`, `targeted_quenches`, `quench_moves` |
| Time | `greedy_time_s`, `tabu_time_s`, `escape_time_s`, `rebuild_time_s` |
| Solution | `solve_phase`, `solve_q_before`, and phase-specific counters |

The four work fields sum to `total_candidate_evals`, which must equal the
consumed budget. Accepted moves are not a performance unit: for example,
tabu moves remain counted even if the walk as a whole is discarded.

## Phase traces

With `--trace-phases`, the solver records compact events for

```text
INITIALIZE -> GREEDY -> TABU -> TARGETED or RANDOM_KICK -> GREEDY
```

Version 4 events include the phase, working tracker energy before and after it,
best energy found so far, evaluations, accepted moves, elapsed seconds, and
targeted proposal count.
Version 2 events use reduced `Q` values and also include move directions and
endpoint hashes.

A targeted event summarizes several branched starts and nested searches. It
is not a single topological edge in the state space.

## Ablations

Use separate sweeps with the same seeds, candidate budget and worker count to
compare solver settings. For example, run targeted escape with and without
`--no-targeted-escape`:

```bash
python -m hadamard --order 172 188 204 --seed 0 --runs 50 \
  --candidate-budget 6000000 --workers 8 --output runs/targeted.db
python -m hadamard --order 172 188 204 --seed 0 --runs 50 \
  --candidate-budget 6000000 --workers 8 --no-targeted-escape \
  --output runs/no-targeted.db
```

For older experiments on the Q handoff, the original ablation runner is
available at commit `cb3a4a1`.

The primary comparison metrics are:

- solve rate across paired seeds;
- total runtime per solution, including failed runs;
- solutions and quick orbits per worker-hour;
- candidate evaluations per solution;
- median and p90, always reported alongside solve rate and total cost.

Files under `runs/` are local experiment artifacts and are not versioned.
If individual runs fail, the CLI saves completed runs and returns exit code 1.

## Comparing other solvers

Before comparing results, establish at least:

- the sequence family, particularly cyclic versus negacyclic;
- sequence length `n` and matrix order `4n`;
- the initial-state distribution and seed set;
- the stopping rule and candidate or time budget;
- code revision, hardware, and worker count;
- exact verification;
- the equivalence relation used for deduplication.

Different search spaces belong in separate benchmark rows. A lower `Q` is not
a success unless it produces more verified solutions under the same cost
contract.

## Local solution catalog

The repository does not ship a solution-catalog snapshot. Generate a catalog
from an existing local database:

```bash
python -m scripts.analyze_solutions \
  --database data/hadamard.db \
  --output runs/solution-catalog.json
```

The catalog opens the database read-only and computes
`gs4-solution-features-v1` on demand. Its features include NAF signatures,
pair separators, neighboring-Q histograms, symbol distributions, quick-orbit
size, and membership in the implemented Paley orbit.

The script refuses to run if the specified database is missing, preventing an
accidental empty catalog from a missing input. Catalog counts and length
coverage depend on the database supplied; retain that database and the code
revision when reporting results.

## Database migration

Import a database from the previous `runs` and `solutions` layout into a new
file:

```bash
python -m scripts.migrate_database data/hadamard-legacy.db data/hadamard.db
```

The importer reads the source in place and requires a fresh destination.
It preserves repeated runs and can import standalone solutions with no
associated run. Keep the source archive for the original rows and their
metadata. The report lists any rows it could not import.
