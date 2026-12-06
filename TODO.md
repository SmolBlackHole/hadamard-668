# Hadamard-668 rewrite

Start from `e10e77c`. Keep the production GS4 workflow in `src/hadamard` and
preserve the exact constructions and historical experiment data.

## 1. Separate the worktree (complete)

- [x] Back up the full tracked diff and the two untracked files under
      `runs/before-rewrite-cleanup-20261206-195059`.
- [x] Restore the reviewed original refactor paths. Retain the rewrite, its
      tests and docs, and the empty-input guard in the shared verifier.
- [x] Check the restored reference and the current rewrite independently.
      The focused suite passed 42 tests and the documentation check passed.

## 2. Finish the GS4 cutover (complete)

- [x] Reuse the production CLI's seed and sweep planning, workers, and SQLite
      output with the new solver. Keep a serial, no-output entry point and
      version statistics emitted by the rewrite.
- [x] Route the main GS4 entry point through the rewrite. Keep the explicit
      Paley order-208 reference and project verification commands usable.
      The former solver remains the comparison path for existing scripts.
- [x] Check deterministic results, result order, independent validation, and
      database round trips. Run the quality suite and build the package.
      All 172 tests passed on Python 3.11 and 3.15. The built wheel passed
      the serial 668 reference, Paley 208, and a two-worker SQLite sweep.

## Reference runs

- Order 668, seed 42, budget 6000, energy 15604480, 6000 evaluations. Sequence
  SHA-256 `bb773147104133e2c29903c2011f0fbf46acb01ef718721dd14c0aa953d889a0`.
- Order 172, seed 0, budget 1000000, energy 5504. The targeted phase accounts
  for 236012 evaluations; the Q-window is disabled in this reference.

## 3. Finish the package boundary (complete)

- [x] Keep CLI parsing, workers, run records, and SQLite in `src/hadamard`.
      `run.py` is the established launcher for the same CLI.
- [x] Give the rewrite its own GS4 starts, exact construction, verifier, and
      identity helpers. The production package imports no legacy `src` modules.
- [x] Keep the existing SQLite schema and test mixed databases with records
      written by the historical path. Restore the legacy source and tests
      after saving their previous changes in
      `runs/before-package-boundary-leur84c8/legacy-changes.patch`.
- [x] Pass 187 tests on Python 3.11 and 3.15. Run the 668 reference, a two-worker
      sweep, Paley 208 and the database audit with the wheel's `hadamard`
      package extracted without the historical `src` package.

## 4. Remove the historical source tree (complete)

- [x] Remove the legacy solver, its dedicated tests, and its order-160
      regression. Retain the rewrite's tests using fixed inputs and independent
      checks.
- [x] Retain database migration, solution catalog generation, start benchmarks
      and quality tooling. Remove the old Q=1 diagnostic and ablation runner.
- [x] Build the wheel and source archive without the legacy modules. Pass 81
      tests on Python 3.11 and 3.15. Run the fixed 668 reference, a two-worker
      sweep, Paley 208, migration, catalog export, and audit outside the checkout.

## 5. Clarify run and state ownership (complete)

- [x] Keep one request per run record, capture immutable result snapshots, and
      use a shared GS4 input check at the representation boundary.
- [x] Give search options to GS4 tasks, use one run metrics collector, and make
      partial failures visible in the CLI exit status.
- [x] Keep SQLite and catalog formats readable. Share catalog metadata and
      reject missing input before publishing a catalog.
- [x] Pass 88 tests on Python 3.11 and 3.15. Check the order-68 and order-668
      reference hashes, historical SQLite fixtures, and partial worker failures
      in the built CLI.

## 6. Separate runs from states in SQLite (complete)

- [x] Prepare and validate the run and state before writing. Reject mismatched
      lengths and results whose exact energy disagrees with their snapshot.
- [x] Store raw snapshots and their exact hashes once in `states`. Store each
      run's options, provenance and measured work in `runs`, with a state foreign
      key. Keep known bad states out of the uniqueness constraint for valid ones.
- [x] Use independent read paths for audit, benchmarks and catalog export.
      Compute catalog features and quick orbits on demand. Make the full audit
      explicit and persist phase details only when requested.
- [x] Import historical databases into a new file from a read-only source.
      Keep standalone solutions, repeated runs, and evidence of rejected rows.
- [x] Update the CLI, tests and docs. Pass 102 tests on Python 3.11 and
      3.15. Run a 668 reference, a two-worker sweep, the read-only catalog and
      an explicit legacy import with the built distribution.

## 7. Consolidate the execution pipeline on Python 3.15 (complete)

- [x] Limit packaging, tooling, CI and the dependency lock to Python 3.15.
- [x] Keep Tabu scores consistent for finite parameters, use the actual budget
      needed for a Tabu step, and derive accounting and trace from each phase's
      reported work. Distinguish the working state from the best result.
- [x] Share ordered batch execution between the CLI and the start benchmark.
      Keep progress and terminal formatting at the CLI boundary.
- [x] Return the committed write count from SQLite. Keep terminal callbacks out
      of the transaction and remove the obsolete benchmark query.
- [x] Pass 108 tests with the locked Python 3.15 environment. Check the 668
      reference, parallel partial success, SQLite audit, in-memory benchmark
      and extreme Tabu weights using the built distribution.

## 8. Reduce the CLI surface (complete)

- [x] Use matrix orders and a single run count for single and multi-order jobs.
      Keep one strategy selector for both.
- [x] Remove Tabu and escape tuning flags with no operational CLI caller. Keep
      their typed `SearchConfig` options and the targeted-escape A/B switch.
- [x] Share ordered task planning between the CLI and the start benchmark.
- [x] Update examples and verify argument errors, paired seeds, worker
      partial failures, both launchers, and the seeded solver references.
      Pass all 109 tests on Python 3.15. Run a two-worker batch and a separate
      SQLite audit from the built wheel.

## 9. Stabilize database creation and speed up the matrix audit (complete)

- [x] Publish a new SQLite database with its schema already committed. Check
      concurrent writers and rollback of a failed first batch.
- [x] Replace Python scalar dot products with exact bitmask comparisons in the
      full matrix audit. Compare against scalar results and seeded references.
- [x] Pass 112 tests on Python 3.15. Run two concurrent CLI writers against a
      new database, audit the result, and verify Paley order 120 from the wheel.

## Research backlog

Keep GF(2) parity repair, neighborhood design, and polar scoring separate from
maintenance work. Use commit `cb3a4a1` for direct comparisons with the
historical solver.
