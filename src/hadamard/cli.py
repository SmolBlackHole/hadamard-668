"""Run Hadamard searches and constructions, or audit a SQLite database."""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import assert_never

from .batch import BatchResult, RunFailure, RunOutcome, effective_worker_count, run_batch
from .models import SearchConfig
from .negacyclic_gs4.starts import StartKind
from .storage import audit_database, check_database, save_runs
from .workflow import (
    DEFAULT_CANDIDATE_BUDGET,
    DEFAULT_SEED,
    RunMethod,
    RunRecord,
    RunTask,
    SearchOptions,
    Strategy,
    plan_runs,
    strategy_for,
)

_DEFAULT_ORDER = 668


def _format_time(seconds: float) -> str:
    if seconds < 0.001:
        return f"{seconds * 1_000_000:.0f}us"
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    return f"{seconds:.1f}s"


class _Progress:
    """Report completed work at most twice a second and once at the end."""

    def __init__(self) -> None:
        self.started = self.last_update = time.perf_counter()

    def __call__(self, completed: int, total: int, details: str = "") -> None:
        now = time.perf_counter()
        final = completed == total
        if not final and now - self.last_update < 0.5:
            return
        rate = completed / max(now - self.started, 1e-9)
        eta = (total - completed) / rate if rate else 0
        status = f"[{completed}/{total}]"
        if details:
            status += f" {details}"
        status += f" {rate:.1f} runs/s ETA {_format_time(eta)}"
        print(f"\r{status:<79}", end="\n" if final else "", flush=True)
        self.last_update = now


def _database_error(error: Exception) -> int:
    print(f"Database error: {error}", file=sys.stderr)
    return 1


def _audit(path: Path) -> int:
    print(f"Auditing database {path}...")
    try:
        report = audit_database(path)
    except (ValueError, OSError, sqlite3.Error) as error:
        return _database_error(error)
    for failure in report.failures:
        print(f"  FAIL {failure}")
    print(f"{report.valid}/{report.checked} states valid, {report.quarantined} quarantined")
    return 0 if report.ok else 1


def _print_run_plan(tasks: Sequence[RunTask], workers: int, output: Path | None) -> None:
    first = tasks[0]
    ns = sorted({task.request.n for task in tasks})
    n_label = ",".join(str(n) for n in ns)
    order_label = ",".join(str(4 * n) for n in ns)
    plan = f"Search: strategy={strategy_for(first.method)} n={n_label} order={order_label} runs={len(tasks)}"
    budget = ""
    start = ""
    if isinstance(first.method, SearchOptions):
        seeds = sorted({task.request.seed for task in tasks})
        seed_label = str(seeds[0]) if len(seeds) == 1 else f"{seeds[0]}..{seeds[-1]}"
        plan += f" seeds={seed_label}"
        budget = f"budget={first.request.candidate_budget:,} candidate evaluations/run "
        start = f" start={first.method.start_kind}"
    print(plan)
    print(f"  {budget}workers={workers}{start} output={output or 'disabled'}")


def _print_result(record: RunRecord, *, timings: bool) -> None:
    result = record.result
    request = result.request
    outcome = "solved" if result.solved else "unsolved"
    searching = isinstance(record.method, SearchOptions)
    seed = f" seed={request.seed}" if searching else ""
    budget = f"/{request.candidate_budget}" if searching else ""
    print(
        f"{strategy_for(record.method)} order={4 * request.n}{seed} {outcome} "
        f"energy={result.energy} evaluations={result.candidate_evals}{budget} "
        f"elapsed={result.elapsed_seconds:.3f}s  {record.metrics.display()}"
    )
    if timings and record.metrics.timings:
        print("Phase timings")
        for phase, seconds in record.metrics.timings.items():
            print(f"  {phase:<12} {seconds:.6f}s")
    if record.metrics.events:
        print("Phase trace")
        for event in record.metrics.events:
            print(
                f"  {event.phase:<12} energy={event.energy_before} -> {event.energy_after} "
                f"best={event.best_energy} "
                f"evaluations={event.evaluations} moves={event.accepted_moves}"
            )


def _print_failure(failure: RunFailure) -> None:
    request = failure.task.request
    seed = f" seed={request.seed}" if isinstance(failure.task.method, SearchOptions) else ""
    print(f"n={request.n}{seed} FAILED: {failure.message}")


def _run_tasks(tasks: Sequence[RunTask], workers: int, *, timings: bool) -> BatchResult:
    total = len(tasks)
    if workers <= 1:

        def display_serial(completed: int, outcome: RunOutcome) -> None:
            if total > 1:
                print(f"[{completed}/{total}]", end=" ", flush=True)
            if isinstance(outcome, RunFailure):
                _print_failure(outcome)
            else:
                _print_result(outcome, timings=timings)

        return run_batch(tasks, workers=workers, on_complete=display_serial)

    solved = failed = 0
    best_energy: int | None = None
    progress = _Progress()

    def display_parallel(completed: int, outcome: RunOutcome) -> None:
        nonlocal solved, failed, best_energy
        if isinstance(outcome, RunFailure):
            failed += 1
        else:
            solved += int(outcome.result.solved)
            energy = outcome.result.energy
            best_energy = energy if best_energy is None else min(energy, best_energy)
        best = best_energy if best_energy is not None else "-"
        progress(completed, total, f"solved={solved} failed={failed} best_e={best}")

    batch = run_batch(tasks, workers=workers, on_complete=display_parallel)
    for outcome in batch.outcomes:
        if isinstance(outcome, RunFailure):
            _print_failure(outcome)
        elif (timings and outcome.metrics.timings) or outcome.metrics.events:
            _print_result(outcome, timings=timings)
    return batch


def _print_summary(records: Sequence[RunRecord]) -> None:
    by_n: dict[int, list[RunRecord]] = {}
    for record in records:
        by_n.setdefault(record.result.request.n, []).append(record)
    for n, group in sorted(by_n.items()):
        solved = sum(record.result.solved for record in group)
        best = min(record.result.energy for record in group)
        average = sum(record.result.elapsed_seconds for record in group) / len(group)
        print(
            f"  n={n:>3}  {solved}/{len(group)} solved  best_e={best}  avg {_format_time(average)}"
        )


def _plan_runs(args: argparse.Namespace) -> tuple[RunTask, ...]:
    lengths: list[int] = []
    for order in args.order or (_DEFAULT_ORDER,):
        if order <= 0 or order % 4:
            raise ValueError(f"order must be a positive multiple of 4, got {order}")
        lengths.append(order // 4)

    strategy = Strategy(args.strategy)
    method: RunMethod
    if strategy is Strategy.GS4:
        method = SearchOptions(
            config=SearchConfig(targeted_escape=args.targeted_escape),
            start_kind=StartKind(args.start_kind),
        )
    elif strategy is Strategy.PALEY_NG:
        method = strategy
    else:
        assert_never(strategy)

    return plan_runs(
        lengths,
        method,
        runs=args.runs,
        first_seed=args.seed,
        candidate_budget=args.candidate_budget,
        trace_phases=args.trace_phases,
    )


def _parser(default_output: Path | None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    execution = parser.add_argument_group("execution")
    execution.add_argument("--strategy", choices=list(Strategy), default=Strategy.GS4)
    execution.add_argument(
        "--order",
        action="extend",
        nargs="+",
        type=int,
        metavar="ORDER",
        help=f"One or more Hadamard matrix orders (default: {_DEFAULT_ORDER})",
    )
    execution.add_argument("--runs", type=int, default=1, help="Runs per matrix order")
    execution.add_argument("--workers", type=int, default=1)
    execution.add_argument("--output", type=Path, default=default_output)
    execution.add_argument("--no-output", action="store_true")
    execution.add_argument("--check", type=Path, help="Audit an existing SQLite database and exit")
    search = parser.add_argument_group("GS4 search")
    search.add_argument("--seed", type=int, default=DEFAULT_SEED, help="First seed for each order")
    search.add_argument("--candidate-budget", type=int, default=DEFAULT_CANDIDATE_BUDGET)
    search.add_argument("--start-kind", choices=list(StartKind), default=StartKind.RANDOM)
    search.add_argument(
        "--no-targeted-escape",
        dest="targeted_escape",
        action="store_false",
        default=SearchConfig().targeted_escape,
        help="Skip the targeted escape phase",
    )
    diagnostics = parser.add_argument_group("diagnostics")
    diagnostics.add_argument(
        "--timings", action="store_true", help="Report aggregate phase timings"
    )
    diagnostics.add_argument(
        "--trace-phases", action="store_true", help="Show each completed phase"
    )
    return parser


def main(argv: list[str] | None = None, *, default_output: Path | None = None) -> int:
    """Run the command line with an optional default SQLite output path."""
    parser = _parser(default_output)
    args = parser.parse_args(argv)
    try:
        if args.check is not None:
            return _audit(args.check)
        try:
            tasks = _plan_runs(args)
            workers = effective_worker_count(args.workers, len(tasks))
        except ValueError as error:
            parser.error(str(error))

        output: Path | None = None if args.no_output else args.output
        if output is not None and output.exists():
            try:
                check_database(output)
            except (ValueError, OSError, sqlite3.Error) as error:
                return _database_error(error)
        is_batch = len(tasks) > 1
        if is_batch or output is not None:
            _print_run_plan(tasks, workers, output)
        batch = _run_tasks(tasks, workers, timings=args.timings)
        records = batch.records
        failed = len(batch.failures)
        if failed:
            print(f"{failed}/{len(tasks)} runs failed.")
        if not records:
            print("No run completed successfully.")
            return 1
        if is_batch:
            _print_summary(records)
        if output is not None:
            noun = "run" if len(records) == 1 else "runs"
            print(f"Saving {len(records)} {noun} to {output}...", flush=True)
            try:
                saved = save_runs(
                    output,
                    records,
                    include_metrics=args.timings or args.trace_phases,
                )
            except (ValueError, OSError, sqlite3.Error) as error:
                return _database_error(error)
            print(f"Saved {saved} {'run' if saved == 1 else 'runs'} to {output}.")
        return int(failed > 0)
    except KeyboardInterrupt:
        print("\nInterrupted; pending work stopped.")
        return 130
