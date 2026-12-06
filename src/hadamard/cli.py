"""Run Hadamard searches and constructions, or audit a SQLite database."""

from __future__ import annotations

import argparse
import signal
import sys
import time
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import assert_never

from .models import SearchConfig, SolveRequest
from .negacyclic_gs4.starts import StartKind
from .storage import audit_database, save_runs
from .workflow import RunMethod, RunRecord, RunTask, SearchOptions, Strategy, execute, strategy_for

_WINDOWS_MAX_WORKERS = 61


@dataclass(slots=True)
class _BatchResult:
    """Keep ordered completed runs and the number of failed attempts."""

    records: list[RunRecord]
    failed: int


def _format_time(seconds: float) -> str:
    if seconds < 0.001:
        return f"{seconds * 1_000_000:.0f}us"
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    return f"{seconds:.1f}s"


class _Progress:
    """Report completed work at most twice a second and once at the end."""

    def __init__(self, *, prefix: str = "", unit: str = "rows") -> None:
        self.prefix = prefix
        self.unit = unit
        self.started = self.last_update = time.perf_counter()

    def __call__(self, completed: int, total: int, details: str = "") -> None:
        now = time.perf_counter()
        final = completed == total
        if not final and now - self.last_update < 0.5:
            return
        rate = completed / max(now - self.started, 1e-9)
        eta = (total - completed) / rate if rate else 0
        status = f"{self.prefix}[{completed}/{total}]"
        if details:
            status += f" {details}"
        status += f" {rate:.1f} {self.unit}/s ETA {_format_time(eta)}"
        print(f"\r{status:<79}", end="\n" if final else "", flush=True)
        self.last_update = now


def _audit(path: Path, *, after_sweep: bool = False) -> int:
    print(f"Auditing database {path}...")
    report = audit_database(path, _Progress(prefix="DB audit "))
    for failure in report.failures:
        print(f"  FAIL {failure}")
    prefix = "DB audit: " if after_sweep else ""
    print(f"{prefix}{report.valid}/{report.checked} valid, {report.quarantined} quarantined")
    return 0 if report.ok else 1


def _print_run_plan(tasks: list[RunTask], workers: int, output: Path | None) -> None:
    first = tasks[0]
    ns = sorted({task.request.n for task in tasks})
    seeds = sorted({task.request.seed for task in tasks})
    n_label = ",".join(str(n) for n in ns)
    order_label = ",".join(str(4 * n) for n in ns)
    seed_label = str(seeds[0]) if len(seeds) == 1 else f"{seeds[0]}..{seeds[-1]}"
    print(
        f"Search: strategy={strategy_for(first.method)} n={n_label} order={order_label} "
        f"runs={len(tasks)} seeds={seed_label}"
    )
    budget = ""
    start = ""
    if isinstance(first.method, SearchOptions):
        budget = f"budget={first.request.candidate_budget:,} candidate evaluations/run "
        start = f" start={first.method.start_kind}"
    print(f"  {budget}workers={workers}{start} output={output or 'disabled'}")


def _print_result(record: RunRecord, *, timings: bool) -> None:
    result = record.result
    request = result.request
    outcome = "solved" if result.solved else "unsolved"
    print(
        f"{strategy_for(record.method)} order={4 * request.n} seed={request.seed} {outcome} "
        f"energy={result.energy} evaluations={result.candidate_evals}/{request.candidate_budget} "
        f"elapsed={result.elapsed_seconds:.3f}s  {record.metrics.display()}"
    )
    if timings:
        print("Phase timings")
        for phase, seconds in record.metrics.timings.items():
            print(f"  {phase:<12} {seconds:.6f}s")
    if record.metrics.trace_phases:
        print("Phase trace")
        for event in record.metrics.events:
            print(
                f"  {event.phase:<12} energy={event.energy_before} -> {event.energy_after} "
                f"evaluations={event.evaluations} moves={event.accepted_moves}"
            )


def _ignore_sigint() -> None:
    """Leave Ctrl+C handling to the parent process."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _execute_parallel(tasks: list[RunTask], workers: int) -> _BatchResult:
    total = len(tasks)
    ordered: list[RunRecord | None] = [None] * total
    failures: list[tuple[int, Exception]] = []
    solved = 0
    best_energy: int | None = None
    progress = _Progress(unit="runs")
    indexes: dict[Future[RunRecord], int] = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_ignore_sigint) as pool:
        try:
            for index, task in enumerate(tasks):
                indexes[pool.submit(execute, task)] = index
            for completed, future in enumerate(as_completed(indexes), 1):
                index = indexes[future]
                try:
                    record = future.result()
                except Exception as error:
                    failures.append((index, error))
                else:
                    ordered[index] = record
                    solved += int(record.result.solved)
                    energy = record.result.energy
                    best_energy = energy if best_energy is None else min(energy, best_energy)
                progress(
                    completed,
                    total,
                    f"solved={solved} failed={len(failures)} "
                    f"best_e={best_energy if best_energy is not None else '-'}",
                )
        except KeyboardInterrupt:
            for future in indexes:
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            raise

    for index, error in failures:
        request = tasks[index].request
        print(f"n={request.n} seed={request.seed} FAILED: {error}")
    return _BatchResult([record for record in ordered if record is not None], len(failures))


def _execute_all(tasks: list[RunTask], workers: int, *, timings: bool = False) -> _BatchResult:
    if workers > 1 and len(tasks) > 1:
        batch = _execute_parallel(tasks, workers)
        for record in batch.records:
            if timings or record.metrics.trace_phases:
                _print_result(record, timings=timings)
        return batch

    records: list[RunRecord] = []
    for index, task in enumerate(tasks, 1):
        if len(tasks) > 1:
            print(f"[{index}/{len(tasks)}]", end=" ", flush=True)
        try:
            record = execute(task)
        except Exception as error:
            print(f"n={task.request.n} seed={task.request.seed} FAILED: {error}")
        else:
            records.append(record)
            _print_result(record, timings=timings)
    return _BatchResult(records, len(tasks) - len(records))


def _print_summary(records: list[RunRecord]) -> None:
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


def _plan_runs(args: argparse.Namespace) -> list[RunTask]:
    if args.sweep:
        name, *lengths = args.sweep
        try:
            strategy = Strategy(name)
        except ValueError:
            raise ValueError(f"--sweep strategy must be one of {', '.join(Strategy)}") from None
        if not lengths:
            raise ValueError("--sweep requires at least one n")
        ns = [int(value) for value in lengths]
        runs_per_length = args.seeds
    else:
        strategy = Strategy(args.strategy)
        if args.order <= 0 or args.order % 4:
            raise ValueError("order must be a positive multiple of 4")
        ns = [args.order // 4]
        runs_per_length = args.runs

    method: RunMethod
    if strategy is Strategy.GS4:
        config = SearchConfig(
            tabu_steps=0 if args.no_tabu else args.tabu_steps,
            tabu_tenure=args.tabu_tenure,
            tabu_decay=args.tabu_decay,
            tabu_noise=args.tabu_noise,
            targeted_escape=not args.no_targeted_escape,
            escape_quench_budget=args.escape_quench_budget,
            kick=not args.no_kick,
        )
        method = SearchOptions(config, StartKind(args.start_kind))
    elif strategy is Strategy.PALEY_NG:
        method = strategy
    else:
        assert_never(strategy)

    return [
        RunTask(
            request=SolveRequest(n, args.seed + offset, args.candidate_budget),
            method=method,
            trace_phases=args.trace_phases,
        )
        for n in ns
        for offset in range(runs_per_length)
    ]


def _parser(default_output: Path | None) -> argparse.ArgumentParser:
    defaults = SearchConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    construction = parser.add_argument_group("construction")
    construction.add_argument("--strategy", choices=list(Strategy), default=Strategy.GS4)
    construction.add_argument("--order", type=int, default=668, help="Hadamard matrix order")
    construction.add_argument("--start-kind", choices=list(StartKind), default=StartKind.RANDOM)
    construction.add_argument(
        "--sweep",
        nargs="+",
        metavar=("STRATEGY", "N"),
        help="Run one strategy for one or more sequence lengths n",
    )
    execution = parser.add_argument_group("execution")
    execution.add_argument("--candidate-budget", type=int, default=100_000_000)
    execution.add_argument("--seed", type=int, default=42)
    execution.add_argument("--runs", type=int, default=1)
    execution.add_argument("--seeds", type=int, default=10)
    execution.add_argument("--workers", type=int, default=1)
    execution.add_argument("--output", type=Path, default=default_output)
    execution.add_argument("--no-output", action="store_true")
    execution.add_argument("--no-verify", action="store_true", help="Skip the post-sweep DB audit")
    execution.add_argument("--check", type=Path, help="Audit an existing SQLite database and exit")
    solver = parser.add_argument_group("solver")
    solver.add_argument("--tabu-steps", type=int, default=defaults.tabu_steps)
    solver.add_argument("--tabu-tenure", type=float, default=defaults.tabu_tenure)
    solver.add_argument("--tabu-decay", type=float, default=defaults.tabu_decay)
    solver.add_argument("--tabu-noise", type=float, default=defaults.tabu_noise)
    solver.add_argument("--escape-quench-budget", type=int, default=defaults.escape_quench_budget)
    solver.add_argument("--no-targeted-escape", action="store_true")
    solver.add_argument("--no-tabu", action="store_true")
    solver.add_argument("--no-kick", action="store_true")
    solver.add_argument("--timings", action="store_true", help="Report aggregate phase timings")
    solver.add_argument("--trace-phases", action="store_true", help="Show each completed phase")
    return parser


def main(argv: list[str] | None = None, *, default_output: Path | None = None) -> int:
    """Run the command line with an optional default SQLite output path."""
    parser = _parser(default_output)
    args = parser.parse_args(argv)
    if min(args.runs, args.seeds, args.workers) < 1:
        parser.error("runs, seeds, and workers must be positive")

    try:
        if args.check is not None:
            return _audit(args.check)
        try:
            tasks = _plan_runs(args)
        except ValueError as error:
            parser.error(str(error))

        workers = min(args.workers, len(tasks))
        if sys.platform == "win32" and workers > _WINDOWS_MAX_WORKERS:
            parser.error(f"Windows supports at most {_WINDOWS_MAX_WORKERS} worker processes")
        output: Path | None = None if args.no_output else args.output
        is_batch = len(tasks) > 1
        if is_batch or output is not None:
            _print_run_plan(tasks, workers, output)
        batch = _execute_all(tasks, workers, timings=args.timings)
        records = batch.records
        if batch.failed:
            print(f"{batch.failed}/{len(tasks)} runs failed.")
        if not records:
            print("No run completed successfully.")
            return 1
        if is_batch:
            _print_summary(records)
        status = int(batch.failed > 0)
        if output is not None:
            noun = "run" if len(records) == 1 else "runs"
            print(f"Saving {len(records)} {noun} to {output}...", flush=True)
            save_runs(output, records, _Progress(prefix="DB write "))
            if args.sweep:
                if args.no_verify:
                    print("Database audit skipped (--no-verify).")
                else:
                    status = max(status, _audit(output, after_sweep=True))
        return status
    except KeyboardInterrupt:
        print("\nInterrupted; pending work stopped.")
        return 130
