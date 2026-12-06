"""Execute a batch of run tasks and retain their outcomes in input order."""

import signal
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from dataclasses import dataclass

from .workflow import RunRecord, RunTask, execute

_WINDOWS_MAX_WORKERS = 61


@dataclass(frozen=True, slots=True)
class RunFailure:
    """Keep enough information to identify and report a failed attempt."""

    task: RunTask
    message: str


type RunOutcome = RunRecord | RunFailure
type RunExecutor = Callable[[RunTask], RunRecord]
type CompletionObserver = Callable[[int, RunOutcome], None]


@dataclass(frozen=True, slots=True)
class BatchResult:
    """Expose the completed outcomes in the order the tasks were planned."""

    outcomes: tuple[RunOutcome, ...]

    @property
    def records(self) -> tuple[RunRecord, ...]:
        """Return the runs that produced results."""
        return tuple(outcome for outcome in self.outcomes if isinstance(outcome, RunRecord))

    @property
    def failures(self) -> tuple[RunFailure, ...]:
        """Return the attempts that failed before producing results."""
        return tuple(outcome for outcome in self.outcomes if isinstance(outcome, RunFailure))


def effective_worker_count(workers: int, task_count: int) -> int:
    """Cap workers at the number of tasks and check the platform limit."""
    if workers < 1:
        raise ValueError("workers must be positive")
    count = min(workers, task_count)
    if sys.platform == "win32" and count > _WINDOWS_MAX_WORKERS:
        raise ValueError(f"Windows supports at most {_WINDOWS_MAX_WORKERS} worker processes")
    return count


def _ignore_sigint() -> None:
    """Leave Ctrl+C handling to the parent process."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _run_serial(
    tasks: Sequence[RunTask],
    execute_task: RunExecutor,
    on_complete: CompletionObserver | None,
) -> tuple[RunOutcome, ...]:
    outcomes: list[RunOutcome] = []
    for completed, task in enumerate(tasks, 1):
        try:
            outcome: RunOutcome = execute_task(task)
        except Exception as error:
            outcome = RunFailure(task, str(error) or type(error).__name__)
        outcomes.append(outcome)
        if on_complete is not None:
            on_complete(completed, outcome)
    return tuple(outcomes)


def run_batch(
    tasks: Sequence[RunTask],
    *,
    workers: int = 1,
    execute_task: RunExecutor = execute,
    on_complete: CompletionObserver | None = None,
) -> BatchResult:
    """Run tasks serially or via a process pool.

    The observer is called in the parent with the number of attempts completed
    and the latest outcome. A custom executor used in parallel must be picklable.
    """
    count = effective_worker_count(workers, len(tasks))
    if count <= 1:
        return BatchResult(_run_serial(tasks, execute_task, on_complete))

    completed_runs: list[tuple[int, RunOutcome]] = []
    indexes: dict[Future[RunRecord], int] = {}
    with ProcessPoolExecutor(max_workers=count, initializer=_ignore_sigint) as pool:
        try:
            for index, task in enumerate(tasks):
                indexes[pool.submit(execute_task, task)] = index
            for completed, future in enumerate(as_completed(indexes), 1):
                index = indexes[future]
                try:
                    outcome: RunOutcome = future.result()
                except Exception as error:
                    outcome = RunFailure(tasks[index], str(error) or type(error).__name__)
                completed_runs.append((index, outcome))
                if on_complete is not None:
                    on_complete(completed, outcome)
        except KeyboardInterrupt:
            for future in indexes:
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            raise

    completed_runs.sort(key=lambda completed_run: completed_run[0])
    return BatchResult(tuple(outcome for _, outcome in completed_runs))
