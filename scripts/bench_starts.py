"""Compare random and cyclic starts using the shared run batch."""

from hadamard.batch import run_batch
from hadamard.models import SearchConfig, SolveRequest
from hadamard.negacyclic_gs4.starts import StartKind
from hadamard.workflow import RunRecord, RunTask, SearchOptions


def run_sweep(
    n: int, seeds: int, candidate_budget: int, start_kind: StartKind, *, workers: int = 8
) -> tuple[RunRecord, ...]:
    """Run one start mode for consecutive seeds beginning at 42."""
    if seeds < 1:
        raise ValueError("seeds must be positive")
    method = SearchOptions(SearchConfig(targeted_escape=False), start_kind)
    tasks = [
        RunTask(SolveRequest(n, 42 + offset, candidate_budget), method) for offset in range(seeds)
    ]
    batch = run_batch(tasks, workers=workers)
    if failures := batch.failures:
        details = "; ".join(
            f"seed={failure.task.request.seed}: {failure.message}" for failure in failures
        )
        raise RuntimeError(f"{start_kind}: {len(failures)}/{seeds} runs failed: {details}")

    records = batch.records
    solved = sum(record.result.solved for record in records)
    best_energy = min(record.result.energy for record in records)
    total_seconds = sum(record.result.elapsed_seconds for record in records)
    print(
        f"  {start_kind}: n={n} {solved}/{len(records)} solved "
        f"best_energy={best_energy} {total_seconds:.1f}s"
    )
    return records


if __name__ == "__main__":
    for kind in StartKind:
        run_sweep(44, 30, 100_000_000, kind)
