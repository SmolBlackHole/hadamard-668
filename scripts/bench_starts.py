"""Compare random and cyclic starts using the shared run batch."""

from hadamard.batch import BatchResult, run_batch
from hadamard.models import SearchConfig
from hadamard.negacyclic_gs4.starts import StartKind
from hadamard.workflow import RunRecord, SearchOptions, plan_runs


def run_sweep(
    n: int,
    seeds: int,
    candidate_budget: int,
    start_kind: StartKind | None = None,
    *,
    workers: int = 8,
) -> tuple[RunRecord, ...]:
    """Run the selected start modes in one batch for consecutive seeds beginning at 42."""
    kinds = tuple(StartKind) if start_kind is None else (start_kind,)
    config = SearchConfig(targeted_escape=False)
    tasks = tuple(
        task
        for kind in kinds
        for task in plan_runs(
            (n,), SearchOptions(config, kind), runs=seeds, candidate_budget=candidate_budget
        )
    )
    batch = run_batch(tasks, workers=workers)
    for offset, kind in enumerate(kinds):
        start = offset * seeds
        group = BatchResult(batch.outcomes[start : start + seeds])
        if failures := group.failures:
            details = "; ".join(
                f"seed={failure.task.request.seed}: {failure.message}" for failure in failures
            )
            raise RuntimeError(f"{kind}: {len(failures)}/{seeds} runs failed: {details}")

        records = group.records
        solved = sum(record.result.solved for record in records)
        best_energy = min(record.result.energy for record in records)
        total_seconds = sum(record.result.elapsed_seconds for record in records)
        print(
            f"  {kind}: n={n} {solved}/{len(records)} solved "
            f"best_energy={best_energy} {total_seconds:.1f}s"
        )
    return batch.records


if __name__ == "__main__":
    run_sweep(44, 30, 100_000_000)
