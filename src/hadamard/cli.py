"""Run the serial negacyclic GS4 search."""

from __future__ import annotations

import argparse

from src.generator import START_KINDS

from .app import create_app
from .models import SearchConfig, SolveRequest


def main(argv: list[str] | None = None) -> int:
    """Parse a run request, execute it, and display its outcome."""
    defaults = SearchConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, default=668, help="Hadamard matrix order")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidate-budget", type=int, default=100_000_000)
    parser.add_argument("--start-kind", choices=START_KINDS, default="random")
    parser.add_argument("--no-tabu", action="store_true", help="Disable Tabu walks")
    parser.add_argument("--no-kick", action="store_true", help="Disable random kicks")
    parser.add_argument("--timings", action="store_true", help="Report aggregate phase timings")
    parser.add_argument("--trace-phases", action="store_true", help="Show each completed phase")
    args = parser.parse_args(argv)

    if args.order <= 0 or args.order % 4:
        parser.error("order must be a positive multiple of 4")

    try:
        request = SolveRequest(args.order // 4, args.seed, args.candidate_budget)
        config = SearchConfig(
            tabu_steps=0 if args.no_tabu else defaults.tabu_steps,
            kick=not args.no_kick,
        )
        app = create_app(
            config,
            start_kind=args.start_kind,
            timings=args.timings,
            trace_phases=args.trace_phases,
        )
        result = app.solver.solve(request)
    except ValueError as error:
        parser.error(str(error))

    outcome = "solved" if result.solved else "unsolved"
    print(
        f"GS4 order={args.order} seed={request.seed} {outcome} "
        f"energy={result.energy} evaluations={result.candidate_evals}/{request.candidate_budget} "
        f"elapsed={result.elapsed_seconds:.3f}s"
    )
    if app.timings is not None:
        print("Phase timings")
        for phase, seconds in app.timings.seconds.items():
            print(f"  {phase:<12} {seconds:.6f}s")
    if app.trace is not None:
        print("Phase trace")
        for event in app.trace:
            print(
                f"  {event.phase:<12} energy={event.energy_before} -> {event.energy_after} "
                f"evaluations={event.evaluations} moves={event.accepted_moves}"
            )
    return 0
