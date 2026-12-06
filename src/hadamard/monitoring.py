"""Optional collectors for search observations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field

from .models import Phase, PhaseEvent


@dataclass(slots=True)
class PhaseTimings:
    """Accumulate elapsed seconds by phase across a run."""

    seconds: dict[Phase, float] = field(default_factory=dict[Phase, float])

    def record(self, event: PhaseEvent) -> None:
        """Add the measured time of a completed phase."""
        self.seconds[event.phase] = self.seconds.get(event.phase, 0.0) + event.elapsed_seconds


@dataclass(slots=True)
class RunMetrics:
    """Collect versioned run statistics from the observed phase boundaries."""

    trace_phases: bool = False
    greedy_moves: int = 0
    tabu_moves: int = 0
    random_kicks: int = 0
    targeted_quenches: int = 0
    quench_moves: int = 0
    greedy_candidate_evals: int = 0
    tabu_candidate_evals: int = 0
    escape_candidate_evals: int = 0
    quench_candidate_evals: int = 0
    tabu_improvements: int = 0
    tabu_solves: int = 0
    tabu_walks: int = 0
    solve_phase: Phase | None = None
    _timings: PhaseTimings = field(default_factory=PhaseTimings, init=False)
    _events: list[PhaseEvent] = field(default_factory=list[PhaseEvent], init=False)

    def record(self, event: PhaseEvent) -> None:
        """Partition completed evaluation and move counts among search phases."""
        self._timings.record(event)
        if self.trace_phases:
            self._events.append(event)

        match event.phase:
            case Phase.INITIALIZE:
                pass
            case Phase.GREEDY:
                self.greedy_moves += event.accepted_moves
                self.greedy_candidate_evals += event.evaluations
            case Phase.TABU:
                self.tabu_moves += event.accepted_moves
                self.tabu_candidate_evals += event.evaluations
                self.tabu_walks += 1
                self.tabu_improvements += int(event.energy_after < event.energy_before)
                self.tabu_solves += int(event.energy_after == 0)
            case Phase.RANDOM_KICK:
                self.random_kicks += event.accepted_moves
                self.escape_candidate_evals += event.evaluations
            case Phase.TARGETED:
                self.targeted_quenches += event.proposals
                self.quench_moves += event.accepted_moves - event.proposals
                self.escape_candidate_evals += event.proposals
                self.quench_candidate_evals += event.evaluations - event.proposals

        if self.solve_phase is None and event.energy_after == 0:
            self.solve_phase = event.phase

    @property
    def timings(self) -> Mapping[Phase, float]:
        """Return elapsed seconds by completed phase."""
        return self._timings.seconds

    @property
    def events(self) -> Sequence[PhaseEvent]:
        """Return the recorded trace if tracing was enabled."""
        return self._events

    @property
    def total_candidate_evals(self) -> int:
        """Return the number of logical evaluations the search consumed."""
        return (
            self.greedy_candidate_evals
            + self.tabu_candidate_evals
            + self.escape_candidate_evals
            + self.quench_candidate_evals
        )

    @property
    def total_accepted_moves(self) -> int:
        """Return the number of accepted moves, including those in quenches."""
        return (
            self.greedy_moves
            + self.tabu_moves
            + self.random_kicks
            + self.targeted_quenches
            + self.quench_moves
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize the rewrite's measured statistics in schema version 3."""
        seconds = self._timings.seconds
        return {
            "stats_schema_version": 3,
            "greedy_moves": self.greedy_moves,
            "tabu_moves": self.tabu_moves,
            "random_kicks": self.random_kicks,
            "targeted_quenches": self.targeted_quenches,
            "quench_moves": self.quench_moves,
            "total_accepted_moves": self.total_accepted_moves,
            "greedy_candidate_evals": self.greedy_candidate_evals,
            "tabu_candidate_evals": self.tabu_candidate_evals,
            "escape_candidate_evals": self.escape_candidate_evals,
            "quench_candidate_evals": self.quench_candidate_evals,
            "total_candidate_evals": self.total_candidate_evals,
            "tabu_improvements": self.tabu_improvements,
            "tabu_walks": self.tabu_walks,
            "tabu_solves": self.tabu_solves,
            "solve_phase": self.solve_phase,
            "greedy_time_s": seconds.get(Phase.GREEDY, 0.0),
            "escape_time_s": seconds.get(Phase.TARGETED, 0.0) + seconds.get(Phase.RANDOM_KICK, 0.0),
            "rebuild_time_s": seconds.get(Phase.INITIALIZE, 0.0),
            "tabu_time_s": seconds.get(Phase.TABU, 0.0),
            "phase_events": [asdict(event) for event in self._events],
        }

    def display(self) -> str:
        """Summarize measured work and the solving phase for terminal output."""
        summary = f"moves={self.total_accepted_moves}  evals={self.total_candidate_evals}"
        if self.solve_phase is not None:
            summary += f"  solve={self.solve_phase}"
        return summary
