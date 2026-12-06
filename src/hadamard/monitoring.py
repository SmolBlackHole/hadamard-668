"""Optional collectors for search observations."""

from __future__ import annotations

from dataclasses import dataclass, field

from .models import Phase, PhaseEvent


@dataclass(slots=True)
class PhaseTimings:
    """Accumulate elapsed seconds by phase across a run."""

    seconds: dict[Phase, float] = field(default_factory=dict[Phase, float])

    def record(self, event: PhaseEvent) -> None:
        """Add the measured time of a completed phase."""
        self.seconds[event.phase] = self.seconds.get(event.phase, 0.0) + event.elapsed_seconds
