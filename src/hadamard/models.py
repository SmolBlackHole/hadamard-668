"""Requests, outcomes, and phase observations shared across search methods."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from typing import Self

import numpy as np
import numpy.typing as npt

type SequenceArray = npt.NDArray[np.int8]


def validate_tabu_weights(tenure: float, decay: float, noise: float) -> None:
    """Validate the weights used to rank moves in a Tabu walk."""
    if not isfinite(tenure) or tenure < 0:
        raise ValueError("Tabu tenure must be finite and non-negative")
    if not 0 <= decay <= 1:
        raise ValueError("Tabu decay must be between zero and one")
    if not isfinite(noise) or noise < 0:
        raise ValueError("Tabu noise must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class SolveRequest:
    """Describe one search with a fixed seed and a logical work limit."""

    n: int
    seed: int
    candidate_budget: int

    def __post_init__(self) -> None:
        if self.n <= 0:
            raise ValueError("sequence length must be positive")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.candidate_budget <= 0:
            raise ValueError("candidate budget must be positive")


@dataclass(frozen=True, slots=True)
class SearchConfig:
    """Configure the first-improvement search and its escape moves."""

    tabu_steps: int = 400
    tabu_tenure: float = 5.0
    tabu_decay: float = 0.7
    tabu_noise: float = 0.2
    kick: bool = True
    targeted_escape: bool = True
    escape_quench_budget: int = 10_000_000

    def __post_init__(self) -> None:
        if self.tabu_steps < 0:
            raise ValueError("Tabu steps must be non-negative")
        validate_tabu_weights(self.tabu_tenure, self.tabu_decay, self.tabu_noise)
        if self.escape_quench_budget <= 0:
            raise ValueError("escape quench budget must be positive")


@dataclass(frozen=True, slots=True, eq=False)
class SolveResult:
    """Own an immutable snapshot of the best state and its search work."""

    request: SolveRequest
    sequence_bytes: bytes = field(repr=False)
    _sequence_shape: tuple[int, ...] = field(repr=False)
    energy: int
    candidate_evals: int
    elapsed_seconds: float
    verified: bool

    @classmethod
    def from_sequences(
        cls,
        request: SolveRequest,
        sequences: SequenceArray,
        energy: int,
        candidate_evals: int,
        elapsed_seconds: float,
        verified: bool,
    ) -> Self:
        """Capture the sequences by value so verification travels with their bytes."""
        if sequences.dtype != np.int8:
            raise ValueError("solution sequences must have dtype int8")
        return cls(
            request=request,
            sequence_bytes=sequences.tobytes(),
            _sequence_shape=sequences.shape,
            energy=energy,
            candidate_evals=candidate_evals,
            elapsed_seconds=elapsed_seconds,
            verified=verified,
        )

    @property
    def sequences(self) -> SequenceArray:
        """Return a read-only NumPy view of the captured bytes."""
        return np.frombuffer(self.sequence_bytes, dtype=np.int8).reshape(self._sequence_shape)

    @property
    def solved(self) -> bool:
        """Return whether the best candidate passed independent verification."""
        return self.energy == 0 and self.verified


class Phase(StrEnum):
    """Identify the completed search work in an observation."""

    INITIALIZE = "initialize"
    GREEDY = "greedy"
    TABU = "tabu"
    TARGETED = "targeted"
    RANDOM_KICK = "random_kick"


@dataclass(frozen=True, slots=True)
class PhaseEvent:
    """Report working-state energy around a phase and the best known energy."""

    phase: Phase
    energy_before: int
    energy_after: int
    best_energy: int
    evaluations: int
    accepted_moves: int
    elapsed_seconds: float
    proposals: int = 0


type PhaseObserver = Callable[[PhaseEvent], None]
