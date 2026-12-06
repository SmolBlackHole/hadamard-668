"""Versioned structural features for verified GS4 solutions."""

from __future__ import annotations

import json
from base64 import b64encode
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import TypedDict

import numpy as np

from .models import SequenceArray
from .negacyclic_gs4.construction import paley_ng_sequences, supports_paley_ng
from .negacyclic_gs4.identity import identify_state, quick_orbit_size
from .negacyclic_gs4.tracker import NegacyclicTracker
from .negacyclic_gs4.verification import exact_energy
from .storage import load_valid_solutions

FEATURE_VERSION = "gs4-solution-features-v1"


class SolutionFeatures(TypedDict):
    """The stored feature fields for a verified sequence tuple."""

    sequence_sums_abs: list[int]
    single_naf_signatures: list[list[int]]
    pair_separator_norms_full: list[int]
    min_pair_separator_norm_full: int
    has_complementary_pairing: bool
    dual_q: int
    strong_split: bool
    basis_minus: int
    basis_plus: int
    basis_transitions_cyclic: int
    symbol_histogram: list[int]
    neighbor_q_min: int
    neighbor_q_histogram: dict[str, int]
    quick_orbit_size: int
    quick_orbit_stabilizer: int
    paley_orbit: bool


class CatalogEntry(TypedDict):
    """Verified state, first run if known, and derived features."""

    id: int
    strategy: str | None
    n: int
    seed: int | None
    validation_hash: str
    orbit_hash: str
    seqs_b64: str
    features: SolutionFeatures


class CatalogSummary(TypedDict):
    """Aggregate catalog counts for one sequence length."""

    solutions: int
    quick_orbits: int
    strong_split: int
    complementary_pairing: int
    paley_orbit: int
    basis_minus_min_median_max: list[float]


class SolutionCatalog(TypedDict):
    """The versioned JSON snapshot exported from SQLite."""

    feature_version: str
    database: str
    valid_solutions: int
    quick_orbits: int
    by_n: dict[str, CatalogSummary]
    solutions: list[CatalogEntry]


def _naf(sequence: SequenceArray) -> list[int]:
    values = sequence.astype(np.int64)
    return [
        int(values[:-lag] @ values[lag:]) - int(values[-lag:] @ values[:lag])
        for lag in range(1, sequence.size)
    ]


@cache
def _paley_orbit(n: int) -> str | None:
    return identify_state(paley_ng_sequences(n)).orbit_hash if supports_paley_ng(n) else None


def solution_features(sequences: SequenceArray) -> SolutionFeatures:
    """Compute structural features for a tuple already verified as a solution."""
    return _solution_features(sequences, identify_state(sequences).orbit_hash)


def _solution_features(sequences: SequenceArray, orbit_hash: str) -> SolutionFeatures:
    tracker = NegacyclicTracker(sequences)
    n = sequences.shape[1]
    nafs = [_naf(row) for row in sequences]
    pair_norms = sorted(
        sum((left + right) ** 2 for left, right in zip(nafs[0], row)) for row in nafs[1:]
    )
    beta = np.prod(sequences, axis=0, dtype=np.int8)
    dual_energy = exact_energy(beta * sequences)
    neighbor_scores = tracker.flip_batch(0, sequences.size) // (64 * n)
    q_counts = Counter(map(int, neighbor_scores))
    symbols = np.sum(
        (sequences > 0).astype(np.int8) * (1 << np.arange(4, dtype=np.int8))[:, None], axis=0
    )
    orbit_size = quick_orbit_size(sequences)
    return {
        "sequence_sums_abs": sorted(abs(int(row.sum())) for row in sequences),
        "single_naf_signatures": sorted(nafs),
        "pair_separator_norms_full": pair_norms,
        "min_pair_separator_norm_full": pair_norms[0],
        "has_complementary_pairing": pair_norms[0] == 0,
        "dual_q": dual_energy // (64 * n),
        "strong_split": dual_energy == 0,
        "basis_minus": int(np.count_nonzero(beta < 0)),
        "basis_plus": int(np.count_nonzero(beta > 0)),
        "basis_transitions_cyclic": int(np.count_nonzero(beta != np.roll(beta, 1))),
        "symbol_histogram": list(map(int, np.bincount(symbols, minlength=16))),
        "neighbor_q_min": min(q_counts),
        "neighbor_q_histogram": {str(q): count for q, count in sorted(q_counts.items())},
        "quick_orbit_size": orbit_size,
        "quick_orbit_stabilizer": 24 * (4 * n) ** 4 // orbit_size,
        "paley_orbit": orbit_hash == _paley_orbit(n),
    }


def _summarize(entries: list[CatalogEntry]) -> CatalogSummary:
    basis_minus = [entry["features"]["basis_minus"] for entry in entries]
    return {
        "solutions": len(entries),
        "quick_orbits": len({entry["orbit_hash"] for entry in entries}),
        "strong_split": sum(entry["features"]["strong_split"] for entry in entries),
        "complementary_pairing": sum(
            entry["features"]["has_complementary_pairing"] for entry in entries
        ),
        "paley_orbit": sum(entry["features"]["paley_orbit"] for entry in entries),
        "basis_minus_min_median_max": [min(basis_minus), median(basis_minus), max(basis_minus)],
    }


def analyze_solution_database(db_path: Path, output: Path) -> SolutionCatalog:
    """Export features for verified states without writing to the database.

    Raises:
        FileNotFoundError: If the input database is missing.
        ValueError: If the catalog path would replace the input database.
    """
    if output.resolve() == db_path.resolve():
        raise ValueError("catalog output must differ from the database path")

    entries: list[CatalogEntry] = []
    by_length: dict[int, list[CatalogEntry]] = defaultdict(list)
    for record in load_valid_solutions(db_path):
        sequences = np.frombuffer(record.sequence_bytes, dtype=np.int8).reshape(4, record.n)
        orbit_hash = identify_state(sequences).orbit_hash
        entry: CatalogEntry = {
            "id": record.id,
            "strategy": record.strategy,
            "n": record.n,
            "seed": record.seed,
            "validation_hash": record.exact_hash,
            "orbit_hash": orbit_hash,
            "seqs_b64": b64encode(record.sequence_bytes).decode("ascii"),
            "features": _solution_features(sequences, orbit_hash),
        }
        entries.append(entry)
        by_length[entry["n"]].append(entry)

    payload: SolutionCatalog = {
        "feature_version": FEATURE_VERSION,
        "database": str(db_path),
        "valid_solutions": len(entries),
        "quick_orbits": len({entry["orbit_hash"] for entry in entries}),
        "by_n": {str(n): _summarize(group) for n, group in by_length.items()},
        "solutions": entries,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".catalog-") as directory:
        temporary = Path(directory) / output.name
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(output)
    return payload
