"""Verify that the rewrite preserves GS4 math and persisted identities."""

from dataclasses import asdict
from re import escape

import numpy as np
import pytest

from hadamard.negacyclic_gs4.construction import build_gs4, paley_ng_sequences
from hadamard.negacyclic_gs4.identity import identify_state
from hadamard.negacyclic_gs4.starts import StartKind, initial_sequences
from hadamard.negacyclic_gs4.verification import InvalidMatrix, independent_audit, verify_candidate
from src.builder import build_gs4 as legacy_build_gs4
from src.canonical import identify_state as legacy_identify_state
from src.constructions import paley_ng_sequences as legacy_paley_ng_sequences
from src.generator import start_construction
from src.verify import InvalidMatrix as LegacyInvalidMatrix
from src.verify import verify_candidate as legacy_verify_candidate


@pytest.mark.parametrize("kind", list(StartKind))
@pytest.mark.parametrize("n", [1, 30])
def test_starts_preserve_sequences_and_rng_state(kind: StartKind, n: int) -> None:
    rng = np.random.default_rng(42)
    legacy_rng = np.random.default_rng(42)

    sequences = initial_sequences(kind, n, rng)

    assert sequences.dtype == np.int8
    np.testing.assert_array_equal(sequences, start_construction(kind.value).build(n, legacy_rng))
    np.testing.assert_array_equal(rng.integers(100, size=8), legacy_rng.integers(100, size=8))


@pytest.mark.parametrize("n", [2, 4, 52])
def test_paley_sequences_and_assembled_matrix_match_reference(n: int) -> None:
    sequences = paley_ng_sequences(n)

    np.testing.assert_array_equal(sequences, legacy_paley_ng_sequences(n))
    np.testing.assert_array_equal(build_gs4(sequences), legacy_build_gs4(sequences))
    verify_candidate(sequences)


@pytest.mark.parametrize("n", [0, 3, 14])
def test_paley_rejects_unsupported_lengths(n: int) -> None:
    with pytest.raises(ValueError, match="Paley-NG requires even n with prime p=2n-1"):
        paley_ng_sequences(n)


def test_verification_reports_the_same_residual_for_a_damaged_candidate() -> None:
    sequences = paley_ng_sequences(4)
    sequences[0, 2] *= -1

    with pytest.raises(LegacyInvalidMatrix) as reference:
        legacy_verify_candidate(sequences)
    with pytest.raises(InvalidMatrix, match=f"^{escape(str(reference.value))}$"):
        verify_candidate(sequences)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([], "matrix must not be empty"),
        ([[0]], "row 1 contains a value other than -1 or 1"),
        ([[1, 1]], "row 1 has incorrect squared length"),
        ([[1, 1], [1, 1]], "independent audit failed for rows 1 and 2: dot product is 2"),
    ],
)
def test_independent_audit_rejects_invalid_matrices(rows: list[list[int]], message: str) -> None:
    with pytest.raises(InvalidMatrix, match=f"^{escape(message)}$"):
        independent_audit(rows)


def test_candidate_rejects_empty_sequences() -> None:
    with pytest.raises(InvalidMatrix, match="n > 0"):
        verify_candidate(np.empty((4, 0), dtype=np.int8))


@pytest.mark.parametrize("n", [1, 7, 8, 9, 167])
def test_database_identities_match_reference_across_byte_boundaries(n: int) -> None:
    sequences = initial_sequences(StartKind.RANDOM, n, np.random.default_rng(123))[:, ::-1]

    assert asdict(identify_state(sequences)) == asdict(legacy_identify_state(sequences))
