"""Exercise GS4 math and persisted identities independently of the search."""

from hashlib import sha256
from re import escape

import numpy as np
import pytest

from hadamard.negacyclic_gs4 import verification
from hadamard.negacyclic_gs4.construction import build_gs4, paley_ng_sequences
from hadamard.negacyclic_gs4.identity import _row_orbit, identify_state
from hadamard.negacyclic_gs4.starts import StartKind, initial_sequences
from hadamard.negacyclic_gs4.verification import (
    InvalidMatrix,
    _independent_residuals,
    exact_energy,
    independent_audit,
    verify_candidate,
)


@pytest.mark.parametrize("kind", list(StartKind))
@pytest.mark.parametrize("n", [1, 30])
def test_starts_are_seeded_binary_sequences(kind: StartKind, n: int) -> None:
    sequences = initial_sequences(kind, n, np.random.default_rng(42))
    repeated = initial_sequences(kind, n, np.random.default_rng(42))

    assert sequences.dtype == np.int8 and sequences.shape == (4, n)
    assert np.all(np.abs(sequences) == 1)
    np.testing.assert_array_equal(sequences, repeated)
    if kind is StartKind.CYCLIC:
        rotations = {np.roll(sequences[0], shift).tobytes() for shift in range(n)}
        assert all(row.tobytes() in rotations for row in sequences)


@pytest.mark.parametrize("n", [2, 4, 52])
def test_paley_candidate_passes_full_verification(n: int) -> None:
    sequences = paley_ng_sequences(n)

    assert sequences.shape == (4, n)
    np.testing.assert_array_equal(sequences[:2], sequences[2:])
    verify_candidate(sequences)


@pytest.mark.parametrize("n", [0, 3, 14])
def test_paley_rejects_unsupported_lengths(n: int) -> None:
    with pytest.raises(ValueError, match="Paley-NG requires even n with prime p=2n-1"):
        paley_ng_sequences(n)


def test_verification_reports_the_residual_for_a_damaged_candidate() -> None:
    sequences = paley_ng_sequences(4)
    sequences[0, 2] *= -1

    with pytest.raises(InvalidMatrix, match=r"^negaperiodic residual at lag 1 is 4$"):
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


@pytest.mark.parametrize(
    ("array_input", "force_scalar"), [(False, False), (True, False), (True, True)]
)
def test_independent_audit_preserves_high_bits_and_signed_dot_products(
    array_input: bool, force_scalar: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if force_scalar:
        monkeypatch.setattr(verification, "_BIT_COUNT", None)
    order = 128
    rows = [[(-1) ** (row & column).bit_count() for column in range(order)] for row in range(order)]
    independent_audit(np.asarray(rows, dtype=np.int8) if array_input else rows)

    rows[-1][0] = -1
    dot = sum(a * b for a, b in zip(rows[0], rows[-1]))
    message = f"independent audit failed for rows 1 and {order}: dot product is {dot}"
    with pytest.raises(InvalidMatrix, match=f"^{escape(message)}$"):
        independent_audit(np.asarray(rows, dtype=np.int8) if array_input else rows)


def test_array_audit_checks_shape_and_alphabet() -> None:
    with pytest.raises(InvalidMatrix, match="matrix must be square"):
        independent_audit(np.ones((2, 3), dtype=np.int8))
    with pytest.raises(InvalidMatrix, match="row 2 contains a value other than -1 or 1"):
        independent_audit(np.array([[1, 1], [1, 0]], dtype=np.int8))


@pytest.mark.parametrize("n", [1, 8, 9, 64, 65, 167])
def test_packed_residuals_match_scalar_lags_on_reversed_rows(n: int) -> None:
    sequences = initial_sequences(StartKind.RANDOM, n, np.random.default_rng(42))[:, ::-1]
    values = sequences.astype(np.int64)
    expected: list[int] = []
    for lag in range(1, n):
        shifted = np.roll(values, -lag, axis=1)
        shifted[:, -lag:] *= -1
        expected.append(int(np.sum(values * shifted)))
    assert list(_independent_residuals(sequences)) == expected[: (n - 1) // 2]
    assert exact_energy(sequences) == 2 * n * sum(residual**2 for residual in expected)


def test_candidate_and_builder_reject_empty_sequences() -> None:
    empty = np.empty((4, 0), dtype=np.int8)
    with pytest.raises(InvalidMatrix, match="positive n"):
        verify_candidate(empty)
    with pytest.raises(ValueError, match="positive n"):
        build_gs4(empty)


def test_row_orbit_period_matches_full_enumeration() -> None:
    for n in range(1, 9):
        for value in range(1 << n):
            word = f"{value:0{n}b}"
            expected: set[int] = set()
            for start in (word, word[::-1]):
                current = start
                for _ in range(2 * n):
                    expected.add(int(current, 2))
                    current = current[1:] + ("0" if current[0] == "1" else "1")
            assert _row_orbit(value, n) == (min(expected), len(expected))


@pytest.mark.parametrize("n", [1, 7, 8, 9, 167])
def test_database_identities_are_stable_across_byte_boundaries(n: int) -> None:
    sequences = initial_sequences(StartKind.RANDOM, n, np.random.default_rng(123))[:, ::-1]
    changed = sequences[::-1].copy()
    changed[0] = np.roll(changed[0], 1)
    changed[0, 0] *= -1

    original = identify_state(sequences)
    transformed = identify_state(changed)

    assert original.validation_hash == sha256(sequences.tobytes()).hexdigest()
    assert transformed.validation_hash != original.validation_hash
    assert transformed.orbit_hash == original.orbit_hash
    assert transformed.canonical_b64 == original.canonical_b64
