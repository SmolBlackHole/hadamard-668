"""Exact Paley construction and negacyclic Goethals-Seidel matrix assembly."""

from functools import lru_cache
from math import isqrt

import numpy as np
import numpy.typing as npt

from ..models import SequenceArray

FieldElement = tuple[int, int]


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % divisor for divisor in range(3, isqrt(value) + 1, 2))


def _prime_factors(value: int) -> list[int]:
    factors: list[int] = []
    divisor = 2
    while divisor * divisor <= value:
        if value % divisor == 0:
            factors.append(divisor)
            while value % divisor == 0:
                value //= divisor
        divisor += 1 if divisor == 2 else 2
    if value > 1:
        factors.append(value)
    return factors


def supports_paley_ng(n: int) -> bool:
    """Return whether the prime-field Paley/Ito construction applies."""
    return n > 0 and n % 2 == 0 and _is_prime(2 * n - 1)


def paley_ng_sequences(n: int) -> SequenceArray:
    """Construct the Paley/Ito tuple (a, b, a, b) for even n with prime 2n-1."""
    if not supports_paley_ng(n):
        raise ValueError("Paley-NG requires even n with prime p=2n-1")

    prime = 2 * n - 1
    field_order = prime * prime
    factors = _prime_factors(field_order - 1)

    def multiply(left: FieldElement, right: FieldElement, c: int) -> FieldElement:
        a, b = left
        d, e = right
        return (
            (a * d - c * b * e) % prime,
            (a * e + b * d - b * e) % prime,
        )

    def power(base: FieldElement, exponent: int, c: int) -> FieldElement:
        result = (1, 0)
        while exponent:
            if exponent & 1:
                result = multiply(result, base, c)
            base = multiply(base, base, c)
            exponent >>= 1
        return result

    generator: FieldElement | None = None
    coefficient = 0
    for c in range(prime):
        discriminant = (1 - 4 * c) % prime
        if pow(discriminant, (prime - 1) // 2, prime) != prime - 1:
            continue
        candidate = (0, 1)
        if all(power(candidate, (field_order - 1) // factor, c) != (1, 0) for factor in factors):
            generator = candidate
            coefficient = c
            break
    if generator is None:
        raise RuntimeError(f"could not find a primitive GF({prime}^2) generator")

    residues = {value * value % prime for value in range(1, prime)}
    alpha = power(generator, n, coefficient)
    w = power(generator, n - 1, coefficient)

    def sign(exponent: int) -> np.int8:
        z = power(w, exponent, coefficient)
        trace_value, trace_x = multiply(alpha, z, coefficient)
        return np.int8(1 if (2 * trace_value - trace_x) % prime in residues else -1)

    a = np.fromiter((sign(2 * i) for i in range(n)), dtype=np.int8, count=n)
    b = np.fromiter((sign(2 * i + 1) for i in range(n)), dtype=np.int8, count=n)
    return np.stack((a, b, a, b))


@lru_cache(maxsize=8)
def _negacirculant_layout(n: int) -> tuple[npt.NDArray[np.int64], SequenceArray]:
    positions = np.arange(n, dtype=np.int64)
    offsets = positions[None, :] - positions[:, None]
    return offsets % n, np.where(offsets >= 0, np.int8(1), np.int8(-1))


def build_gs4(sequences: SequenceArray) -> SequenceArray:
    """Assemble a 4n-by-4n Goethals-Seidel matrix from four negacyclic rows."""
    if sequences.ndim != 2 or sequences.shape[0] != 4:
        raise ValueError("GS4 requires an array with shape (4, n)")

    columns, signs = _negacirculant_layout(sequences.shape[1])
    a, b, c, d = (signs * sequence[columns] for sequence in sequences)
    br, cr, dr = b[:, ::-1], c[:, ::-1], d[:, ::-1]
    btr, ctr, dtr = b.T[:, ::-1], c.T[:, ::-1], d.T[:, ::-1]
    return np.block(
        [
            [a, br, cr, dr],
            [-br, a, -dtr, ctr],
            [-cr, dtr, a, -btr],
            [-dr, -ctr, btr, a],
        ]
    )
