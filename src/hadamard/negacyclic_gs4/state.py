"""Input contract for the binary negacyclic GS4 representation."""

import numpy as np

from ..models import SequenceArray


def validate_sequences(sequences: SequenceArray) -> None:
    """Require four int8 rows of positive length containing only signs."""
    if sequences.ndim != 2 or sequences.shape[0] != 4 or sequences.shape[1] == 0:
        raise ValueError("GS4 state must have shape (4, n) with positive n")
    if sequences.dtype != np.int8:
        raise ValueError("GS4 state must have dtype int8")
    if not np.all(np.abs(sequences) == 1):
        raise ValueError("GS4 state must contain only -1 and 1")
