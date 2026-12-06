"""Choose four-sequence flips that target the nonzero residual lags."""

from __future__ import annotations

from itertools import product, zip_longest

import numpy as np
import numpy.typing as npt

from ..models import SequenceArray

_MAX_COLUMNS_PER_ROW = 5
_MAX_STARTS = _MAX_COLUMNS_PER_ROW**4
FlipColumns = tuple[int, int, int, int]


def targeted_columns(
    deltas: SequenceArray, residual: npt.NDArray[np.int32], n: int
) -> list[FlipColumns]:
    """Choose four-bit starts from ternary deltas that cancel a nonzero lag."""
    per_lag: list[list[FlipColumns]] = []
    for lag in np.flatnonzero(np.abs(residual) == 1):
        target = -int(residual[lag])
        columns: list[list[int]] = []
        for row in range(4):
            matches = np.flatnonzero(deltas[row * n : (row + 1) * n, lag] == target)
            columns.append([int(column) for column in matches[:_MAX_COLUMNS_PER_ROW]])
        if all(columns):
            per_lag.append([(a, b, c, d) for a, b, c, d in product(*columns)])
    if not per_lag:
        return []

    quota, extra = divmod(_MAX_STARTS, len(per_lag))
    selected: dict[FlipColumns, None] = {}
    for index, candidates in enumerate(per_lag):
        take = min(len(candidates), quota + (index < extra))
        if take == 1:
            selected[candidates[len(candidates) // 2]] = None
        elif take > 1:
            for step in range(take):
                rank = step * (len(candidates) - 1) // (take - 1)
                selected[candidates[rank]] = None

    if len(selected) < _MAX_STARTS:
        for group in zip_longest(*per_lag):
            for candidate in group:
                if candidate is not None:
                    selected[candidate] = None
                    if len(selected) == _MAX_STARTS:
                        return list(selected)
    return list(selected)
