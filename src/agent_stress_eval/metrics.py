"""Latency percentiles.

Uses the same linear interpolation as ``numpy.percentile(..., method='linear')``:
the rank is ``(n - 1) * (p / 100)`` and the value is interpolated between the
surrounding samples. One sample returns that sample. An empty series returns 0.
"""

from __future__ import annotations

import math


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * (p / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[low])
    weight = rank - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)
