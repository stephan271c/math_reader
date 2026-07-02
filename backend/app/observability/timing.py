"""Canonical observability timing helpers."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter


def duration_ms_since(
    started_at: float,
    *,
    now: Callable[[], float] = perf_counter,
) -> int:
    """Return rounded elapsed milliseconds from a perf_counter-compatible clock."""

    elapsed_ms = (now() - started_at) * 1000
    if elapsed_ms < 0:
        raise ValueError("Impossible negative duration_ms from perf_counter().")
    return round(elapsed_ms)
