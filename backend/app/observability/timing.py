"""Canonical observability timing helpers."""

from __future__ import annotations


def duration_ms(started_at: float, finished_at: float) -> int:
    """Return rounded elapsed milliseconds between two monotonic readings."""

    elapsed_ms = (finished_at - started_at) * 1000
    if elapsed_ms < 0:
        raise ValueError("Impossible negative duration_ms from perf_counter().")
    return round(elapsed_ms)
