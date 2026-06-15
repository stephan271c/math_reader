from __future__ import annotations

import pytest

from app.observability.timing import duration_ms_since


@pytest.mark.parametrize(("now", "expected"), ((10.0124, 12), (10.0, 0)))
def test_duration_ms_since_returns_rounded_elapsed_time(
    now: float,
    expected: int,
) -> None:
    assert duration_ms_since(10.0, now=lambda: now) == expected


def test_duration_ms_since_rejects_negative_elapsed_time() -> None:
    with pytest.raises(
        ValueError,
        match="Impossible negative duration_ms from perf_counter\\(\\)\\.",
    ):
        duration_ms_since(10.0, now=lambda: 9.999)
