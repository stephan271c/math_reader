from __future__ import annotations

import pytest

from app.observability.timing import duration_ms


@pytest.mark.parametrize(("finished_at", "expected"), ((10.0124, 12), (10.0, 0)))
def test_duration_ms_returns_rounded_elapsed_time(
    finished_at: float,
    expected: int,
) -> None:
    assert duration_ms(10.0, finished_at) == expected


def test_duration_ms_rejects_negative_elapsed_time() -> None:
    with pytest.raises(
        ValueError,
        match="Impossible negative duration_ms from perf_counter\\(\\)\\.",
    ):
        duration_ms(10.0, 9.999)
