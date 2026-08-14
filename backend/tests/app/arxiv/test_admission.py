from __future__ import annotations

from datetime import UTC, datetime
from email.utils import format_datetime

import pytest

from app.arxiv.admission import retry_after_seconds


def test_retry_after_parses_delta_seconds() -> None:
    assert retry_after_seconds({"Retry-After": "7"}) == 7


def test_retry_after_parses_http_date() -> None:
    retry_at = datetime(2026, 8, 14, 12, 0, 10, tzinfo=UTC)

    assert (
        retry_after_seconds(
            {"retry-after": format_datetime(retry_at, usegmt=True)},
            wall_clock=lambda: retry_at.timestamp() - 10,
        )
        == 10
    )


@pytest.mark.parametrize("value", ("nan", "inf", "-inf", "1e309"))
def test_retry_after_rejects_non_finite_delta_seconds(value: str) -> None:
    assert retry_after_seconds({"Retry-After": value}) is None
