"""AlignmentBuildOrReplaceResult constructor invariant tests."""

from __future__ import annotations

import pytest

from app.documents.alignment.service import AlignmentBuildOrReplaceResult


@pytest.mark.parametrize(
    ("cache_replaced", "page_count", "expected_has_pages", "expected_bool"),
    [
        (False, 0, False, False),
        (True, 1, True, True),
    ],
)
def test_alignment_build_or_replace_result_accepts_valid_results(
    cache_replaced: bool,
    page_count: int,
    expected_has_pages: bool,
    expected_bool: bool,
) -> None:
    result = AlignmentBuildOrReplaceResult(
        cache_replaced=cache_replaced,
        page_count=page_count,
    )

    assert result.cache_replaced is cache_replaced
    assert result.page_count == page_count
    assert result.has_pages is expected_has_pages
    assert bool(result) is expected_bool


@pytest.mark.parametrize(
    ("cache_replaced", "page_count", "expected_exception", "match"),
    [
        (True, 0, ValueError, "cache_replaced=True requires page_count > 0"),
        (True, -1, ValueError, "page_count must be non-negative"),
        (False, 1, ValueError, "cache_replaced=False requires page_count == 0"),
        (True, 1.0, TypeError, "page_count must be an integer"),
        (True, True, TypeError, "page_count must be an integer"),
    ],
)
def test_alignment_build_or_replace_result_rejects_invalid_results(
    cache_replaced: bool,
    page_count: object,
    expected_exception: type[Exception],
    match: str,
) -> None:
    with pytest.raises(expected_exception, match=match):
        AlignmentBuildOrReplaceResult(
            cache_replaced=cache_replaced,
            page_count=page_count,  # type: ignore[arg-type]
        )
