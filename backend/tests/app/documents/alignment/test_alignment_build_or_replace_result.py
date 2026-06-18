"""AlignmentBuildOrReplaceResult constructor invariant tests."""

from __future__ import annotations

import pytest

from app.documents.alignment.service import AlignmentBuildOrReplaceResult


def test_alignment_build_or_replace_result_accepts_noop_result() -> None:
    result = AlignmentBuildOrReplaceResult(cache_replaced=False, page_count=0)

    assert result.cache_replaced is False
    assert result.page_count == 0
    assert result.has_pages is False
    assert bool(result) is False


def test_alignment_build_or_replace_result_accepts_replaced_result() -> None:
    result = AlignmentBuildOrReplaceResult(cache_replaced=True, page_count=1)

    assert result.cache_replaced is True
    assert result.page_count == 1
    assert result.has_pages is True
    assert bool(result) is True


def test_alignment_build_or_replace_result_rejects_zero_page_replacement() -> None:
    cache_replaced = True
    page_count = 0

    with pytest.raises(ValueError, match="cache_replaced=True requires page_count > 0"):
        AlignmentBuildOrReplaceResult(
            cache_replaced=cache_replaced,
            page_count=page_count,
        )


def test_alignment_build_or_replace_result_rejects_negative_page_count() -> None:
    with pytest.raises(ValueError, match="page_count must be non-negative"):
        AlignmentBuildOrReplaceResult(cache_replaced=True, page_count=-1)


def test_alignment_build_or_replace_result_rejects_noop_with_pages() -> None:
    with pytest.raises(
        ValueError, match="cache_replaced=False requires page_count == 0"
    ):
        AlignmentBuildOrReplaceResult(cache_replaced=False, page_count=1)


@pytest.mark.parametrize("page_count", [1.0, True])
def test_alignment_build_or_replace_result_rejects_non_integer_page_count(
    page_count: object,
) -> None:
    with pytest.raises(TypeError, match="page_count must be an integer"):
        AlignmentBuildOrReplaceResult(cache_replaced=True, page_count=page_count)
