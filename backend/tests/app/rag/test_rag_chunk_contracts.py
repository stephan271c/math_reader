from __future__ import annotations

import pytest

from app.rag.chunk_contracts import (
    RAGChunkContractError,
    RagChunkLocationSpans,
    validate_chunk_location_spans,
)


def test_validate_chunk_location_spans_returns_canonical_contract() -> None:
    spans = validate_chunk_location_spans(
        chunk_id="chunk_001",
        owner="RagChunkDraft",
        markdown_start_offset=0,
        markdown_end_offset=10,
        markdown_start_line=1,
        markdown_end_line=2,
        page_start_index=0,
        page_end_index=0,
    )

    assert spans == RagChunkLocationSpans(
        markdown_start_offset=0,
        markdown_end_offset=10,
        markdown_start_line=1,
        markdown_end_line=2,
        page_start_index=0,
        page_end_index=0,
    )


@pytest.mark.parametrize(
    ("field_kwargs", "message_fragment"),
    [
        (
            {"markdown_start_offset": 10, "markdown_end_offset": 10},
            "markdown_start_offset/markdown_end_offset",
        ),
        (
            {"markdown_start_line": 3, "markdown_end_line": 2},
            "markdown_start_line/markdown_end_line",
        ),
        (
            {"page_start_index": 2, "page_end_index": 1},
            "page_start_index/page_end_index",
        ),
        ({"markdown_start_offset": True}, "markdown_start_offset"),
        ({"markdown_start_line": 0}, "markdown_start_line"),
        ({"page_end_index": 1.0}, "page_end_index"),
    ],
)
def test_validate_chunk_location_spans_rejects_invalid_contract(
    field_kwargs: dict[str, object],
    message_fragment: str,
) -> None:
    values = {
        "markdown_start_offset": 0,
        "markdown_end_offset": 10,
        "markdown_start_line": 1,
        "markdown_end_line": 2,
        "page_start_index": 0,
        "page_end_index": 0,
        **field_kwargs,
    }

    with pytest.raises(RAGChunkContractError) as exc_info:
        validate_chunk_location_spans(
            chunk_id="chunk_bad",
            owner="DocumentChunk",
            **values,
        )

    message = str(exc_info.value)
    assert message_fragment in message
    assert "chunk_bad" in message
