from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from app.rag.models import DocumentChunk, DocumentChunkContractError
from app.rag.retrieval_results import (
    RAGChunkContractError,
    required_search_text_for_retrieval,
    retrieval_result_from_persisted_chunk,
)
from app.region_geometry import AppLineRegion, AppPdfRegion
from doc_processing.retrieval.search_normalization import normalize_search_text


def test_retrieval_result_from_chunk_returns_explicit_citation_fields() -> None:
    document_id = uuid4()
    chunk = _chunk(
        document_id,
        "chunk-cited",
        [1.0, 0.0],
        markdown_start_offset=10,
        markdown_end_offset=40,
        markdown_start_line=3,
        markdown_end_line=5,
        page_indices_json=[1],
        pdf_regions_json=[
            {
                "page_index": 1,
                "page_number": 2,
                "bbox_2d": [1, 2, 3, 4],
                "x0": 1,
                "y0": 2,
                "x1": 3,
                "y1": 4,
                "source": "ocr_block",
            }
        ],
        line_regions_json=[
            {
                "page_index": 1,
                "page_number": 2,
                "bbox_2d": [5, 6, 7, 8],
                "x0": 5,
                "y0": 6,
                "x1": 7,
                "y1": 8,
                "source": "alignment",
            }
        ],
        statement_indices_json=[7],
        math_spans_json=["inline_math"],
    )

    result = retrieval_result_from_persisted_chunk(chunk, score=1.0)

    assert result.markdown_start_offset == 10
    assert result.markdown_end_offset == 40
    assert result.markdown_start_line == 3
    assert result.markdown_end_line == 5
    assert result.page_indices == [1]
    assert result.pdf_regions == [
        AppPdfRegion(page_index=1, bbox_2d=(1.0, 2.0, 3.0, 4.0))
    ]
    assert result.line_regions == [
        AppLineRegion(page_index=1, bbox_2d=(5.0, 6.0, 7.0, 8.0))
    ]
    assert result.statement_indices == [7]
    assert result.math_spans == ["inline_math"]


@pytest.mark.parametrize(
    ("field_name", "value", "message_fragment"),
    (
        ("statement_indices_json", ["7"], "strict integer"),
        ("pdf_regions_json", {"bad": 1}, "region geometry contract"),
        (
            "line_regions_json",
            [{"page_index": 0, "line_index": 1}],
            "region geometry contract",
        ),
        ("page_indices_json", {"bad": 1}, "list or None"),
        ("page_indices_json", [True], "strict integer"),
        ("math_spans_json", ["ok", 123], "must be a string"),
    ),
)
def test_retrieval_result_from_chunk_raises_for_malformed_persisted_payloads(
    field_name: str,
    value: object,
    message_fragment: str,
) -> None:
    document_id = uuid4()
    chunk_id = f"chunk-bad-{field_name}"
    chunk = _chunk(
        document_id,
        chunk_id,
        [1.0, 0.0],
        **{field_name: value},
    )

    with pytest.raises(RAGChunkContractError) as exc_info:
        retrieval_result_from_persisted_chunk(chunk, score=1.0)

    message = str(exc_info.value)
    assert field_name in message
    assert chunk_id in message
    assert message_fragment in message


@pytest.mark.parametrize("search_text", ["", " \n\t"])
def test_required_search_text_rejects_blank_persisted_search_text(
    search_text: str,
) -> None:
    chunk_id = "chunk-blank-search-text"
    chunk = _chunk(
        uuid4(),
        chunk_id,
        [1.0, 0.0],
        text="Fallback retrieval must not rebuild this rescue token.",
        search_text=search_text,
    )

    with pytest.raises(RAGChunkContractError) as exc_info:
        required_search_text_for_retrieval(chunk)

    message = str(exc_info.value)
    assert "search_text" in message
    assert chunk_id in message


@pytest.mark.parametrize("search_text", ["", " \n\t"])
def test_retrieval_result_from_chunk_rejects_blank_persisted_search_text(
    search_text: str,
) -> None:
    chunk_id = "chunk-blank-persisted-search-text"
    chunk = _chunk(
        uuid4(),
        chunk_id,
        [1.0, 0.0],
        text="PostgreSQL retrieval must not return this invalid chunk.",
        search_text=search_text,
    )

    with pytest.raises(RAGChunkContractError) as exc_info:
        retrieval_result_from_persisted_chunk(chunk, score=1.0)

    message = str(exc_info.value)
    assert "search_text" in message
    assert chunk_id in message


@pytest.mark.parametrize(
    ("field_kwargs", "message_fragment"),
    [
        (
            {"markdown_start_offset": 40, "markdown_end_offset": 10},
            "markdown_start_offset/markdown_end_offset",
        ),
        (
            {"markdown_start_line": 5, "markdown_end_line": 3},
            "markdown_start_line/markdown_end_line",
        ),
        (
            {"page_start_index": 4, "page_end_index": 2},
            "page_start_index/page_end_index",
        ),
        ({"markdown_start_offset": True}, "markdown_start_offset"),
        ({"markdown_end_offset": "10"}, "markdown_end_offset"),
        ({"markdown_start_line": 0}, "markdown_start_line"),
        ({"page_end_index": 2.0}, "page_end_index"),
    ],
)
def test_retrieval_result_from_chunk_rejects_invalid_persisted_spans(
    field_kwargs: dict[str, object],
    message_fragment: str,
) -> None:
    document_id = uuid4()
    chunk_id = "chunk-bad-span"
    chunk = _chunk(
        document_id,
        chunk_id,
        [1.0, 0.0],
        **field_kwargs,
    )

    with pytest.raises(RAGChunkContractError) as exc_info:
        retrieval_result_from_persisted_chunk(chunk, score=1.0)

    message = str(exc_info.value)
    assert message_fragment in message
    assert chunk_id in message


def test_retrieval_result_from_chunk_rejects_non_uuid_document_id() -> None:
    chunk_id = "chunk-bad-document-id"
    chunk = _chunk(
        uuid4(),
        chunk_id,
        [1.0, 0.0],
    )
    chunk.document_id = "not-a-uuid"

    with pytest.raises(DocumentChunkContractError) as exc_info:
        retrieval_result_from_persisted_chunk(chunk, score=1.0)

    message = str(exc_info.value)
    assert "document_id" in message
    assert chunk_id in message
    assert "str" in message


def _chunk(
    document_id: UUID,
    chunk_id: str,
    embedding: list[float],
    *,
    text: str | None = None,
    **kwargs,
) -> DocumentChunk:
    chunk_text = text or f"Text for {chunk_id}."
    kwargs.setdefault("search_text", normalize_search_text(chunk_text))
    kwargs.setdefault("pdf_regions_json", [])
    kwargs.setdefault("line_regions_json", [])
    return DocumentChunk(
        document_id=document_id,
        chunk_id=chunk_id,
        text=chunk_text,
        embedding=embedding,
        **kwargs,
    )
