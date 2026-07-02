"""Translate persisted RAG chunks into retrieval response read models.

This module validates the database JSON payloads before exposing them to API
callers so malformed stored chunk/citation data fails at the retrieval boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from app.rag.chunk_contracts import (
    RAGChunkContractError,
    require_non_blank_search_text,
    validate_chunk_location_spans,
)
from app.rag.models import DocumentChunk
from app.documents.regions import (
    AppLineRegion,
    AppPdfRegion,
    RegionGeometryContractError,
    normalize_line_regions_for_app,
    normalize_pdf_regions_for_app,
)


@dataclass(slots=True)
class RetrievalResult:
    """Response-only retrieval hit with validated citation and region metadata."""

    document_id: UUID
    chunk_id: str
    score: float
    text: str
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None
    page_indices: list[int]
    pdf_regions: list[AppPdfRegion]
    line_regions: list[AppLineRegion]
    statement_indices: list[int]
    math_spans: list[str]


def required_search_text_for_retrieval(chunk: DocumentChunk) -> str:
    """Return the non-blank search text required by ranking implementations."""

    return require_non_blank_search_text(
        chunk.search_text,
        chunk_id=chunk.chunk_id,
        owner="DocumentChunk",
    )


def validate_persisted_chunk_contract(chunk: DocumentChunk) -> str:
    """Validate stored fields that retrieval ranking and citation output require."""

    search_text = required_search_text_for_retrieval(chunk)
    validate_chunk_location_spans(
        chunk_id=chunk.chunk_id,
        owner="DocumentChunk",
        markdown_start_offset=chunk.markdown_start_offset,
        markdown_end_offset=chunk.markdown_end_offset,
        markdown_start_line=chunk.markdown_start_line,
        markdown_end_line=chunk.markdown_end_line,
        page_start_index=chunk.page_start_index,
        page_end_index=chunk.page_end_index,
    )
    return search_text


def retrieval_result_from_persisted_chunk(
    chunk: DocumentChunk,
    *,
    score: float,
) -> RetrievalResult:
    """Build a retrieval result after validating the persisted chunk contract."""

    validate_persisted_chunk_contract(chunk)
    return RetrievalResult(
        document_id=chunk.document_uuid,
        chunk_id=chunk.chunk_id,
        score=score,
        text=chunk.text,
        markdown_start_offset=chunk.markdown_start_offset,
        markdown_end_offset=chunk.markdown_end_offset,
        markdown_start_line=chunk.markdown_start_line,
        markdown_end_line=chunk.markdown_end_line,
        page_indices=_list_of_ints(
            chunk.page_indices_json,
            field_name="page_indices_json",
            chunk=chunk,
        ),
        pdf_regions=_pdf_regions_for_chunk(
            chunk.pdf_regions_json,
            field_name="pdf_regions_json",
            chunk=chunk,
        ),
        line_regions=_line_regions_for_chunk(
            chunk.line_regions_json,
            field_name="line_regions_json",
            chunk=chunk,
        ),
        statement_indices=_list_of_ints(
            chunk.statement_indices_json,
            field_name="statement_indices_json",
            chunk=chunk,
        ),
        math_spans=_list_of_strings(
            chunk.math_spans_json,
            field_name="math_spans_json",
            chunk=chunk,
        ),
    )


def _nullable_list(
    value: object,
    *,
    field_name: str,
    chunk: DocumentChunk,
) -> list[object]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise RAGChunkContractError(
            f"DocumentChunk {field_name} must be a list or None for "
            f"chunk_id={chunk.chunk_id!r}; got {type(value).__name__}."
        )
    return value


def _list_of_ints(
    value: object,
    *,
    field_name: str,
    chunk: DocumentChunk,
) -> list[int]:
    items = _nullable_list(value, field_name=field_name, chunk=chunk)
    result: list[int] = []
    for index, item in enumerate(items):
        if not isinstance(item, int) or isinstance(item, bool):
            raise RAGChunkContractError(
                f"DocumentChunk {field_name}[{index}] must be a strict integer "
                f"for chunk_id={chunk.chunk_id!r}; got {type(item).__name__}."
            )
        result.append(item)
    return result


def _list_of_strings(
    value: object,
    *,
    field_name: str,
    chunk: DocumentChunk,
) -> list[str]:
    items = _nullable_list(value, field_name=field_name, chunk=chunk)
    result: list[str] = []
    for index, item in enumerate(items):
        if not isinstance(item, str):
            raise RAGChunkContractError(
                f"DocumentChunk {field_name}[{index}] must be a string "
                f"for chunk_id={chunk.chunk_id!r}; got {type(item).__name__}."
            )
        result.append(item)
    return result


def _pdf_regions_for_chunk(
    value: object,
    *,
    field_name: str,
    chunk: DocumentChunk,
) -> list[AppPdfRegion]:
    try:
        return normalize_pdf_regions_for_app(
            value,
            field_name=field_name,
        )
    except RegionGeometryContractError as exc:
        raise RAGChunkContractError(
            f"DocumentChunk {field_name} violates the region geometry contract "
            f"for chunk_id={chunk.chunk_id!r}: {exc}"
        ) from exc


def _line_regions_for_chunk(
    value: object,
    *,
    field_name: str,
    chunk: DocumentChunk,
) -> list[AppLineRegion]:
    try:
        return normalize_line_regions_for_app(
            value,
            field_name=field_name,
        )
    except RegionGeometryContractError as exc:
        raise RAGChunkContractError(
            f"DocumentChunk {field_name} violates the region geometry contract "
            f"for chunk_id={chunk.chunk_id!r}: {exc}"
        ) from exc
