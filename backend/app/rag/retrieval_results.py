from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from app.rag.models import DocumentChunk
from app.region_geometry import (
    AppLineRegion,
    AppPdfRegion,
    RegionGeometryContractError,
    normalize_line_regions_for_app,
    normalize_pdf_regions_for_app,
)


@dataclass(slots=True)
class RetrievalResult:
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


class RAGChunkContractError(ValueError):
    """Raised when persisted chunk data violates the retrieval contract."""


def required_search_text_for_retrieval(chunk: DocumentChunk) -> str:
    if not chunk.search_text:
        raise RAGChunkContractError(
            "DocumentChunk search_text must be a non-empty persisted value "
            f"for chunk_id={chunk.chunk_id!r}."
        )
    return chunk.search_text


def retrieval_result_from_persisted_chunk(
    chunk: DocumentChunk,
    *,
    score: float,
) -> RetrievalResult:
    return RetrievalResult(
        document_id=_document_id_for_chunk(chunk),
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


def _document_id_for_chunk(chunk: DocumentChunk) -> UUID:
    value = chunk.document_id
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value))
    except (TypeError, ValueError, AttributeError) as exc:
        raise RAGChunkContractError(
            "DocumentChunk document_id must be a UUID-compatible value "
            f"for chunk_id={chunk.chunk_id!r}; got {type(value).__name__}."
        ) from exc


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
            value,  # type: ignore[arg-type]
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
            value,  # type: ignore[arg-type]
            field_name=field_name,
        )
    except RegionGeometryContractError as exc:
        raise RAGChunkContractError(
            f"DocumentChunk {field_name} violates the region geometry contract "
            f"for chunk_id={chunk.chunk_id!r}: {exc}"
        ) from exc
