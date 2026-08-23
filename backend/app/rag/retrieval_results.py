"""Mechanically hydrate canonical persisted chunks into retrieval read models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypeVar
from uuid import UUID

from app.documents.regions import (
    AppLineRegion,
    AppPdfRegion,
    hydrate_line_regions_from_canonical_payload,
    hydrate_pdf_regions_from_canonical_payload,
)
from app.rag.models import DocumentChunk
from app.rag.chunk_contracts import (
    RagStatementPartMembership,
    validate_statement_part_memberships,
)


class CanonicalRagChunkHydrationError(ValueError):
    """Raised when a present canonical row cannot be mechanically hydrated."""


@dataclass(slots=True)
class RetrievalResult:
    """Response-only retrieval hit with canonical citation and region metadata."""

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
    statement_parts: list[RagStatementPartMembership] = field(default_factory=list)


def retrieval_result_from_persisted_chunk(
    chunk: DocumentChunk,
    *,
    score: float,
) -> RetrievalResult:
    """Hydrate one selected app-written chunk without semantic revalidation."""

    try:
        page_indices = _canonical_list_or_empty(
            chunk.page_indices_json,
            field_name="page_indices_json",
        )
        pdf_regions = hydrate_pdf_regions_from_canonical_payload(
            _canonical_list_or_empty(
                chunk.pdf_regions_json,
                field_name="pdf_regions_json",
            )
        )
        line_regions = hydrate_line_regions_from_canonical_payload(
            _canonical_list_or_empty(
                chunk.line_regions_json,
                field_name="line_regions_json",
            )
        )
        statement_indices = _canonical_list_or_empty(
            chunk.statement_indices_json,
            field_name="statement_indices_json",
        )
        statement_parts = list(
            validate_statement_part_memberships(chunk.statement_part_memberships_json)
            or ()
        )
        math_spans = _canonical_list_or_empty(
            chunk.math_spans_json,
            field_name="math_spans_json",
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise CanonicalRagChunkHydrationError(
            "Could not hydrate canonical DocumentChunk "
            f"document_id={chunk.document_id}, chunk_id={chunk.chunk_id!r}: {exc}"
        ) from exc

    return RetrievalResult(
        document_id=chunk.document_id,
        chunk_id=chunk.chunk_id,
        score=score,
        text=chunk.text,
        markdown_start_offset=chunk.markdown_start_offset,
        markdown_end_offset=chunk.markdown_end_offset,
        markdown_start_line=chunk.markdown_start_line,
        markdown_end_line=chunk.markdown_end_line,
        page_indices=page_indices,
        pdf_regions=pdf_regions,
        line_regions=line_regions,
        statement_indices=statement_indices,
        statement_parts=statement_parts,
        math_spans=math_spans,
    )


_T = TypeVar("_T")


def _canonical_list_or_empty(
    value: list[_T] | None,
    *,
    field_name: str,
) -> list[_T]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise TypeError(
            f"Canonical {field_name} must decode to a list; got {type(value).__name__}."
        )
    return list(value)
