"""Mechanically hydrate canonical persisted chunks into retrieval read models."""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID

from app.documents.regions import AppLineRegion, AppPdfRegion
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
        statement_parts = list(
            validate_statement_part_memberships(chunk.statement_part_memberships_json)
            or ()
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
        markdown_start_line=None,
        markdown_end_line=None,
        page_indices=[],
        pdf_regions=[],
        line_regions=[],
        statement_indices=[item.statement_index for item in statement_parts],
        statement_parts=statement_parts,
        math_spans=[],
    )
