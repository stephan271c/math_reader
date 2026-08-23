from __future__ import annotations

from uuid import UUID

from app.rag.models import DocumentChunk
from doc_processing.retrieval.search_normalization import normalize_search_text


def persisted_chunk(
    document_id: UUID,
    chunk_id: str,
    embedding: list[float],
    *,
    text: str | None = None,
    **kwargs,
) -> DocumentChunk:
    chunk_text = text or f"Text for {chunk_id}."
    kwargs.setdefault("search_text", normalize_search_text(chunk_text))
    kwargs.setdefault("markdown_start_offset", 0)
    kwargs.setdefault("markdown_end_offset", len(chunk_text))
    kwargs.setdefault("statement_part_memberships_json", [])
    return DocumentChunk(
        document_id=document_id,
        chunk_id=chunk_id,
        text=chunk_text,
        embedding=embedding,
        **kwargs,
    )
