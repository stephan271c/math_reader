from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.document import Document, DocumentArtifact, DocumentChunk


@dataclass(slots=True)
class RetrievalResult:
    document_id: UUID
    chunk_id: str
    score: float
    text: str


class RetrievalService:
    """Lightweight retrieval backed by document chunks and OCR markdown."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def retrieve(
        self,
        *,
        query: str,
        document_ids: list[UUID],
        limit: int = 5,
    ) -> list[RetrievalResult]:
        if not query.strip() or not document_ids:
            return []

        normalized_query = query.casefold()
        chunk_matches = await self._retrieve_chunk_matches(
            normalized_query=normalized_query,
            document_ids=document_ids,
        )
        if chunk_matches:
            return chunk_matches[:limit]

        artifact_matches = await self._retrieve_artifact_matches(
            normalized_query=normalized_query,
            document_ids=document_ids,
        )
        return artifact_matches[:limit]

    async def _retrieve_chunk_matches(
        self,
        *,
        normalized_query: str,
        document_ids: list[UUID],
    ) -> list[RetrievalResult]:
        rows = await self.session.scalars(
            select(DocumentChunk).where(DocumentChunk.document_id.in_(document_ids))
        )
        ranked: list[RetrievalResult] = []
        for chunk in rows:
            score = _score_text(normalized_query, chunk.text)
            if score <= 0:
                continue
            ranked.append(
                RetrievalResult(
                    document_id=chunk.document_id,
                    chunk_id=chunk.chunk_id,
                    score=score,
                    text=chunk.text,
                )
            )
        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked

    async def _retrieve_artifact_matches(
        self,
        *,
        normalized_query: str,
        document_ids: list[UUID],
    ) -> list[RetrievalResult]:
        documents = await self.session.scalars(
            select(Document)
            .options(selectinload(Document.artifact))
            .where(Document.id.in_(document_ids))
        )
        ranked: list[RetrievalResult] = []
        for document in documents:
            artifact: DocumentArtifact | None = document.artifact
            markdown = artifact.ocr_markdown if artifact else None
            if not markdown:
                continue
            score = _score_text(normalized_query, markdown)
            if score <= 0:
                continue
            ranked.append(
                RetrievalResult(
                    document_id=document.id,
                    chunk_id=f"{document.id}:ocr",
                    score=score,
                    text=_extract_snippet(markdown, normalized_query),
                )
            )
        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked


def _score_text(normalized_query: str, text: str) -> float:
    lowered_text = text.casefold()
    query_terms = [term for term in normalized_query.split() if len(term) > 2]
    if not query_terms:
        return 0
    matches = sum(lowered_text.count(term) for term in query_terms)
    return float(matches)


def _extract_snippet(text: str, normalized_query: str, window: int = 280) -> str:
    lowered_text = text.casefold()
    query_terms = [term for term in normalized_query.split() if len(term) > 2]
    for term in query_terms:
        index = lowered_text.find(term)
        if index < 0:
            continue
        start = max(index - window // 2, 0)
        end = min(start + window, len(text))
        return text[start:end]
    return text[:window]
