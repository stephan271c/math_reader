from __future__ import annotations

import asyncio
from dataclasses import dataclass
from uuid import UUID

import numpy as np
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.projects.models import ProjectDocument
from app.rag.models import DocumentChunk
from app.rag.embeddings import embed_query


@dataclass(slots=True)
class RetrievalResult:
    document_id: UUID
    chunk_id: str
    score: float
    text: str


class RetrievalService:
    """Semantic retrieval backed by pgvector inner product similarity."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self._is_pg = "postgresql" in str(session.bind.url) if session.bind else False

    async def retrieve(
        self,
        *,
        query: str,
        project_id: UUID,
        document_id: UUID | None = None,
        limit: int = 5,
    ) -> list[RetrievalResult]:
        if not query.strip():
            return []

        query_vec = await asyncio.to_thread(embed_query, query)

        if self._is_pg:
            return await self._retrieve_pg(query_vec, project_id, document_id, limit)
        return await self._retrieve_fallback(query_vec, project_id, document_id, limit)

    async def _retrieve_pg(
        self,
        query_vec: list[float],
        project_id: UUID,
        document_id: UUID | None,
        limit: int,
    ) -> list[RetrievalResult]:
        await self._configure_hnsw_search()
        distance_col = DocumentChunk.embedding.max_inner_product(query_vec).label(
            "distance"
        )
        stmt = (
            select(DocumentChunk, distance_col)
            .join(
                ProjectDocument,
                ProjectDocument.document_id == DocumentChunk.document_id,
            )
            .where(
                ProjectDocument.project_id == project_id,
                DocumentChunk.embedding.is_not(None),
            )
            .order_by("distance")
            .limit(limit)
        )
        if document_id is not None:
            stmt = stmt.where(DocumentChunk.document_id == document_id)
        rows = (await self.session.execute(stmt)).all()
        return [
            RetrievalResult(
                document_id=chunk.document_id,
                chunk_id=chunk.chunk_id,
                score=-distance,
                text=chunk.text,
            )
            for chunk, distance in rows
        ]

    async def _retrieve_fallback(
        self,
        query_vec: list[float],
        project_id: UUID,
        document_id: UUID | None,
        limit: int,
    ) -> list[RetrievalResult]:
        stmt = (
            select(DocumentChunk)
            .join(
                ProjectDocument,
                ProjectDocument.document_id == DocumentChunk.document_id,
            )
            .where(
                ProjectDocument.project_id == project_id,
                DocumentChunk.embedding.is_not(None),
            )
        )
        if document_id is not None:
            stmt = stmt.where(DocumentChunk.document_id == document_id)
        rows = await self.session.scalars(stmt)
        query_arr = np.asarray(query_vec, dtype=np.float32)
        ranked: list[tuple[float, DocumentChunk]] = []
        for chunk in rows:
            emb = np.asarray(chunk.embedding, dtype=np.float32)
            similarity = float(np.dot(query_arr, emb))
            ranked.append((similarity, chunk))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [
            RetrievalResult(
                document_id=chunk.document_id,
                chunk_id=chunk.chunk_id,
                score=score,
                text=chunk.text,
            )
            for score, chunk in ranked[:limit]
        ]

    async def _configure_hnsw_search(self) -> None:
        settings = get_settings()
        ef_search = settings.rag_hnsw_ef_search
        if ef_search <= 0:
            raise ValueError("rag_hnsw_ef_search must be greater than zero.")
        await self.session.execute(text(f"SET LOCAL hnsw.ef_search = {ef_search}"))

        iterative_scan = _normalize_hnsw_iterative_scan(
            settings.rag_hnsw_iterative_scan
        )
        if iterative_scan is not None:
            await self.session.execute(
                text(f"SET LOCAL hnsw.iterative_scan = {iterative_scan}")
            )


def _normalize_hnsw_iterative_scan(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"", "none", "off", "disabled", "false"}:
        return None
    if normalized not in {"strict_order", "relaxed_order"}:
        raise ValueError(
            "rag_hnsw_iterative_scan must be strict_order, relaxed_order, or disabled."
        )
    return normalized
