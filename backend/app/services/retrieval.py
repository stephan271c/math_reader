from __future__ import annotations

import asyncio
from dataclasses import dataclass
from uuid import UUID

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import DocumentChunk
from app.services.embedding import embed_query


@dataclass(slots=True)
class RetrievalResult:
    document_id: UUID
    chunk_id: str
    score: float
    text: str


class RetrievalService:
    """Semantic retrieval backed by pgvector cosine similarity."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self._is_pg = "postgresql" in str(session.bind.url) if session.bind else False

    async def retrieve(
        self,
        *,
        query: str,
        document_ids: list[UUID],
        limit: int = 5,
    ) -> list[RetrievalResult]:
        if not query.strip() or not document_ids:
            return []

        query_vec = await asyncio.to_thread(embed_query, query)

        if self._is_pg:
            return await self._retrieve_pg(query_vec, document_ids, limit)
        return await self._retrieve_fallback(query_vec, document_ids, limit)

    async def _retrieve_pg(
        self,
        query_vec: list[float],
        document_ids: list[UUID],
        limit: int,
    ) -> list[RetrievalResult]:
        distance_col = DocumentChunk.embedding.cosine_distance(query_vec).label("distance")
        stmt = (
            select(DocumentChunk, distance_col)
            .where(
                DocumentChunk.document_id.in_(document_ids),
                DocumentChunk.embedding.is_not(None),
            )
            .order_by("distance")
            .limit(limit)
        )
        rows = (await self.session.execute(stmt)).all()
        return [
            RetrievalResult(
                document_id=chunk.document_id,
                chunk_id=chunk.chunk_id,
                score=1.0 - distance,
                text=chunk.text,
            )
            for chunk, distance in rows
        ]

    async def _retrieve_fallback(
        self,
        query_vec: list[float],
        document_ids: list[UUID],
        limit: int,
    ) -> list[RetrievalResult]:
        rows = await self.session.scalars(
            select(DocumentChunk)
            .where(
                DocumentChunk.document_id.in_(document_ids),
                DocumentChunk.embedding.is_not(None),
            )
        )
        query_arr = np.asarray(query_vec, dtype=np.float32)
        query_norm = np.linalg.norm(query_arr)
        ranked: list[tuple[float, DocumentChunk]] = []
        for chunk in rows:
            emb = np.asarray(chunk.embedding, dtype=np.float32)
            emb_norm = np.linalg.norm(emb)
            if emb_norm == 0 or query_norm == 0:
                continue
            similarity = float(np.dot(query_arr, emb) / (query_norm * emb_norm))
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
