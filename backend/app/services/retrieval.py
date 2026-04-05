from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(slots=True)
class RetrievalResult:
    document_id: UUID
    chunk_id: str
    score: float
    text: str


class RetrievalService:
    """Stub retrieval contract that will later be backed by pgvector search."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def retrieve(
        self,
        *,
        query: str,
        document_ids: list[UUID],
        limit: int = 5,
    ) -> list[RetrievalResult]:
        _ = (query, document_ids, limit)
        return []

