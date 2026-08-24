"""Persistence boundary for one-to-one arXiv document provenance."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.arxiv.models import ArxivDocumentSource
from doc_processing.arxiv import (
    ArxivIdentifier,
    ResolvedArxivMetadata,
    is_compatible_exact_resolution,
)


class ArxivDocumentSourceRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        *,
        document_id: UUID,
        requested_identifier: ArxivIdentifier,
        metadata: ResolvedArxivMetadata,
    ) -> ArxivDocumentSource:
        exact_identifier = metadata.identifier
        if exact_identifier.requested_version is None:
            raise ValueError("Persisted arXiv provenance requires an exact version.")
        if not is_compatible_exact_resolution(requested_identifier, exact_identifier):
            raise ValueError("Resolved arXiv identity disagrees with the request.")
        record = ArxivDocumentSource(
            document_id=document_id,
            arxiv_id=exact_identifier.requested_id,
        )
        self.session.add(record)
        await self.session.flush()
        return record

    async def get(self, document_id: UUID) -> ArxivDocumentSource | None:
        """Load the immutable exact-version arXiv product identity."""

        return await self.session.get(ArxivDocumentSource, document_id)
