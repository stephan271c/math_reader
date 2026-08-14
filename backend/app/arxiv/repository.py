"""Persistence boundary for one-to-one arXiv document provenance."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.arxiv.models import ArxivDocumentSource
from doc_processing.arxiv import (
    ArxivIdentifier,
    ArxivSourceFetch,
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
        source: ArxivSourceFetch,
    ) -> ArxivDocumentSource:
        exact_identifier = metadata.identifier
        if exact_identifier.requested_version is None:
            raise ValueError("Persisted arXiv provenance requires an exact version.")
        if not is_compatible_exact_resolution(requested_identifier, exact_identifier):
            raise ValueError("Resolved arXiv identity disagrees with the request.")
        record = ArxivDocumentSource(
            document_id=document_id,
            base_id=exact_identifier.base_id,
            requested_version=requested_identifier.requested_version,
            resolved_arxiv_id=exact_identifier.requested_id,
            resolved_version=exact_identifier.requested_version,
            abstract_url=exact_identifier.abstract_url,
            pdf_url=exact_identifier.pdf_url,
            source_url=exact_identifier.source_url,
            metadata_title=metadata.title,
            license_uri=metadata.license_uri,
            source_fetch_status=source.status.value,
            source_fetch_diagnostic=source.diagnostic,
            source_archive=source.payload,
            source_size=source.size_bytes,
            source_magic_type=source.magic_type,
            source_sha256=source.sha256,
        )
        self.session.add(record)
        await self.session.flush()
        return record

    async def get(self, document_id: UUID) -> ArxivDocumentSource | None:
        """Load the immutable arXiv provenance and optional source archive."""

        return await self.session.get(ArxivDocumentSource, document_id)
