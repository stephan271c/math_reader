"""Persistence boundary for one-to-one arXiv document provenance."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.arxiv.models import ArxivDocumentSource
from doc_processing.arxiv import ArxivReference, ArxivSourceFetch, ResolvedArxivMetadata


class ArxivDocumentSourceRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        *,
        document_id: UUID,
        requested: ArxivReference,
        metadata: ResolvedArxivMetadata,
        source: ArxivSourceFetch,
    ) -> ArxivDocumentSource:
        exact = metadata.reference
        if exact.requested_version is None:
            raise ValueError("Persisted arXiv provenance requires an exact version.")
        if exact.base_id != requested.base_id or (
            requested.requested_version is not None
            and exact.requested_version != requested.requested_version
        ):
            raise ValueError("Resolved arXiv identity disagrees with the request.")
        record = ArxivDocumentSource(
            document_id=document_id,
            base_id=exact.base_id,
            requested_version=requested.requested_version,
            resolved_arxiv_id=exact.requested_id,
            resolved_version=exact.requested_version,
            abstract_url=exact.abstract_url,
            pdf_url=exact.pdf_url,
            source_url=exact.source_url,
            metadata_title=metadata.title,
            license_uri=metadata.license_uri,
            source_fetch_status=source.status.value,
            source_fetch_diagnostic=source.diagnostic[:255],
            source_archive=source.payload,
            source_size=source.size_bytes,
            source_magic_type=(
                source.magic_type.value if source.magic_type is not None else None
            ),
            source_sha256=source.sha256,
        )
        self.session.add(record)
        await self.session.flush()
        await self.session.refresh(record)
        return record

    async def get(self, document_id: UUID) -> ArxivDocumentSource | None:
        return await self.session.get(ArxivDocumentSource, document_id)
