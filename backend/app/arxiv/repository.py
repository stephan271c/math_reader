"""Persistence boundary for one-to-one arXiv document provenance."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.arxiv.models import ArxivDocumentSource
from doc_processing.arxiv import (
    ArxivReference,
    ArxivSourceFetch,
    ResolvedArxivMetadata,
    is_compatible_exact_resolution,
)


@dataclass(frozen=True, slots=True)
class ArxivSourceIdentity:
    """Lightweight immutable facts used to validate and key TeX source reads."""

    document_id: UUID
    base_id: str
    requested_version: int | None
    resolved_arxiv_id: str
    resolved_version: int
    abstract_url: str
    pdf_url: str
    source_url: str
    source_fetch_status: str
    source_size: int | None
    source_magic_type: str | None
    source_sha256: str | None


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
        if not is_compatible_exact_resolution(requested, exact):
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
        return record

    async def get(self, document_id: UUID) -> ArxivDocumentSource | None:
        return await self.session.get(ArxivDocumentSource, document_id)

    async def get_source_identity(
        self, document_id: UUID
    ) -> ArxivSourceIdentity | None:
        """Load canonical source/cache facts without selecting archive bytes."""

        row = (
            await self.session.execute(
                select(
                    ArxivDocumentSource.document_id,
                    ArxivDocumentSource.base_id,
                    ArxivDocumentSource.requested_version,
                    ArxivDocumentSource.resolved_arxiv_id,
                    ArxivDocumentSource.resolved_version,
                    ArxivDocumentSource.abstract_url,
                    ArxivDocumentSource.pdf_url,
                    ArxivDocumentSource.source_url,
                    ArxivDocumentSource.source_fetch_status,
                    ArxivDocumentSource.source_size,
                    ArxivDocumentSource.source_magic_type,
                    ArxivDocumentSource.source_sha256,
                ).where(ArxivDocumentSource.document_id == document_id)
            )
        ).one_or_none()
        if row is None:
            return None
        return ArxivSourceIdentity(
            document_id=row.document_id,
            base_id=row.base_id,
            requested_version=row.requested_version,
            resolved_arxiv_id=row.resolved_arxiv_id,
            resolved_version=row.resolved_version,
            abstract_url=row.abstract_url,
            pdf_url=row.pdf_url,
            source_url=row.source_url,
            source_fetch_status=row.source_fetch_status,
            source_size=row.source_size,
            source_magic_type=row.source_magic_type,
            source_sha256=row.source_sha256,
        )

    async def get_source_archive(
        self,
        identity: ArxivSourceIdentity,
    ) -> bytes | None:
        """Load archive bytes only if the canonical source revision still matches."""

        return await self.session.scalar(
            select(ArxivDocumentSource.source_archive).where(
                ArxivDocumentSource.document_id == identity.document_id,
                ArxivDocumentSource.base_id == identity.base_id,
                ArxivDocumentSource.requested_version == identity.requested_version,
                ArxivDocumentSource.resolved_arxiv_id == identity.resolved_arxiv_id,
                ArxivDocumentSource.resolved_version == identity.resolved_version,
                ArxivDocumentSource.abstract_url == identity.abstract_url,
                ArxivDocumentSource.pdf_url == identity.pdf_url,
                ArxivDocumentSource.source_url == identity.source_url,
                ArxivDocumentSource.source_fetch_status == identity.source_fetch_status,
                ArxivDocumentSource.source_size == identity.source_size,
                ArxivDocumentSource.source_magic_type == identity.source_magic_type,
                ArxivDocumentSource.source_sha256 == identity.source_sha256,
            )
        )
