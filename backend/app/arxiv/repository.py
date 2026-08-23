"""Persistence boundary for one-to-one arXiv document provenance."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.arxiv.models import ArxivDocumentSource
from app.documents.models import Document, DocumentTexSourceCheckpoint
from core.digests import canonical_json_sha256
from doc_processing.arxiv import (
    ArxivIdentifier,
    ArxivSourceFetch,
    ResolvedArxivMetadata,
    is_compatible_exact_resolution,
)


class ArxivDocumentSourceRepository:
    def __init__(
        self,
        session: AsyncSession,
        *,
        checkpoint_retention: timedelta = timedelta(hours=24),
    ) -> None:
        if checkpoint_retention <= timedelta(0):
            raise ValueError("TeX checkpoint retention must be positive.")
        self.session = session
        self.checkpoint_retention = checkpoint_retention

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
        if source.payload is not None and source.magic_type is not None:
            generation_id = await self.session.scalar(
                select(Document.pipeline_generation_id).where(
                    Document.id == document_id
                )
            )
            if generation_id is None:
                raise ValueError("TeX source checkpoint requires its document.")
            source_sha256 = source.sha256
            if source_sha256 is None:
                raise ValueError("Downloaded TeX source requires sha256.")
            self.session.add(
                DocumentTexSourceCheckpoint(
                    document_id=document_id,
                    pipeline_generation_id=generation_id,
                    input_fingerprint=canonical_json_sha256(
                        {
                            "source_sha256": source_sha256,
                            "source_magic_type": source.magic_type.value,
                        },
                        ensure_ascii=False,
                    ),
                    source_archive=source.payload,
                    source_magic_type=source.magic_type.value,
                    expires_at=datetime.now(UTC) + self.checkpoint_retention,
                )
            )
        await self.session.flush()
        return record

    async def get(self, document_id: UUID) -> ArxivDocumentSource | None:
        """Load the immutable arXiv provenance and optional source archive."""

        return await self.session.get(ArxivDocumentSource, document_id)
