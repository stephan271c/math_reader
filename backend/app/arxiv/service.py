"""Application service for one transactional arXiv document import."""

from __future__ import annotations

import logging
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.arxiv.client import ArxivClient
from app.arxiv.observability import ArxivAcquisitionObserver, pdf_download_payload
from app.arxiv.repository import ArxivDocumentSourceRepository
from app.documents.models import Document
from app.documents.pdf_uploads import ValidatedSourcePdf
from app.ingestion.ingest import DocumentIngestService
from doc_processing.arxiv import ArxivReference, is_compatible_exact_resolution


logger = logging.getLogger(__name__)


class ArxivImportService:
    """Acquire an exact arXiv version and persist the upload-equivalent graph."""

    def __init__(
        self,
        session: AsyncSession,
        client: ArxivClient,
    ) -> None:
        self.session = session
        self.client = client
        self.ingest = DocumentIngestService(session)
        self.sources = ArxivDocumentSourceRepository(session)

    async def create_record(
        self,
        *,
        project_id: UUID,
        document_id: UUID,
        requested: ArxivReference,
        requested_title: str | None,
        observer: ArxivAcquisitionObserver | None = None,
    ) -> Document:
        acquired = await self.client.acquire(requested, observer=observer)
        exact = acquired.metadata.reference
        if not is_compatible_exact_resolution(requested, exact):
            raise ValueError("Resolved arXiv identity disagrees with the request.")
        title = (
            acquired.metadata.title or requested_title or f"arXiv {exact.requested_id}"
        )[:255]
        try:
            source_pdf = ValidatedSourcePdf.from_bytes(
                acquired.pdf_bytes,
                filename=f"{exact.requested_id.replace('/', '_')}.pdf",
                title=title,
                max_size_bytes=self.ingest.settings.pdf_upload_max_bytes,
                trusted_sha256=acquired.pdf_sha256,
            )
        except Exception as exc:
            if observer is not None:
                try:
                    await observer.record(
                        stage="arxiv_pdf",
                        status="failed",
                        message="Downloaded arXiv PDF failed validation.",
                        level="error",
                        error_type=type(exc).__name__,
                        payload_json={
                            "canonical_arxiv_id": exact.requested_id,
                            **pdf_download_payload(
                                byte_count=acquired.pdf_byte_count,
                                sha256=acquired.pdf_sha256,
                            ),
                        },
                    )
                except Exception:
                    logger.warning(
                        "Failed to record arXiv PDF validation telemetry.",
                        exc_info=True,
                    )
            raise
        document = await self.ingest.create_validated_document_record(
            project_id=project_id,
            source_pdf=source_pdf,
            document_id=document_id,
        )
        await self.sources.create(
            document_id=document.id,
            requested=requested,
            metadata=acquired.metadata,
            source=acquired.source,
        )
        return document
