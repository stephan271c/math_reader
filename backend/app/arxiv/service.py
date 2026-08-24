"""Application service for one transactional arXiv document import."""

from __future__ import annotations

from datetime import timedelta
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.arxiv.client import ArxivClient
from app.arxiv.observability import (
    ArxivAcquisitionObserver,
    observe_arxiv_acquisition_best_effort,
    pdf_download_fields,
)
from app.arxiv.repository import ArxivDocumentSourceRepository
from app.documents.models import Document
from app.documents.pdf_uploads import ValidatedSourcePdf
from app.ingestion.ingest import DocumentIngestService
from app.ingestion.tex_source import stage_document_tex_source_checkpoint
from doc_processing.arxiv import ArxivIdentifier, is_compatible_exact_resolution


class ArxivImportService:
    """Acquire an exact arXiv version and persist the upload-equivalent graph."""

    def __init__(
        self,
        session: AsyncSession,
        client: ArxivClient,
        ingest: DocumentIngestService,
        *,
        pdf_upload_max_bytes: int,
        ocr_auto_process_on_upload: bool,
        processing_checkpoint_retention_hours: int = 24,
    ) -> None:
        self.session = session
        self.client = client
        self.ingest = ingest
        self.pdf_upload_max_bytes = pdf_upload_max_bytes
        self.ocr_auto_process_on_upload = ocr_auto_process_on_upload
        self.checkpoint_retention = timedelta(
            hours=processing_checkpoint_retention_hours
        )
        self.sources = ArxivDocumentSourceRepository(session)

    async def create_record(
        self,
        *,
        project_id: UUID,
        document_id: UUID,
        requested_identifier: ArxivIdentifier,
        observer: ArxivAcquisitionObserver | None = None,
    ) -> Document:
        acquired = await self.client.acquire(requested_identifier, observer=observer)
        exact_identifier = acquired.metadata.identifier
        if not is_compatible_exact_resolution(requested_identifier, exact_identifier):
            raise ValueError("Resolved arXiv identity disagrees with the request.")
        title = (acquired.metadata.title or f"arXiv {exact_identifier.requested_id}")[
            :255
        ]
        try:
            source_pdf = ValidatedSourcePdf.from_bytes(
                acquired.pdf_bytes,
                filename=f"{exact_identifier.requested_id.replace('/', '_')}.pdf",
                title=title,
                max_size_bytes=self.pdf_upload_max_bytes,
                trusted_sha256=acquired.pdf_sha256,
            )
        except Exception as exc:
            if observer is not None:
                await observe_arxiv_acquisition_best_effort(
                    observer,
                    stage="arxiv_pdf",
                    status="failed",
                    message="Downloaded arXiv PDF failed validation.",
                    level="error",
                    error_type=type(exc).__name__,
                    fields={
                        "canonical_arxiv_id": exact_identifier.requested_id,
                        **pdf_download_fields(
                            byte_count=acquired.pdf_byte_count,
                            sha256=acquired.pdf_sha256,
                        ),
                    },
                    exception=exc,
                )
            raise
        document = await self.ingest.create_validated_document_record(
            project_id=project_id,
            source_pdf=source_pdf,
            document_id=document_id,
            ocr_auto_process_on_upload=self.ocr_auto_process_on_upload,
        )
        await self.sources.create(
            document_id=document.id,
            requested_identifier=requested_identifier,
            metadata=acquired.metadata,
        )
        if self.ocr_auto_process_on_upload:
            await stage_document_tex_source_checkpoint(
                self.session,
                document_id=document.id,
                expected_generation_id=document.pipeline_generation_id,
                source=acquired.source,
                retention=self.checkpoint_retention,
            )
        return document
