"""Application service for one transactional arXiv document import."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.arxiv.client import ArxivClient
from app.arxiv.reference import ArxivReference
from app.arxiv.repository import ArxivDocumentSourceRepository
from app.documents.models import Document
from app.documents.pdf_uploads import ValidatedSourcePdf
from app.ingestion.ingest import DocumentIngestService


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
        requested: ArxivReference,
        requested_title: str | None,
    ) -> Document:
        acquired = await self.client.acquire(requested)
        exact = acquired.metadata.reference
        title = (
            acquired.metadata.title or requested_title or f"arXiv {exact.requested_id}"
        )[:255]
        source_pdf = ValidatedSourcePdf.from_bytes(
            acquired.pdf_bytes,
            filename=f"{exact.requested_id.replace('/', '_')}.pdf",
            title=title,
            max_size_bytes=self.ingest.settings.pdf_upload_max_bytes,
        )
        document = await self.ingest.create_validated_document_record(
            project_id=project_id,
            source_pdf=source_pdf,
        )
        await self.sources.create(
            document_id=document.id,
            requested=requested,
            metadata=acquired.metadata,
            source=acquired.source,
        )
        return document
