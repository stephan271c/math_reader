from __future__ import annotations

import asyncio
import hashlib
import logging
from pathlib import Path
from uuid import UUID

from fastapi import UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.documents.models import Document
from app.documents.enums import DocumentStatus
from app.documents.repository import DocumentsRepository
from app.projects.repository import ProjectsRepository
from app.ingestion.schemas import ResolvedExtractionPipelineConfig
from app.ingestion.tasks import enqueue_document_ocr


logger = logging.getLogger(__name__)


class DocumentOcrEnqueueError(RuntimeError):
    def __init__(self, document_id: UUID) -> None:
        super().__init__(
            f"Document {document_id} was saved, but OCR could not be queued. "
            "Check that Redis and the Celery OCR worker are running."
        )
        self.document_id = document_id


class DocumentIngestService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.documents = DocumentsRepository(session)
        self.projects = ProjectsRepository(session)
        self.settings = get_settings()

    async def register_upload(
        self,
        *,
        project_id: UUID,
        upload: UploadFile,
        title: str | None = None,
        extraction_config: ResolvedExtractionPipelineConfig | None = None,
    ) -> Document:
        payload = await upload.read()
        checksum = hashlib.sha256(payload).hexdigest()
        inferred_title = title or Path(upload.filename or "document.pdf").stem
        initial_status = (
            DocumentStatus.ocr_pending
            if self.settings.ocr_auto_process_on_upload
            else DocumentStatus.uploaded
        )
        document = await self.documents.create_document(
            title=inferred_title,
            original_filename=upload.filename or "document.pdf",
            content_type=upload.content_type,
            file_size=len(payload),
            checksum_sha256=checksum,
            status=initial_status,
        )
        await self.documents.create_artifact(
            document_id=document.id, source_pdf=payload
        )
        await self.projects.add_documents(project_id, [document.id])
        await self.session.commit()
        if self.settings.ocr_auto_process_on_upload:
            await self.enqueue_ocr(
                document.id,
                extraction_config=extraction_config,
                raise_on_failure=False,
            )
        return document

    async def enqueue_ocr(
        self,
        document_id: UUID,
        *,
        extraction_config: ResolvedExtractionPipelineConfig | None = None,
        raise_on_failure: bool = True,
    ) -> bool:
        try:
            payload = (
                extraction_config.model_dump()
                if extraction_config is not None
                else None
            )
            await asyncio.to_thread(enqueue_document_ocr, document_id, payload)
        except Exception as exc:
            await self.documents.update_status(document_id, DocumentStatus.failed)
            await self.session.commit()
            logger.exception(
                "Document %s was saved, but OCR could not be queued.", document_id
            )
            if raise_on_failure:
                raise DocumentOcrEnqueueError(document_id) from exc
            return False
        return True

    async def retry_ocr(
        self,
        document_id: UUID,
        *,
        extraction_config: ResolvedExtractionPipelineConfig | None = None,
    ) -> Document:
        document = await self.documents.get_for_pdf_read(document_id)
        if document is None:
            raise ValueError("Document not found.")
        if document.artifact is None or document.artifact.source_pdf is None:
            raise FileNotFoundError("Document PDF not found.")

        document = await self.documents.update_status(
            document_id, DocumentStatus.ocr_pending
        )
        await self.session.commit()
        await self.enqueue_ocr(document_id, extraction_config=extraction_config)
        return document

    async def link_existing_documents(
        self, *, project_id: UUID, document_ids: list[UUID]
    ) -> list[Document]:
        documents = await self.documents.get_many(document_ids)
        if len(documents) != len(set(document_ids)):
            found_ids = {document.id for document in documents}
            missing = [
                str(document_id)
                for document_id in document_ids
                if document_id not in found_ids
            ]
            raise ValueError(f"Unknown document ids: {', '.join(missing)}")

        await self.projects.add_documents(project_id, document_ids)
        await self.session.commit()
        return documents
