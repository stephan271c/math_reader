from __future__ import annotations

import asyncio
import hashlib
import logging
from pathlib import Path
from uuid import UUID

from fastapi import UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.documents.enums import DocumentStatus
from app.documents.exceptions import (
    DocumentNotFoundError,
    DocumentOcrNotReadyError,
    DocumentPdfNotFoundError,
    DocumentStatementExtractionNotResumableError,
)
from app.documents.models import Document
from app.documents.artifact_repository import DocumentArtifactRepository
from app.documents.repository import DocumentsRepository
from app.ingestion.document_processing_state import DocumentProcessingStateService
from app.ingestion.exceptions import (
    DocumentOcrEnqueueError,
    DocumentStatementExtractionEnqueueError,
)
from app.ingestion.schemas import ResolvedExtractionPipelineConfig
from app.ingestion.tasks import enqueue_document_ocr, enqueue_document_statements
from app.projects.repository import ProjectsRepository


logger = logging.getLogger(__name__)


class DocumentIngestService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.documents = DocumentsRepository(session)
        self.artifacts = DocumentArtifactRepository(session)
        self.document_state = DocumentProcessingStateService(session)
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
        await self.artifacts.create_artifact(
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
                extraction_config.model_dump(exclude_none=True)
                if extraction_config is not None
                else None
            )
            await asyncio.to_thread(enqueue_document_ocr, document_id, payload)
        except Exception as exc:
            await self.document_state.update_status(document_id, DocumentStatus.failed)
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
            raise DocumentNotFoundError()
        if document.artifact is None or document.artifact.source_pdf is None:
            raise DocumentPdfNotFoundError()

        document = await self.document_state.update_status(
            document_id, DocumentStatus.ocr_pending
        )
        await self.session.commit()
        await self.enqueue_ocr(document_id, extraction_config=extraction_config)
        return document

    async def resume_statement_extraction(
        self,
        document_id: UUID,
        *,
        extraction_config: ResolvedExtractionPipelineConfig,
        force_refresh: bool = False,
    ) -> Document:
        document = await self.documents.get(document_id)
        if document is None:
            raise DocumentNotFoundError()
        if (
            document.artifact is None
            or not document.artifact.ocr_markdown
            or document.artifact.ocr_blocks_json is None
        ):
            raise DocumentOcrNotReadyError()

        if document.status == DocumentStatus.statements_pending:
            return document
        if document.status != DocumentStatus.statement_failed:
            raise DocumentStatementExtractionNotResumableError(
                details={
                    "document_id": str(document_id),
                    "status": str(document.status),
                }
            )

        document = (
            await self.document_state.mark_statement_extraction_pending_if_failed(
                document_id
            )
        )
        if document is None:
            document = await self.documents.get(document_id)
            if document is not None:
                await self.session.refresh(document)
            if (
                document is not None
                and document.status == DocumentStatus.statements_pending
            ):
                return document
            raise DocumentStatementExtractionNotResumableError(
                details={
                    "document_id": str(document_id),
                    "status": str(document.status) if document is not None else None,
                }
            )
        await self.session.commit()
        try:
            await asyncio.to_thread(
                enqueue_document_statements,
                document_id,
                extraction_config.model_dump(exclude_none=True),
                force_refresh,
            )
        except Exception as exc:
            await self.document_state.update_status(
                document_id, DocumentStatus.statement_failed
            )
            await self.session.commit()
            logger.exception(
                "Statement extraction for document %s could not be queued.",
                document_id,
            )
            raise DocumentStatementExtractionEnqueueError(document_id) from exc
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
            raise DocumentNotFoundError(details={"document_ids": missing})

        await self.projects.add_documents(project_id, document_ids)
        await self.session.commit()
        return documents
