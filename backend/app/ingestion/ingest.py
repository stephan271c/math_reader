from __future__ import annotations

import logging
from dataclasses import dataclass
from uuid import UUID

from fastapi import UploadFile
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.db.session import get_session_factory
from app.document_pipeline.state import DocumentPipelineStateService
from app.documents.enums import DocumentStatus
from app.documents.exceptions import (
    DocumentNotFoundError,
    DocumentOcrNotReadyError,
    DocumentOcrRetryNotAllowedError,
    DocumentPdfNotFoundError,
    DocumentRagRetryNotAllowedError,
    DocumentStatementExtractionNotResumableError,
)
from app.documents.models import Document
from app.documents.pdf_uploads import ValidatedSourcePdf, ValidatedSourcePdfUpload
from app.documents.repositories.artifacts import (
    DocumentArtifactRepository,
    require_current_pdf_line_index_metadata,
    require_ocr_source_artifact,
)
from app.documents.repositories.documents import DocumentsRepository
from app.ingestion.extraction_config_dispatcher import (
    ExtractionConfigHandoffDispatcher,
)
from app.ingestion.schemas import (
    ResolvedExtractionPipelineConfig,
)
from app.projects.repository import ProjectsRepository


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class OcrRetryPreparation:
    document: Document
    should_enqueue: bool


@dataclass(frozen=True, slots=True)
class StatementExtractionResumePreparation:
    document: Document
    should_enqueue: bool


class DocumentIngestService:
    def __init__(
        self,
        session: AsyncSession,
        *,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        handoff_dispatcher: ExtractionConfigHandoffDispatcher | None = None,
    ) -> None:
        self.session = session
        self.session_factory = session_factory or get_session_factory()
        self.documents = DocumentsRepository(session)
        self.artifacts = DocumentArtifactRepository(session)
        self.document_state = DocumentPipelineStateService(session)
        self.projects = ProjectsRepository(session)
        self.settings = get_settings()
        self.handoff_dispatcher = (
            handoff_dispatcher
            or ExtractionConfigHandoffDispatcher(
                self.session_factory,
                settings=self.settings,
            )
        )

    async def create_upload_record(
        self,
        *,
        project_id: UUID,
        upload: UploadFile,
        title: str,
    ) -> Document:
        validated_upload = await ValidatedSourcePdfUpload.from_upload(
            upload,
            title=title,
            max_size_bytes=self.settings.pdf_upload_max_bytes,
        )
        return await self.create_validated_document_record(
            project_id=project_id,
            source_pdf=validated_upload,
        )

    async def create_validated_document_record(
        self,
        *,
        project_id: UUID,
        source_pdf: ValidatedSourcePdf,
        document_id: UUID | None = None,
    ) -> Document:
        """Create the upload-equivalent core graph from validated PDF bytes."""

        payload = source_pdf.payload
        initial_status = (
            DocumentStatus.ocr_pending
            if self.settings.ocr_auto_process_on_upload
            else DocumentStatus.uploaded
        )
        document = await self.documents.create_document(
            document_id=document_id,
            title=source_pdf.title,
            original_filename=source_pdf.filename,
            file_size=len(payload),
            checksum_sha256=source_pdf.sha256,
            status=initial_status,
        )
        document_id = document.id
        await self.artifacts.create_artifact(
            document_id=document_id,
            source_pdf=payload,
            source_pdf_sha256=source_pdf.sha256,
        )
        await self.projects.add_new_document(project_id, document_id)
        return document

    async def enqueue_ocr_task(
        self,
        document_id: UUID,
        *,
        extraction_config: ResolvedExtractionPipelineConfig | None = None,
        parent_request_id: str | None,
    ) -> None:
        await self.handoff_dispatcher.dispatch_ocr(
            document_id,
            extraction_config=extraction_config,
            parent_request_id=parent_request_id,
        )

    async def mark_ocr_pending_for_retry(
        self,
        document_id: UUID,
    ) -> OcrRetryPreparation:
        """Prepare one failed retry or legacy repair without republishing work."""

        document = await self.document_state.mark_ocr_pending_if_retryable(document_id)
        if document is not None:
            return OcrRetryPreparation(document=document, should_enqueue=True)

        current = await self.documents.get_for_pdf_read(document_id)
        if current is None:
            raise DocumentNotFoundError()
        if current.artifact is None or current.artifact.source_pdf is None:
            raise DocumentPdfNotFoundError()
        if current.status == DocumentStatus.ocr_pending:
            return OcrRetryPreparation(document=current, should_enqueue=False)
        raise DocumentOcrRetryNotAllowedError(
            details={
                "document_id": str(document_id),
                "status": str(current.status),
            }
        )

    async def record_ocr_enqueue_failure(self, document_id: UUID) -> Document:
        # Domain failure recording: update document state and write a normal log.
        # This does not create an observability database row.
        document = await self.document_state.update_status(
            document_id,
            DocumentStatus.failed,
        )
        logger.exception(
            "Document %s was saved, but OCR could not be queued.", document_id
        )
        return document

    async def mark_statement_extraction_pending_for_resume(
        self,
        document_id: UUID,
    ) -> StatementExtractionResumePreparation:
        """Admit statement work only from current OCR and line-index artifacts."""

        document = await self.documents.get(document_id)
        if document is None:
            raise DocumentNotFoundError()
        try:
            artifact = require_ocr_source_artifact(
                document.artifact,
                document_id=document_id,
            )
        except ValueError as exc:
            raise DocumentOcrNotReadyError() from exc

        if document.status == DocumentStatus.statements_pending:
            return StatementExtractionResumePreparation(
                document=document,
                should_enqueue=False,
            )
        if document.status not in (
            DocumentStatus.ocr_ready,
            DocumentStatus.statement_failed,
        ):
            raise DocumentStatementExtractionNotResumableError(
                details={
                    "document_id": str(document_id),
                    "status": str(document.status),
                }
            )

        try:
            require_current_pdf_line_index_metadata(
                artifact,
                document_id=document_id,
            )
        except ValueError as exc:
            raise DocumentOcrNotReadyError() from exc

        document = (
            await self.document_state.mark_statement_extraction_pending_if_resumable(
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
                return StatementExtractionResumePreparation(
                    document=document,
                    should_enqueue=False,
                )
            raise DocumentStatementExtractionNotResumableError(
                details={
                    "document_id": str(document_id),
                    "status": str(document.status) if document is not None else None,
                }
            )
        return StatementExtractionResumePreparation(
            document=document,
            should_enqueue=True,
        )

    async def mark_rag_pending_for_retry(self, document_id: UUID) -> Document:
        document = await self.document_state.mark_rag_pending_if_retryable(document_id)
        if document is not None:
            return document

        current = await self.documents.get(document_id)
        if current is None:
            raise DocumentNotFoundError()
        raise DocumentRagRetryNotAllowedError(
            details={
                "document_id": str(document_id),
                "status": str(current.status),
            }
        )

    async def enqueue_rag_task(
        self,
        document_id: UUID,
        *,
        parent_request_id: str | None,
    ) -> None:
        from app.document_pipeline.dispatch import async_enqueue_document_rag

        await async_enqueue_document_rag(
            document_id,
            parent_request_id=parent_request_id,
            session_factory=self.session_factory,
        )

    async def record_rag_enqueue_failure(self, document_id: UUID) -> Document:
        document = await self.document_state.update_status(
            document_id,
            DocumentStatus.indexing_failed,
        )
        logger.exception(
            "RAG indexing for document %s could not be queued.",
            document_id,
        )
        return document

    async def enqueue_statement_extraction_task(
        self,
        document_id: UUID,
        *,
        extraction_config: ResolvedExtractionPipelineConfig,
        force_refresh: bool = False,
        parent_request_id: str | None,
    ) -> None:
        await self.handoff_dispatcher.dispatch_statements(
            document_id,
            extraction_config=extraction_config,
            force_refresh=force_refresh,
            parent_request_id=parent_request_id,
        )

    async def record_statement_extraction_enqueue_failure(
        self, document_id: UUID
    ) -> Document:
        # Domain failure recording: update document state and write a normal log.
        # This does not create an observability database row.
        document = await self.document_state.update_status(
            document_id,
            DocumentStatus.statement_failed,
        )
        logger.exception(
            "Statement extraction for document %s could not be queued.",
            document_id,
        )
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
        return documents
