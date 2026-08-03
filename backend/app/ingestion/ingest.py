from __future__ import annotations

import logging
from dataclasses import dataclass
from uuid import UUID, uuid4

from fastapi import UploadFile
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import PipelineDiagnosticDetail, Settings
from app.document_pipeline.state import DocumentPipelineStateService
from app.documents.enums import DocumentStatus
from app.documents.exceptions import (
    DocumentNotFoundError,
    DocumentOcrNotReadyError,
    DocumentOcrRetryNotAllowedError,
    DocumentPdfNotFoundError,
    DocumentRagRetryNotAllowedError,
    DocumentStatementExtractionNotResumableError,
    DocumentStatementExtractionBusyError,
)
from app.documents.models import Document, DocumentStatementExtractionPart
from app.documents.pdf_uploads import ValidatedSourcePdf, ValidatedSourcePdfUpload
from app.documents.repositories.artifacts import (
    DocumentArtifactRepository,
    require_current_pdf_line_index_metadata,
    require_ocr_source_artifact,
)
from app.documents.repositories.documents import DocumentsRepository
from app.observability.contracts import CorrelationSnapshot, DiagnosticEvent
from app.observability.diagnostics import DiagnosticRecorder
from app.projects.repository import ProjectsRepository
from app.rag.ownership import RAGLeasePolicy, RAGWorkAdmission, RAGWorkRepository


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DocumentWorkAdmission:
    """Document and enqueue decision returned by stage-specific admission."""

    document: Document
    should_enqueue: bool


class DocumentIngestService:
    def __init__(
        self,
        session: AsyncSession,
    ) -> None:
        self.session = session
        self.documents = DocumentsRepository(session)
        self.artifacts = DocumentArtifactRepository(session)
        self.document_state = DocumentPipelineStateService(session)
        self.projects = ProjectsRepository(session)

    async def create_upload_record(
        self,
        *,
        project_id: UUID,
        upload: UploadFile,
        title: str,
        max_size_bytes: int,
        ocr_auto_process_on_upload: bool,
    ) -> Document:
        validated_upload = await ValidatedSourcePdfUpload.from_upload(
            upload,
            title=title,
            max_size_bytes=max_size_bytes,
        )
        return await self.create_validated_document_record(
            project_id=project_id,
            source_pdf=validated_upload,
            ocr_auto_process_on_upload=ocr_auto_process_on_upload,
        )

    async def create_validated_document_record(
        self,
        *,
        project_id: UUID,
        source_pdf: ValidatedSourcePdf,
        ocr_auto_process_on_upload: bool,
        document_id: UUID | None = None,
    ) -> Document:
        """Create the upload-equivalent core graph from validated PDF bytes."""

        payload = source_pdf.payload
        initial_status = (
            DocumentStatus.ocr_pending
            if ocr_auto_process_on_upload
            else DocumentStatus.uploaded
        )
        document = await self.documents.create_document(
            document_id=document_id,
            pipeline_generation_id=uuid4(),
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
        )
        await self.projects.add_new_document(project_id, document_id)
        return document

    async def mark_ocr_pending_for_retry(
        self,
        document_id: UUID,
    ) -> DocumentWorkAdmission:
        """Prepare one failed retry or legacy repair without republishing work."""

        document = await self.document_state.mark_ocr_pending_if_retryable(document_id)
        if document is not None:
            return DocumentWorkAdmission(document=document, should_enqueue=True)

        current = await self.documents.get_for_pdf_read(document_id)
        if current is None:
            raise DocumentNotFoundError()
        if current.artifact is None or current.artifact.source_pdf is None:
            raise DocumentPdfNotFoundError()
        if current.status == DocumentStatus.ocr_pending:
            return DocumentWorkAdmission(document=current, should_enqueue=False)
        raise DocumentOcrRetryNotAllowedError(
            details={
                "document_id": str(document_id),
                "status": str(current.status),
            }
        )

    async def record_ocr_enqueue_failure(
        self,
        document_id: UUID,
        *,
        expected_pipeline_generation_id: UUID,
    ) -> Document:
        # Domain failure recording: update document state and write a normal log.
        # This does not create a diagnostic database row.
        document = await self.document_state.update_status(
            document_id,
            DocumentStatus.failed,
            expected_pipeline_generation_id=expected_pipeline_generation_id,
        )
        logger.exception(
            "Document %s was saved, but OCR could not be queued.", document_id
        )
        return document

    async def mark_statement_extraction_pending_for_resume(
        self,
        document_id: UUID,
        *,
        force_refresh: bool = False,
    ) -> DocumentWorkAdmission:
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

        if document.status not in (
            DocumentStatus.ocr_ready,
            DocumentStatus.statement_failed,
            DocumentStatus.statements_pending,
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

        if document.status == DocumentStatus.statements_pending:
            if force_refresh:
                raise DocumentStatementExtractionBusyError(
                    details={
                        "document_id": str(document_id),
                        "status": str(document.status),
                    }
                )
            # An explicit resume also repairs historical commit-before-publish
            # gaps. Completed parts remain the idempotent paid-work boundary.
            return DocumentWorkAdmission(document=document, should_enqueue=True)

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
                return DocumentWorkAdmission(
                    document=document,
                    should_enqueue=False,
                )
            raise DocumentStatementExtractionNotResumableError(
                details={
                    "document_id": str(document_id),
                    "status": str(document.status) if document is not None else None,
                }
            )
        if force_refresh:
            # Force refresh is an admission action, not a worker action. Clearing
            # here means a broker redelivery can safely reuse parts completed by
            # the original delivery instead of deleting them a second time.
            await self.session.execute(
                delete(DocumentStatementExtractionPart).where(
                    DocumentStatementExtractionPart.document_id == document_id
                )
            )
        return DocumentWorkAdmission(
            document=document,
            should_enqueue=True,
        )

    async def mark_rag_pending_for_retry(
        self,
        document_id: UUID,
        *,
        allow_prepared_handoff: bool = False,
        force_reindex: bool = False,
        lease_policy: RAGLeasePolicy,
    ) -> RAGWorkAdmission:
        """Admit a manual start, retry, or resume of indexing."""

        admission = await RAGWorkRepository(
            self.session,
            lease_policy,
        ).admit(
            document_id,
            allow_prepared_handoff=allow_prepared_handoff,
            force_reindex=force_reindex,
        )
        if admission is not None:
            return admission

        current = await self.documents.get(document_id)
        if current is None:
            raise DocumentNotFoundError()
        raise DocumentRagRetryNotAllowedError(
            details={
                "document_id": str(document_id),
                "status": str(current.status),
            }
        )

    async def record_rag_enqueue_failure(self, document_id: UUID) -> Document:
        document = await self.documents.get(document_id)
        if document is None:
            raise DocumentNotFoundError()
        logger.exception(
            "RAG indexing for document %s could not be queued.",
            document_id,
        )
        return document

    async def record_statement_extraction_enqueue_failure(
        self,
        document_id: UUID,
        *,
        expected_pipeline_generation_id: UUID,
    ) -> Document:
        # Domain failure recording: update document state and write a normal log.
        # This does not create a diagnostic database row.
        document = await self.document_state.update_status(
            document_id,
            DocumentStatus.statement_failed,
            expected_pipeline_generation_id=expected_pipeline_generation_id,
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


async def record_rag_admission(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    *,
    document_id: UUID,
    request_id: str | None,
    admission: RAGWorkAdmission,
    celery_task_id: str | None,
) -> None:
    """Persist bounded, RAG-specific retry admission diagnostics."""

    if settings.pipeline_diagnostic_detail is PipelineDiagnosticDetail.OFF:
        return

    outcome = admission.outcome.value
    await DiagnosticRecorder(session_factory, settings).record(
        DiagnosticEvent(
            event_name=f"document_pipeline.rag.admission.{outcome}",
            message=f"RAG retry admission {outcome}.",
            status=outcome,
            correlation=CorrelationSnapshot(
                request_id=request_id,
                document_id=document_id,
                celery_task_id=celery_task_id,
                pipeline_phase="rag",
            ),
            fields={
                "admission_outcome": outcome,
                "run_token": str(admission.run_token),
                "celery_task_id": celery_task_id,
            },
        )
    )
