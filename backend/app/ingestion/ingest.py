from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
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
    DocumentPdfNotFoundError,
    DocumentStatementExtractionNotResumableError,
)
from app.documents.models import Document
from app.documents.artifact_repository import DocumentArtifactRepository
from app.documents.repository import DocumentsRepository
from app.ingestion.extraction_config_repository import (
    ExtractionPipelineConfigRepository,
)
from app.ingestion.maintenance import best_effort_prune_expired_extraction_configs
from app.ingestion.schemas import (
    EXTRACTION_CONFIG_ENVIRONMENT_SENTINEL,
    ResolvedExtractionPipelineConfig,
)
from app.ingestion.tasks import enqueue_document_ocr, enqueue_document_statements
from app.projects.repository import ProjectsRepository


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class StatementExtractionResumePreparation:
    document: Document
    should_enqueue: bool


@dataclass(frozen=True, slots=True)
class ExtractionConfigReference:
    value: str | None
    newly_created_config_id: UUID | None = None


class DocumentIngestService:
    def __init__(
        self,
        session: AsyncSession,
        *,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
    ) -> None:
        self.session = session
        self.session_factory = session_factory or get_session_factory()
        self.documents = DocumentsRepository(session)
        self.artifacts = DocumentArtifactRepository(session)
        self.document_state = DocumentPipelineStateService(session)
        self.projects = ProjectsRepository(session)
        self.settings = get_settings()

    async def create_upload_record(
        self,
        *,
        project_id: UUID,
        upload: UploadFile,
        title: str | None = None,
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
        return document

    async def enqueue_ocr_task(
        self,
        document_id: UUID,
        *,
        extraction_config: ResolvedExtractionPipelineConfig | None = None,
        parent_request_id: str | None,
    ) -> None:
        reference = await self._prepare_extraction_config_reference(
            document_id,
            extraction_config=extraction_config,
        )
        try:
            await asyncio.to_thread(
                enqueue_document_ocr,
                document_id,
                reference.value,
                parent_request_id=parent_request_id,
            )
        except Exception:
            await self._cleanup_new_extraction_config_reference(reference)
            raise

    async def mark_ocr_pending_for_retry(
        self,
        document_id: UUID,
    ) -> Document:
        document = await self.documents.get_for_pdf_read(document_id)
        if document is None:
            raise DocumentNotFoundError()
        if document.artifact is None or document.artifact.source_pdf is None:
            raise DocumentPdfNotFoundError()

        document = await self.document_state.mark_ocr_pending(document_id)
        return document

    async def record_ocr_enqueue_failure(self, document_id: UUID) -> Document:
        document = await self.document_state.mark_ocr_failed(document_id)
        logger.exception(
            "Document %s was saved, but OCR could not be queued.", document_id
        )
        return document

    async def mark_statement_extraction_pending_for_resume(
        self,
        document_id: UUID,
    ) -> StatementExtractionResumePreparation:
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
            return StatementExtractionResumePreparation(
                document=document,
                should_enqueue=False,
            )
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

    async def enqueue_statement_extraction_task(
        self,
        document_id: UUID,
        *,
        extraction_config: ResolvedExtractionPipelineConfig,
        force_refresh: bool = False,
        parent_request_id: str | None,
    ) -> None:
        reference = await self._prepare_extraction_config_reference(
            document_id,
            extraction_config=extraction_config,
        )
        if reference.value is None:
            raise ValueError("Statement extraction requires extraction settings.")
        try:
            await asyncio.to_thread(
                enqueue_document_statements,
                document_id,
                reference.value,
                force_refresh,
                parent_request_id=parent_request_id,
            )
        except Exception:
            await self._cleanup_new_extraction_config_reference(reference)
            raise

    async def record_statement_extraction_enqueue_failure(
        self, document_id: UUID
    ) -> Document:
        document = await self.document_state.mark_statement_failed(document_id)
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

    async def _prepare_extraction_config_reference(
        self,
        document_id: UUID,
        *,
        extraction_config: ResolvedExtractionPipelineConfig | None,
    ) -> ExtractionConfigReference:
        if extraction_config is None:
            return ExtractionConfigReference(value=None)
        if extraction_config.handoff == "environment_sentinel":
            return ExtractionConfigReference(
                value=EXTRACTION_CONFIG_ENVIRONMENT_SENTINEL
            )

        expires_at = datetime.now(UTC) + timedelta(
            hours=self.settings.extraction_pipeline_config_retention_hours
        )
        record_id = await self._create_extraction_config_handoff(
            document_id=document_id,
            config=extraction_config,
            expires_at=expires_at,
        )
        await self._best_effort_prune_expired_extraction_configs()
        return ExtractionConfigReference(
            value=str(record_id),
            newly_created_config_id=record_id,
        )

    async def _create_extraction_config_handoff(
        self,
        *,
        document_id: UUID,
        config: ResolvedExtractionPipelineConfig,
        expires_at: datetime,
    ) -> UUID:
        async with self.session_factory() as session:
            async with session.begin():
                record = await ExtractionPipelineConfigRepository(session).create(
                    document_id=document_id,
                    config=config,
                    expires_at=expires_at,
                )
                return record.id

    async def _cleanup_new_extraction_config_reference(
        self,
        reference: ExtractionConfigReference,
    ) -> None:
        if reference.newly_created_config_id is None:
            return
        try:
            async with self.session_factory() as session:
                async with session.begin():
                    await ExtractionPipelineConfigRepository(session).delete_config(
                        config_id=reference.newly_created_config_id
                    )
        except Exception:
            logger.warning(
                "Failed to delete extraction config %s after dispatch failure.",
                reference.newly_created_config_id,
                exc_info=True,
            )

    async def _best_effort_prune_expired_extraction_configs(self) -> None:
        await best_effort_prune_expired_extraction_configs(
            self.session_factory,
            now=datetime.now(UTC),
        )
