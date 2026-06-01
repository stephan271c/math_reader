from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.documents.alignment_repository import DocumentAlignmentRepository
from app.documents.artifact_repository import (
    DocumentArtifactRepository,
    set_artifact_source_hashes,
)
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.rag.models import DocumentChunk
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements


async def update_document_status(
    session_factory: async_sessionmaker[AsyncSession],
    document_id: UUID,
    status: DocumentStatus,
) -> None:
    async with session_factory() as session:
        await DocumentPipelineStateService(session).update_status(document_id, status)
        await session.commit()


def statement_extraction_progress(
    *,
    completed: int,
    total: int | None,
    message: str | None = None,
) -> dict[str, Any]:
    return {
        "phase": "statement_extraction",
        "completed": max(0, completed),
        "total": total if total is None else max(0, total),
        "unit": "parts",
        "message": message,
    }


class DocumentPipelineStateService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def _get_document_or_raise(self, document_id: UUID) -> Document:
        document = await self.session.get(Document, document_id)
        if document is None:
            raise ValueError(f"Document {document_id} was not found.")
        return document

    async def update_status(
        self, document_id: UUID, status: DocumentStatus
    ) -> Document:
        document = await self._get_document_or_raise(document_id)
        document.status = status
        if status != DocumentStatus.statement_failed:
            document.processing_progress_json = None
        await self.session.flush()
        await self.session.refresh(document)
        return document

    async def mark_ocr_pending(self, document_id: UUID) -> Document:
        return await self.update_status(document_id, DocumentStatus.ocr_pending)

    async def mark_ocr_failed(self, document_id: UUID) -> Document:
        return await self.update_status(document_id, DocumentStatus.failed)

    async def mark_statement_pending(self, document_id: UUID) -> Document:
        return await self.update_status(document_id, DocumentStatus.statements_pending)

    async def mark_statement_failed(self, document_id: UUID) -> Document:
        return await self.update_status(document_id, DocumentStatus.statement_failed)

    async def mark_indexing_pending(self, document_id: UUID) -> Document:
        return await self.update_status(document_id, DocumentStatus.indexing_pending)

    async def mark_indexing_failed(self, document_id: UUID) -> Document:
        return await self.update_status(document_id, DocumentStatus.indexing_failed)

    async def store_indexing_success(self, document_id: UUID) -> Document:
        return await self.update_status(document_id, DocumentStatus.indexed)

    async def mark_statement_extraction_pending_if_failed(
        self, document_id: UUID
    ) -> Document | None:
        result = await self.session.execute(
            update(Document)
            .where(
                Document.id == document_id,
                Document.status == DocumentStatus.statement_failed,
            )
            .values(
                status=DocumentStatus.statements_pending,
                processing_progress_json=None,
            )
        )
        if result.rowcount == 0:
            return None
        document = await self.session.get(Document, document_id)
        if document is not None:
            await self.session.refresh(document)
        return document

    async def update_statement_progress(
        self,
        *,
        document_id: UUID,
        progress: dict[str, Any] | None,
    ) -> Document:
        document = await self._get_document_or_raise(document_id)
        document.processing_progress_json = progress
        await self.session.flush()
        await self.session.refresh(document)
        return document

    async def update_processing_progress(
        self,
        *,
        document_id: UUID,
        progress: dict[str, Any] | None,
    ) -> Document:
        return await self.update_statement_progress(
            document_id=document_id,
            progress=progress,
        )

    async def store_ocr_success(
        self,
        *,
        document_id: UUID,
        ocr_markdown: str,
        ocr_blocks_json: dict[str, Any] | list[Any],
        status: DocumentStatus = DocumentStatus.ocr_ready,
    ) -> Document:
        document = await self.session.get(Document, document_id)
        if document is None:
            raise ValueError(f"Document {document_id} was not found.")

        artifact = await DocumentArtifactRepository(
            self.session
        ).get_or_create_artifact(document_id)
        artifact.ocr_markdown = ocr_markdown
        artifact.ocr_blocks_json = ocr_blocks_json
        artifact.rag_manifest_json = None
        set_artifact_source_hashes(artifact)
        document.status = status
        document.processing_progress_json = None
        await StatementIndexRepository(self.session).delete_for_document(
            document_id=document_id
        )
        await self.session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        await DocumentAlignmentRepository(self.session).delete_alignment_pages(
            document_id=document_id
        )
        await self.session.flush()
        await self.session.refresh(document)
        return document

    async def store_statement_success(
        self,
        *,
        document_id: UUID,
        app_resolved_statements: AppResolvedStatements,
        status: DocumentStatus = DocumentStatus.chunks_pending,
    ) -> Document:
        if not isinstance(app_resolved_statements, AppResolvedStatements):
            raise TypeError(
                "store_statement_success requires AppResolvedStatements; "
                "sanitize raw pipeline output at the ingestion boundary."
            )
        document = await self.session.get(Document, document_id)
        if document is None:
            raise ValueError(f"Document {document_id} was not found.")

        artifact = await DocumentArtifactRepository(
            self.session
        ).get_or_create_artifact(document_id)
        await StatementIndexRepository(self.session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=app_resolved_statements,
            ocr_markdown=artifact.ocr_markdown,
        )
        document.status = status
        document.processing_progress_json = None
        await self.session.flush()
        await self.session.refresh(document)
        return document

    async def store_statement_extraction_success(
        self,
        *,
        document_id: UUID,
        app_resolved_statements: AppResolvedStatements,
        status: DocumentStatus = DocumentStatus.chunks_pending,
    ) -> Document:
        return await self.store_statement_success(
            document_id=document_id,
            app_resolved_statements=app_resolved_statements,
            status=status,
        )


DocumentProcessingStateService = DocumentPipelineStateService
