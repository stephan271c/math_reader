from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.alignment_repository import DocumentAlignmentRepository
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.documents.repository import DocumentsRepository, set_artifact_source_hashes
from app.rag.models import DocumentChunk
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import sanitize_resolved_statements_for_app


class DocumentProcessingStateService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def store_ocr_success(
        self,
        *,
        document_id: UUID,
        ocr_markdown: str,
        ocr_blocks_json: dict[str, Any] | list[Any],
        status: DocumentStatus,
    ) -> Document:
        document = await self.session.get(Document, document_id)
        if document is None:
            raise ValueError(f"Document {document_id} was not found.")

        artifact = await DocumentsRepository(self.session).get_or_create_artifact(
            document_id
        )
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

    async def store_statement_extraction_success(
        self,
        *,
        document_id: UUID,
        resolved_statements_json: dict[str, Any],
        status: DocumentStatus,
    ) -> Document:
        document = await self.session.get(Document, document_id)
        if document is None:
            raise ValueError(f"Document {document_id} was not found.")

        sanitized_resolved_statements_json = sanitize_resolved_statements_for_app(
            resolved_statements_json
        )

        artifact = await DocumentsRepository(self.session).get_or_create_artifact(
            document_id
        )
        await StatementIndexRepository(self.session).replace_for_document(
            document_id=document_id,
            resolved_statements_json=sanitized_resolved_statements_json,
            ocr_markdown=artifact.ocr_markdown,
        )
        document.status = status
        document.processing_progress_json = None
        await self.session.flush()
        await self.session.refresh(document)
        return document
