from __future__ import annotations

from uuid import UUID

from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.results import dml_rowcount
from app.documents.repositories.alignment import DocumentAlignmentRepository
from app.documents.repositories.artifacts import DocumentArtifactRepository
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.documents.progress import DocumentProcessingProgress
from app.rag.models import DocumentChunk
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.selection.source_hashes import AlignmentSourceSnapshot


class DocumentPipelineDocumentMissing(ValueError):
    """Raised when a queued pipeline task finds its document was deleted."""


class DocumentPipelineStateInvariantError(RuntimeError):
    """Raised when an internal document pipeline state invariant is violated."""


def statement_extraction_progress(
    *,
    completed: int,
    total: int | None,
    message: str | None = None,
) -> DocumentProcessingProgress:
    return DocumentProcessingProgress(
        phase="statement_extraction",
        completed=completed,
        total=total,
        unit="parts",
        message=message,
    )


class DocumentPipelineStateService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def _get_document_or_raise(self, document_id: UUID) -> Document:
        document = await self.session.get(Document, document_id)
        if document is None:
            raise DocumentPipelineDocumentMissing(
                f"Document {document_id} was not found."
            )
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
        rowcount = dml_rowcount(result)
        if rowcount == 0:
            return None
        document = await self.session.get(Document, document_id)
        if document is None:
            raise DocumentPipelineStateInvariantError(
                f"Document {document_id} was updated from statement_failed to "
                "statements_pending but could not be reloaded."
            )
        await self.session.refresh(document)
        return document

    async def update_statement_progress(
        self,
        *,
        document_id: UUID,
        progress: DocumentProcessingProgress | None,
    ) -> Document:
        document = await self._get_document_or_raise(document_id)
        document.processing_progress_json = (
            progress.model_dump(mode="json") if progress is not None else None
        )
        await self.session.flush()
        await self.session.refresh(document)
        return document

    async def store_ocr_success(
        self,
        *,
        document_id: UUID,
        source: AlignmentSourceSnapshot,
        status: DocumentStatus = DocumentStatus.ocr_ready,
    ) -> Document:
        document = await self.session.get(Document, document_id)
        if document is None:
            raise DocumentPipelineDocumentMissing(
                f"Document {document_id} was not found."
            )

        await DocumentArtifactRepository(self.session).store_ocr_success_artifact(
            document_id=document_id,
            source=source,
        )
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
        ocr_markdown: str,
        status: DocumentStatus = DocumentStatus.chunks_pending,
    ) -> Document:
        if not isinstance(app_resolved_statements, AppResolvedStatements):
            raise TypeError(
                "store_statement_success requires AppResolvedStatements; "
                "sanitize raw pipeline output at the ingestion boundary."
            )
        if not isinstance(ocr_markdown, str):
            raise TypeError("store_statement_success requires OCR markdown.")
        document = await self.session.get(Document, document_id)
        if document is None:
            raise DocumentPipelineDocumentMissing(
                f"Document {document_id} was not found."
            )

        artifact = await DocumentArtifactRepository(
            self.session
        ).get_required_ocr_markdown_artifact(document_id)
        if artifact.ocr_markdown != ocr_markdown:
            raise ValueError(
                f"Document {document_id} statement storage OCR markdown does not "
                "match the stored artifact."
            )
        artifact.rag_manifest_json = None
        await StatementIndexRepository(self.session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=app_resolved_statements,
            ocr_markdown=ocr_markdown,
        )
        await self.session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        document.status = status
        document.processing_progress_json = None
        await self.session.flush()
        await self.session.refresh(document)
        return document
