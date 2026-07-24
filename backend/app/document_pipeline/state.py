"""State mutation boundary for document pipeline documents and artifacts.

Methods validate document existence, update user-visible status/progress, and
remove downstream outputs when upstream artifacts are replaced.
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.results import dml_rowcount
from app.documents.repositories.artifacts import DocumentArtifactRepository
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.documents.progress import DocumentProcessingProgress
from app.rag.models import DocumentChunk
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.selection.source_hashes import AlignmentSourceSnapshot
from doc_processing.layout.pdf_line_index import PdfLineIndex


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
    """Build persisted progress for statement extraction parts.

    ``total=None`` means the extractor has not discovered the full part count.
    Counter validation is owned by DocumentProcessingProgress.
    """

    return DocumentProcessingProgress(
        phase="statement_extraction",
        completed=completed,
        total=total,
        unit="parts",
        message=message,
    )


class DocumentPipelineStateService:
    """Owns document status and artifact mutations for pipeline phases.

    Callers commit explicitly so task flows can group status updates with nearby
    repository writes.
    """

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
        """Set visible document status and clear stale progress except on failure.

        ``statement_failed`` preserves the last progress payload so users can
        see where extraction stopped.
        """

        document = await self._get_document_or_raise(document_id)
        document.status = status
        if status != DocumentStatus.statement_failed:
            document.processing_progress_json = None
        await self.session.flush()
        await self.session.refresh(document)
        return document

    async def mark_statement_extraction_pending_if_failed(
        self, document_id: UUID
    ) -> Document | None:
        """Atomically reopen a failed statement phase for retry.

        Returns None when the document is not currently statement_failed; raises
        an invariant error if the database reports an update but reload fails.
        """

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
    ) -> None:
        """Update progress without hydrating a document the caller does not use."""

        result = await self.session.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(
                processing_progress_json=(
                    progress.model_dump(mode="json") if progress is not None else None
                )
            )
        )
        if dml_rowcount(result) == 0:
            raise DocumentPipelineDocumentMissing(
                f"Document {document_id} was not found."
            )

    async def store_ocr_success(
        self,
        *,
        document_id: UUID,
        source: AlignmentSourceSnapshot,
        pdf_line_index: PdfLineIndex,
        status: DocumentStatus = DocumentStatus.ocr_ready,
    ) -> Document:
        """Store OCR success and invalidate outputs derived from older OCR.

        Replacing OCR invalidates statements, chunks, and alignment pages because
        their offsets, geometry, and source hashes refer to the previous artifact.
        """

        document = await self.session.get(Document, document_id)
        if document is None:
            raise DocumentPipelineDocumentMissing(
                f"Document {document_id} was not found."
            )

        await DocumentArtifactRepository(self.session).store_ocr_success_artifact(
            document_id=document_id,
            source=source,
            pdf_line_index=pdf_line_index,
        )
        document.status = status
        document.processing_progress_json = None
        # OCR replacement invalidates every downstream artifact keyed by OCR text
        # or geometry.
        await StatementIndexRepository(self.session).delete_for_document(
            document_id=document_id
        )
        await self.session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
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
        """Store statements only if they match the current OCR artifact.

        On success, stale RAG manifest/chunks are removed because chunking depends
        on the statement index. Markdown mismatch fails before destructive writes.
        """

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
