"""State mutation boundary for document pipeline documents and artifacts.

Methods validate document existence, update user-visible status/progress, and
remove downstream outputs when upstream artifacts are replaced.
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import JSON, and_, delete, exists, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.results import dml_rowcount
from app.documents.repositories.artifacts import DocumentArtifactRepository
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.documents.progress import DocumentProcessingProgress
from app.rag.models import DocumentChunk
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.layout.pdf_line_index import PDF_LINE_INDEX_VERSION, PdfLineIndex
from doc_processing.selection.source_hashes import (
    AlignmentSourceSnapshot,
    ArtifactSourceDigests,
)


class DocumentPipelineDocumentMissing(ValueError):
    """Raised when a queued pipeline task finds its document was deleted."""


class DocumentPipelineStateInvariantError(RuntimeError):
    """Raised when an internal document pipeline state invariant is violated."""


class StatementPublicationSourceStaleError(ValueError):
    """Raised when completed statement output no longer matches current OCR."""


class OcrPublicationSourceStaleError(ValueError):
    """Raised when completed OCR output no longer matches the current source PDF."""


_PRE_PDF_LINE_INDEX_OCR_REPAIR_STATUSES = (
    DocumentStatus.ocr_ready,
    DocumentStatus.statements_ready,
    DocumentStatus.statement_failed,
    DocumentStatus.indexing_failed,
    DocumentStatus.indexed,
)


def _non_blank_ocr_markdown():
    without_line_whitespace = func.replace(
        func.replace(
            func.replace(DocumentArtifact.ocr_markdown, "\n", ""),
            "\r",
            "",
        ),
        "\t",
        "",
    )
    return func.length(func.trim(without_line_whitespace)) > 0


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

    async def mark_statement_extraction_pending_if_resumable(
        self, document_id: UUID
    ) -> Document | None:
        """Atomically start or reopen statement extraction.

        Returns None unless the document is OCR-ready or statement-failed;
        raises an invariant error if the database reports an update but reload
        fails.
        """

        result = await self.session.execute(
            update(Document)
            .where(
                Document.id == document_id,
                Document.status.in_(
                    (DocumentStatus.ocr_ready, DocumentStatus.statement_failed)
                ),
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
                f"Document {document_id} was updated from a statement-resumable "
                "state to statements_pending but could not be reloaded."
            )
        await self.session.refresh(document)
        return document

    async def mark_ocr_pending_if_retryable(self, document_id: UUID) -> Document | None:
        """Atomically admit one failed retry or pre-line-index OCR repair."""

        source_pdf_exists = exists().where(
            DocumentArtifact.document_id == document_id,
            DocumentArtifact.source_pdf.is_not(None),
        )
        legacy_pdf_line_index_is_fully_absent = exists().where(
            DocumentArtifact.document_id == document_id,
            DocumentArtifact.pdf_line_index_json.is_(None),
            DocumentArtifact.pdf_line_index_version.is_(None),
            DocumentArtifact.pdf_line_index_source_pdf_sha256.is_(None),
        )
        result = await self.session.execute(
            update(Document)
            .where(
                Document.id == document_id,
                source_pdf_exists,
                or_(
                    Document.status == DocumentStatus.failed,
                    and_(
                        Document.status.in_(_PRE_PDF_LINE_INDEX_OCR_REPAIR_STATUSES),
                        legacy_pdf_line_index_is_fully_absent,
                    ),
                ),
            )
            .values(
                status=DocumentStatus.ocr_pending,
                processing_progress_json=None,
            )
        )
        if dml_rowcount(result) == 0:
            return None
        document = await self.session.get(Document, document_id)
        if document is None:
            raise DocumentPipelineStateInvariantError(
                f"Document {document_id} was updated from an OCR-retryable state "
                "to ocr_pending but could not be reloaded."
            )
        await self.session.refresh(document)
        return document

    async def mark_rag_pending_if_retryable(self, document_id: UUID) -> Document | None:
        """Atomically reopen fully prepared failed RAG indexing.

        The status and prerequisite checks share one conditional update, so
        concurrent callers cannot publish duplicate retry work and incomplete
        documents cannot enter the RAG queue.
        """

        artifact_is_ready = exists().where(
            DocumentArtifact.document_id == document_id,
            DocumentArtifact.source_pdf.is_not(None),
            DocumentArtifact.source_pdf_sha256.is_not(None),
            DocumentArtifact.ocr_markdown.is_not(None),
            DocumentArtifact.ocr_blocks_json.is_not(None),
            DocumentArtifact.ocr_blocks_json != JSON.NULL,
            DocumentArtifact.pdf_line_index_json.is_not(None),
            DocumentArtifact.pdf_line_index_json != JSON.NULL,
            DocumentArtifact.pdf_line_index_version == PDF_LINE_INDEX_VERSION,
            DocumentArtifact.pdf_line_index_source_pdf_sha256.is_not(None),
            DocumentArtifact.pdf_line_index_source_pdf_sha256
            == DocumentArtifact.source_pdf_sha256,
        )
        result = await self.session.execute(
            update(Document)
            .where(
                Document.id == document_id,
                Document.status == DocumentStatus.indexing_failed,
                artifact_is_ready,
            )
            .values(
                status=DocumentStatus.chunks_pending,
                processing_progress_json=None,
            )
        )
        if dml_rowcount(result) == 0:
            return None
        document = await self.session.get(Document, document_id)
        if document is None:
            raise DocumentPipelineStateInvariantError(
                f"Document {document_id} was updated from indexing_failed to "
                "chunks_pending but could not be reloaded."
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
        expected_source_pdf_sha256: str | None = None,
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

        artifacts = DocumentArtifactRepository(self.session)
        if expected_source_pdf_sha256 is None:
            await artifacts.store_ocr_success_artifact(
                document_id=document_id,
                source=source,
                pdf_line_index=pdf_line_index,
            )
        elif not await artifacts.store_ocr_success_artifact_if_source_current(
            document_id=document_id,
            source=source,
            pdf_line_index=pdf_line_index,
            expected_source_pdf_sha256=expected_source_pdf_sha256,
        ):
            raise OcrPublicationSourceStaleError(
                f"OCR output for document {document_id} does not match the "
                "current source PDF digest."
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
        expected_source: ArtifactSourceDigests,
        status: DocumentStatus = DocumentStatus.chunks_pending,
    ) -> Document:
        """Store statements only if they match the current OCR artifact.

        On success, stale RAG manifest/chunks are removed because chunking depends
        on the statement index. The source claim and destructive writes share the
        caller's transaction.
        """

        if not await self._claim_statement_publication_source(
            document_id=document_id,
            expected_source=expected_source,
        ):
            await self._raise_statement_source_claim_failure(document_id)
        document = await self.session.get(Document, document_id)
        if document is None:
            raise DocumentPipelineStateInvariantError(
                f"Document {document_id} source row was claimed for statement "
                "publication but its document could not be loaded."
            )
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

    async def _claim_statement_publication_source(
        self,
        *,
        document_id: UUID,
        expected_source: ArtifactSourceDigests,
    ) -> bool:
        """Claim the exact OCR source row and invalidate its RAG manifest."""

        markdown_matches = (
            DocumentArtifact.ocr_markdown_sha256.is_(None)
            if expected_source.ocr_markdown_sha256 is None
            else DocumentArtifact.ocr_markdown_sha256
            == expected_source.ocr_markdown_sha256
        )
        blocks_match = (
            DocumentArtifact.ocr_blocks_sha256.is_(None)
            if expected_source.ocr_blocks_sha256 is None
            else DocumentArtifact.ocr_blocks_sha256 == expected_source.ocr_blocks_sha256
        )
        pdf_matches = (
            DocumentArtifact.source_pdf_sha256.is_(None)
            if expected_source.source_pdf_sha256 is None
            else DocumentArtifact.source_pdf_sha256 == expected_source.source_pdf_sha256
        )
        claim = await self.session.execute(
            update(DocumentArtifact)
            .where(
                DocumentArtifact.document_id == document_id,
                func.length(DocumentArtifact.source_pdf) > 0,
                _non_blank_ocr_markdown(),
                DocumentArtifact.ocr_blocks_json.is_not(None),
                DocumentArtifact.ocr_blocks_json != JSON.NULL,
                markdown_matches,
                blocks_match,
                pdf_matches,
            )
            .values(rag_manifest_json=None)
        )
        return dml_rowcount(claim) == 1

    async def _raise_statement_source_claim_failure(self, document_id: UUID) -> None:
        """Diagnose a failed claim without hydrating large artifact payloads."""

        document_exists = await self.session.scalar(
            select(Document.id).where(Document.id == document_id)
        )
        if document_exists is None:
            raise DocumentPipelineDocumentMissing(
                f"Document {document_id} was not found."
            )
        source = (
            await self.session.execute(
                select(
                    _non_blank_ocr_markdown().label("has_ocr_markdown"),
                    and_(
                        DocumentArtifact.ocr_blocks_json.is_not(None),
                        DocumentArtifact.ocr_blocks_json != JSON.NULL,
                    ).label("has_ocr_blocks"),
                    (func.length(DocumentArtifact.source_pdf) > 0).label(
                        "has_source_pdf"
                    ),
                ).where(DocumentArtifact.document_id == document_id)
            )
        ).one_or_none()
        if source is None:
            raise ValueError(
                f"Document {document_id} does not have an OCR artifact available "
                "with OCR markdown."
            )
        if not source.has_ocr_markdown:
            raise ValueError(
                f"Document {document_id} does not have an OCR artifact available "
                "with OCR markdown."
            )
        if not source.has_ocr_blocks:
            raise ValueError(
                f"Document {document_id} does not have OCR blocks available."
            )
        if not source.has_source_pdf:
            raise ValueError(
                f"Document {document_id} does not have source PDF bytes available."
            )
        raise StatementPublicationSourceStaleError(
            f"Statement output for document {document_id} does not match the "
            "current OCR source hashes."
        )
