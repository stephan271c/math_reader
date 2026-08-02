"""State mutation boundary for document pipeline documents and artifacts.

Methods validate document existence, update user-visible status/progress, and
remove downstream outputs when upstream artifacts are replaced.
"""

from __future__ import annotations

from uuid import UUID, uuid4

from sqlalchemy import JSON, and_, delete, exists, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.results import dml_rowcount
from app.documents.repositories.artifacts import DocumentArtifactRepository
from app.documents.enums import DocumentStatus
from app.documents.models import (
    Document,
    DocumentAlignmentPage,
    DocumentArtifact,
    DocumentStatementExtractionPart,
)
from app.documents.progress import DocumentProcessingProgress
from app.ingestion.models import ExtractionPipelineConfigRecord
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement, DocumentStatementLabel
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.layout.artifacts.pdf_line_index import PdfLineIndex
from doc_processing.selection.source_hashes import (
    AlignmentSourceSnapshot,
    ArtifactSourceDigests,
)


class DocumentPipelineDocumentMissing(ValueError):
    """Raised when a queued pipeline task finds its document was deleted."""


class DocumentPipelineGenerationStaleError(ValueError):
    """Raised when work belongs to an older document pipeline generation."""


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


def indexing_progress(
    *,
    completed: int,
    total: int,
    message: str | None = None,
) -> DocumentProcessingProgress:
    """Build persisted progress for RAG chunk embedding."""

    return DocumentProcessingProgress(
        phase="indexing",
        completed=completed,
        total=total,
        unit="chunks",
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

    async def require_current_generation(
        self,
        *,
        document_id: UUID,
        expected_pipeline_generation_id: UUID,
        lock: bool = False,
    ) -> Document:
        """Load the document and distinguish missing from stale generation work."""

        statement = (
            select(Document)
            .where(Document.id == document_id)
            .execution_options(populate_existing=True)
        )
        if lock:
            statement = statement.with_for_update()
        document = await self.session.scalar(statement)
        if document is None:
            raise DocumentPipelineDocumentMissing(
                f"Document {document_id} was not found."
            )
        if document.pipeline_generation_id != expected_pipeline_generation_id:
            raise DocumentPipelineGenerationStaleError(
                f"Pipeline generation {expected_pipeline_generation_id} for document "
                f"{document_id} is stale; current generation is "
                f"{document.pipeline_generation_id}."
            )
        return document

    async def update_status(
        self,
        document_id: UUID,
        status: DocumentStatus,
        *,
        expected_pipeline_generation_id: UUID,
    ) -> Document:
        """Set visible document status and clear stale progress except on failure.

        Phase-specific failure statuses preserve the last progress payload so
        users can see where processing stopped.
        """

        document = await self.require_current_generation(
            document_id=document_id,
            expected_pipeline_generation_id=expected_pipeline_generation_id,
            lock=True,
        )
        document.status = status
        preserves_active_indexing_progress = (
            status == DocumentStatus.indexing_pending
            and isinstance(document.processing_progress_json, dict)
            and document.processing_progress_json.get("phase") == "indexing"
        )
        if (
            status
            not in {
                DocumentStatus.statement_failed,
                DocumentStatus.indexing_failed,
            }
            and not preserves_active_indexing_progress
        ):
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

    async def update_processing_progress(
        self,
        *,
        document_id: UUID,
        expected_pipeline_generation_id: UUID,
        progress: DocumentProcessingProgress | None,
    ) -> None:
        """Update pipeline progress without hydrating an unused document."""

        result = await self.session.execute(
            update(Document)
            .where(
                Document.id == document_id,
                Document.pipeline_generation_id == expected_pipeline_generation_id,
            )
            .values(
                processing_progress_json=(
                    progress.model_dump(mode="json") if progress is not None else None
                )
            )
        )
        if dml_rowcount(result) == 0:
            await self.require_current_generation(
                document_id=document_id,
                expected_pipeline_generation_id=expected_pipeline_generation_id,
            )
            raise DocumentPipelineStateInvariantError(
                f"Document {document_id} generation-fenced progress update reported "
                "no row after the generation was verified."
            )

    async def store_ocr_success(
        self,
        *,
        document_id: UUID,
        expected_pipeline_generation_id: UUID,
        source: AlignmentSourceSnapshot,
        pdf_line_index: PdfLineIndex,
        expected_source_pdf_sha256: str | None = None,
        status: DocumentStatus = DocumentStatus.ocr_ready,
    ) -> Document:
        """Store OCR success and invalidate outputs derived from older OCR.

        Replacing OCR invalidates statements, chunks, and alignment pages because
        their offsets, geometry, and source hashes refer to the previous artifact.
        """

        document = await self.require_current_generation(
            document_id=document_id,
            expected_pipeline_generation_id=expected_pipeline_generation_id,
            lock=True,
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
        _clear_rag_generation(document)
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
        expected_pipeline_generation_id: UUID,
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

        document = await self.require_current_generation(
            document_id=document_id,
            expected_pipeline_generation_id=expected_pipeline_generation_id,
            lock=True,
        )
        if not await self._claim_statement_publication_source(
            document_id=document_id,
            expected_source=expected_source,
        ):
            await self._raise_statement_source_claim_failure(document_id)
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
        _clear_rag_generation(document)
        await self.session.flush()
        await self.session.refresh(document)
        return document

    async def begin_fresh_pipeline_generation(self, document_id: UUID) -> UUID:
        """Atomically clear pipeline-derived state and establish a fresh lineage.

        The immutable source PDF, mutable annotated display copy, project links,
        arXiv provenance, and historical chat anchors are outside the processing
        lineage and are intentionally preserved.
        """

        document = await self.session.scalar(
            select(Document)
            .where(Document.id == document_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if document is None:
            raise DocumentPipelineDocumentMissing(
                f"Document {document_id} was not found."
            )

        artifact = await self.session.get(DocumentArtifact, document_id)
        if artifact is not None:
            artifact.ocr_markdown = None
            artifact.ocr_markdown_sha256 = None
            artifact.ocr_blocks_json = None
            artifact.ocr_blocks_sha256 = None
            artifact.pdf_line_index_json = None
            artifact.pdf_line_index_version = None
            artifact.pdf_line_index_source_pdf_sha256 = None
            artifact.rag_manifest_json = None

        await self.session.execute(
            delete(DocumentAlignmentPage).where(
                DocumentAlignmentPage.document_id == document_id
            )
        )
        await self.session.execute(
            delete(DocumentStatementExtractionPart).where(
                DocumentStatementExtractionPart.document_id == document_id
            )
        )
        await self.session.execute(
            delete(DocumentStatementLabel).where(
                DocumentStatementLabel.document_id == document_id
            )
        )
        await self.session.execute(
            delete(DocumentStatement).where(
                DocumentStatement.document_id == document_id
            )
        )
        await self.session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        await self.session.execute(
            delete(ExtractionPipelineConfigRecord).where(
                ExtractionPipelineConfigRecord.document_id == document_id
            )
        )

        new_generation_id = uuid4()
        document.pipeline_generation_id = new_generation_id
        document.accepts_legacy_pipeline_tasks = False
        document.status = DocumentStatus.uploaded
        document.processing_progress_json = None
        _clear_rag_generation(document)
        await self.session.flush()
        return new_generation_id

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


def _clear_rag_generation(document: Document) -> None:
    """Invalidate every RAG fence when an upstream source is replaced."""

    document.rag_indexing_state = None
    document.rag_indexing_run_token = None
    document.rag_indexing_owner_task_id = None
    document.rag_indexing_celery_task_id = None
    document.rag_indexing_dispatch_token = None
    document.rag_indexing_request_id = None
    document.rag_indexing_source_ocr_markdown_sha256 = None
    document.rag_indexing_source_ocr_blocks_sha256 = None
    document.rag_indexing_source_pdf_sha256 = None
    document.rag_indexing_plan_sha256 = None
    document.rag_indexing_lease_expires_at = None


async def begin_fresh_pipeline_generation(
    session: AsyncSession,
    document_id: UUID,
) -> UUID:
    """Internal transaction-scoped entry point for a destructive fresh lineage."""

    return await DocumentPipelineStateService(session).begin_fresh_pipeline_generation(
        document_id
    )
