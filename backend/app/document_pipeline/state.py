"""State mutation boundary for document pipeline documents and artifacts.

Methods validate document existence, update user-visible status/progress, and
remove downstream outputs when upstream artifacts are replaced.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from sqlalchemy import JSON, and_, delete, exists, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.results import dml_rowcount
from app.documents.repositories.artifacts import DocumentArtifactRepository
from app.documents.enums import (
    DocumentStatus,
    StatementExtractionProtocolProvenance,
)
from app.documents.models import (
    Document,
    DocumentAlignmentPage,
    DocumentArtifact,
    DocumentStatementExtractionCheckpoint,
    DocumentTexSourceCheckpoint,
    statement_extraction_lease_is_active,
)
from app.documents.progress import DocumentProcessingProgress
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.layout.artifacts.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    PdfLineIndex,
)
from doc_processing.llm_io.api_protocol import ApiProtocol
from doc_processing.selection.alignment_source import AlignmentSourceSnapshot


class DocumentPipelineDocumentMissing(ValueError):
    """Raised when a queued pipeline task finds its document was deleted."""


class DocumentPipelineGenerationStaleError(ValueError):
    """Raised when work belongs to an older document pipeline generation."""


class DocumentPipelineStateInvariantError(RuntimeError):
    """Raised when an internal document pipeline state invariant is violated."""


class StatementPublicationSourceStaleError(ValueError):
    """Raised when completed statement output no longer matches current OCR."""


class StatementPublicationStateStaleError(ValueError):
    """Raised when statement output arrives after its pending phase closed."""


class StatementExtractionOwnershipLostError(ValueError):
    """Raised when an older same-generation statement worker lost ownership."""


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
) -> DocumentProcessingProgress:
    """Build persisted progress for statement extraction parts.

    ``total=None`` means the extractor has not discovered the full part count.
    Counter validation is owned by DocumentProcessingProgress.
    """

    return DocumentProcessingProgress(
        phase="statement_extraction",
        completed=completed,
        total=total,
    )


def embedding_progress(
    *,
    completed: int,
    total: int,
) -> DocumentProcessingProgress:
    """Build persisted progress for RAG chunk embedding."""

    return DocumentProcessingProgress(
        phase="embedding",
        completed=completed,
        total=total,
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
        expected_generation_id: UUID,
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
        if document.pipeline_generation_id != expected_generation_id:
            raise DocumentPipelineGenerationStaleError(
                f"Pipeline generation {expected_generation_id} for document "
                f"{document_id} is stale; current generation is "
                f"{document.pipeline_generation_id}."
            )
        return document

    async def require_statement_extraction_owner(
        self,
        *,
        document_id: UUID,
        expected_generation_id: UUID,
        expected_task_id: str | None,
        lock: bool = False,
    ) -> Document:
        """Fence concurrent checkpoint/progress/publication writes by task owner."""

        document = await self.require_current_generation(
            document_id=document_id,
            expected_generation_id=expected_generation_id,
            lock=lock,
        )
        if expected_task_id is not None and (
            document.status != DocumentStatus.statements_pending
            or document.statement_extraction_task_id != expected_task_id
            or not statement_extraction_lease_is_active(
                status=document.status,
                celery_task_id=document.statement_extraction_task_id,
                expires_at=document.statement_extraction_lease_expires_at,
            )
        ):
            raise StatementExtractionOwnershipLostError(
                f"Statement task {expected_task_id} no longer owns document "
                f"{document_id}."
            )
        return document

    async def update_status(
        self,
        document_id: UUID,
        status: DocumentStatus,
        *,
        expected_generation_id: UUID,
    ) -> Document:
        """Set visible document status and clear stale progress except on failure.

        Phase-specific failure statuses preserve the last progress payload so
        users can see where processing stopped.
        """

        document = await self.require_current_generation(
            document_id=document_id,
            expected_generation_id=expected_generation_id,
            lock=True,
        )
        document.status = status
        if status != DocumentStatus.statements_pending:
            document.statement_extraction_config_reference_json = None
        if status == DocumentStatus.failed:
            # A failed OCR generation no longer owns an admitted path to
            # statement extraction. A later admission can re-fetch its exact
            # arXiv identity if optional source evidence is still available.
            await self.session.execute(
                delete(DocumentTexSourceCheckpoint).where(
                    DocumentTexSourceCheckpoint.document_id == document_id,
                    DocumentTexSourceCheckpoint.pipeline_generation_id
                    == expected_generation_id,
                )
            )
        if status != DocumentStatus.statements_pending:
            _clear_statement_extraction_lease(document)
        preserves_active_embedding_progress = (
            status == DocumentStatus.indexing_pending
            and isinstance(document.processing_progress_json, dict)
            and document.processing_progress_json.get("phase") == "embedding"
        )
        if (
            status
            not in {
                DocumentStatus.statement_failed,
                DocumentStatus.indexing_failed,
            }
            and not preserves_active_embedding_progress
        ):
            document.processing_progress_json = None
        await self.session.flush()
        await self.session.refresh(document)
        return document

    async def mark_statement_handoff_failed(
        self,
        *,
        document_id: UUID,
        expected_generation_id: UUID,
    ) -> Document:
        """Close an unpublished statement handoff and discard its temporary input."""

        document = await self.update_status(
            document_id,
            DocumentStatus.statement_failed,
            expected_generation_id=expected_generation_id,
        )
        await self.session.execute(
            delete(DocumentTexSourceCheckpoint).where(
                DocumentTexSourceCheckpoint.document_id == document_id,
                DocumentTexSourceCheckpoint.pipeline_generation_id
                == expected_generation_id,
            )
        )
        await self.session.flush()
        return document

    async def claim_statement_extraction_task(
        self,
        *,
        document_id: UUID,
        expected_generation_id: UUID,
        celery_task_id: str,
        lease_seconds: int,
        checkpoint_retention: timedelta = timedelta(hours=24),
        renew_same_task: bool = True,
    ) -> bool:
        """Claim or renew one statement task without stealing a live lease."""

        if not celery_task_id.strip():
            raise ValueError("celery_task_id must be nonblank.")
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive.")
        if checkpoint_retention <= timedelta(0):
            raise ValueError("checkpoint_retention must be positive.")
        document = await self.require_current_generation(
            document_id=document_id,
            expected_generation_id=expected_generation_id,
            lock=True,
        )
        if document.status not in {
            DocumentStatus.ocr_ready,
            DocumentStatus.statement_failed,
            DocumentStatus.statements_pending,
        }:
            return False

        now = datetime.now(UTC)
        lease_is_live = statement_extraction_lease_is_active(
            status=document.status,
            celery_task_id=document.statement_extraction_task_id,
            expires_at=document.statement_extraction_lease_expires_at,
        )
        if lease_is_live:
            if document.statement_extraction_task_id != celery_task_id:
                return False
            if not renew_same_task:
                return True

        document.status = DocumentStatus.statements_pending
        document.processing_progress_json = None
        document.statement_extraction_task_id = celery_task_id
        document.statement_extraction_lease_expires_at = now + timedelta(
            seconds=lease_seconds
        )
        checkpoint_expires_at = now + checkpoint_retention
        await self._renew_processing_checkpoint_expiries(
            document_id=document_id,
            expected_generation_id=expected_generation_id,
            expires_at=checkpoint_expires_at,
        )
        await self.session.flush()
        return True

    async def renew_statement_extraction_task(
        self,
        *,
        document_id: UUID,
        expected_generation_id: UUID,
        celery_task_id: str,
        lease_seconds: int,
        checkpoint_retention: timedelta = timedelta(hours=24),
    ) -> bool:
        """Extend the matching live task lease; False means ownership was lost."""

        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive.")
        if checkpoint_retention <= timedelta(0):
            raise ValueError("checkpoint_retention must be positive.")
        now = datetime.now(UTC)
        result = await self.session.execute(
            update(Document)
            .where(
                Document.id == document_id,
                Document.pipeline_generation_id == expected_generation_id,
                Document.status == DocumentStatus.statements_pending,
                Document.statement_extraction_task_id == celery_task_id,
                Document.statement_extraction_lease_expires_at > now,
            )
            .values(
                statement_extraction_lease_expires_at=now
                + timedelta(seconds=lease_seconds)
            )
        )
        if dml_rowcount(result) != 1:
            return False
        await self._renew_processing_checkpoint_expiries(
            document_id=document_id,
            expected_generation_id=expected_generation_id,
            expires_at=now + checkpoint_retention,
        )
        return True

    async def release_statement_extraction_task(
        self,
        *,
        document_id: UUID,
        expected_generation_id: UUID,
        celery_task_id: str,
    ) -> None:
        """Release only the matching task lease after settlement."""

        await self.session.execute(
            update(Document)
            .where(
                Document.id == document_id,
                Document.pipeline_generation_id == expected_generation_id,
                Document.statement_extraction_task_id == celery_task_id,
            )
            .values(
                statement_extraction_task_id=None,
                statement_extraction_lease_expires_at=None,
            )
        )

    async def mark_statement_extraction_pending_if_resumable(
        self,
        document_id: UUID,
        *,
        expected_generation_id: UUID,
        extraction_config_reference: dict[str, object],
    ) -> Document | None:
        """Atomically start or reopen statement extraction.

        Returns None unless the document is OCR-ready or statement-failed;
        raises an invariant error if the database reports an update but reload
        fails.
        """

        document = await self.require_current_generation(
            document_id=document_id,
            expected_generation_id=expected_generation_id,
            lock=True,
        )
        if document.status == DocumentStatus.statements_pending:
            admitted = document.statement_extraction_config_reference_json
            if admitted is None:
                raise DocumentPipelineStateInvariantError(
                    "Pending statement work has no admitted extraction reference."
                )
            return document
        if document.status not in {
            DocumentStatus.ocr_ready,
            DocumentStatus.statement_failed,
        }:
            return None
        document.status = DocumentStatus.statements_pending
        document.processing_progress_json = None
        document.statement_extraction_config_reference_json = dict(
            extraction_config_reference
        )
        await self.session.flush()
        return document

    async def mark_ocr_pending_if_retryable(self, document_id: UUID) -> Document | None:
        """Atomically admit an uploaded PDF, failed retry, or OCR repair."""

        source_pdf_exists = exists().where(
            DocumentArtifact.document_id == document_id,
            DocumentArtifact.source_pdf.is_not(None),
        )
        legacy_pdf_line_index_is_fully_absent = exists().where(
            DocumentArtifact.document_id == document_id,
            DocumentArtifact.pdf_line_index_json.is_(None),
            DocumentArtifact.pdf_line_index_version.is_(None),
        )
        complete_older_pdf_line_index = exists().where(
            DocumentArtifact.document_id == document_id,
            DocumentArtifact.pdf_line_index_json.is_not(None),
            DocumentArtifact.pdf_line_index_version.is_not(None),
            DocumentArtifact.pdf_line_index_version < PDF_LINE_INDEX_VERSION,
        )
        result = await self.session.execute(
            update(Document)
            .where(
                Document.id == document_id,
                source_pdf_exists,
                or_(
                    Document.status == DocumentStatus.uploaded,
                    Document.status == DocumentStatus.failed,
                    and_(
                        Document.status.in_(_PRE_PDF_LINE_INDEX_OCR_REPAIR_STATUSES),
                        or_(
                            legacy_pdf_line_index_is_fully_absent,
                            complete_older_pdf_line_index,
                        ),
                    ),
                ),
            )
            .values(
                status=DocumentStatus.ocr_pending,
                processing_progress_json=None,
                statement_extraction_task_id=None,
                statement_extraction_lease_expires_at=None,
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
        expected_generation_id: UUID,
        progress: DocumentProcessingProgress | None,
        expected_task_id: str | None = None,
    ) -> None:
        """Update pipeline progress without hydrating an unused document."""

        conditions = [
            Document.id == document_id,
            Document.pipeline_generation_id == expected_generation_id,
        ]
        if expected_task_id is not None:
            now = datetime.now(UTC)
            conditions.extend(
                [
                    Document.status == DocumentStatus.statements_pending,
                    Document.statement_extraction_task_id == expected_task_id,
                    Document.statement_extraction_lease_expires_at > now,
                ]
            )
        result = await self.session.execute(
            update(Document)
            .where(*conditions)
            .values(
                processing_progress_json=(
                    progress.model_dump(mode="json") if progress is not None else None
                )
            )
        )
        if dml_rowcount(result) == 0:
            await self.require_statement_extraction_owner(
                document_id=document_id,
                expected_generation_id=expected_generation_id,
                expected_task_id=expected_task_id,
            )
            raise DocumentPipelineStateInvariantError(
                f"Document {document_id} generation-fenced progress update reported "
                "no row after the generation was verified."
            )

    async def store_ocr_success(
        self,
        *,
        document_id: UUID,
        expected_generation_id: UUID,
        source: AlignmentSourceSnapshot,
        pdf_line_index: PdfLineIndex,
        status: DocumentStatus = DocumentStatus.ocr_ready,
    ) -> Document:
        """Store OCR success and invalidate outputs derived from older OCR.

        Replacing OCR invalidates statements, chunks, and alignment pages because
        their offsets and geometry refer to the previous artifact revision.
        """

        document = await self.require_current_generation(
            document_id=document_id,
            expected_generation_id=expected_generation_id,
            lock=True,
        )

        if not await DocumentArtifactRepository(
            self.session
        ).store_ocr_success_artifact_if_generation_current(
            document_id=document_id,
            expected_generation_id=expected_generation_id,
            source=source,
            pdf_line_index=pdf_line_index,
        ):
            raise OcrPublicationSourceStaleError(
                f"OCR output for document {document_id} could not claim its "
                "current generation and immutable source PDF."
            )
        document.status = status
        document.processing_progress_json = None
        document.statement_extraction_protocol = None
        _clear_statement_extraction_lease(document)
        _clear_rag_generation(document)
        from app.ingestion.document_metadata import invalidate_document_metadata

        await invalidate_document_metadata(self.session, document)
        # OCR replacement invalidates every downstream artifact keyed by OCR text
        # or geometry.
        await StatementIndexRepository(self.session).delete_for_document(
            document_id=document_id
        )
        await self.session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        await self.session.execute(
            delete(DocumentAlignmentPage).where(
                DocumentAlignmentPage.document_id == document_id
            )
        )
        await self.session.flush()
        await self.session.refresh(document)
        return document

    async def store_statement_success(
        self,
        *,
        document_id: UUID,
        expected_generation_id: UUID,
        app_resolved_statements: AppResolvedStatements,
        ocr_markdown: str,
        expected_ocr_revision: int,
        expected_task_id: str | None = None,
        actual_protocols: tuple[ApiProtocol, ...] = (),
        status: DocumentStatus = DocumentStatus.chunks_pending,
    ) -> Document:
        """Store statements only if they match the current OCR artifact.

        On success, stale chunks are removed because chunking depends on the
        statement index. The source claim and destructive writes share the
        caller's transaction.
        """

        document = await self.require_statement_extraction_owner(
            document_id=document_id,
            expected_generation_id=expected_generation_id,
            expected_task_id=expected_task_id,
            lock=True,
        )
        # Keep final publication strict even though an accepted pending
        # republish failure can make another same-source attempt lose this gate;
        # manual recovery is documented in app/document_pipeline/README.md.
        if document.status != DocumentStatus.statements_pending:
            raise StatementPublicationStateStaleError(
                f"Statement output for document {document_id} cannot publish from "
                f"status {document.status}."
            )
        if not await self._claim_statement_publication_source(
            document_id=document_id,
            expected_ocr_revision=expected_ocr_revision,
        ):
            await self._raise_statement_source_claim_failure(document_id)
        await StatementIndexRepository(self.session).publish_for_document(
            document_id=document_id,
            app_resolved_statements=app_resolved_statements,
            ocr_markdown=ocr_markdown,
        )
        document.statement_extraction_protocol = (
            _statement_extraction_protocol_provenance(actual_protocols)
        )
        await self.session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        await self.session.execute(
            delete(DocumentStatementExtractionCheckpoint).where(
                DocumentStatementExtractionCheckpoint.document_id == document_id,
                DocumentStatementExtractionCheckpoint.pipeline_generation_id
                == expected_generation_id,
            )
        )
        await self.session.execute(
            delete(DocumentTexSourceCheckpoint).where(
                DocumentTexSourceCheckpoint.document_id == document_id,
                DocumentTexSourceCheckpoint.pipeline_generation_id
                == expected_generation_id,
            )
        )
        document.status = status
        document.processing_progress_json = None
        _clear_statement_extraction_lease(document)
        _clear_rag_generation(document)
        await self.session.flush()
        await self.session.refresh(document)
        return document

    async def begin_fresh_pipeline_generation(
        self,
        document_id: UUID,
    ) -> UUID:
        """Atomically clear pipeline-derived state and establish a fresh lineage.

        The immutable source PDF, mutable annotated display copy, project links,
        exact arXiv identity, and historical chat anchors are outside the processing
        lineage and are intentionally preserved. Temporary source inputs are
        discarded; an admitted later statement job may re-fetch exact arXiv source.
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

        from app.ingestion.document_metadata import invalidate_document_metadata

        await invalidate_document_metadata(self.session, document)
        artifact = await self.session.get(DocumentArtifact, document_id)
        if artifact is not None:
            artifact.ocr_markdown = None
            artifact.ocr_blocks_json = None
            artifact.pdf_line_index_json = None
            artifact.pdf_line_index_version = None
            artifact.ocr_revision = 0

        await self.session.execute(
            delete(DocumentAlignmentPage).where(
                DocumentAlignmentPage.document_id == document_id
            )
        )
        await self.session.execute(
            delete(DocumentStatementExtractionCheckpoint).where(
                DocumentStatementExtractionCheckpoint.document_id == document_id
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
            delete(DocumentTexSourceCheckpoint).where(
                DocumentTexSourceCheckpoint.document_id == document_id
            )
        )

        new_generation_id = uuid4()
        document.pipeline_generation_id = new_generation_id
        document.status = DocumentStatus.uploaded
        document.processing_progress_json = None
        document.statement_extraction_protocol = None
        _clear_statement_extraction_lease(document)
        _clear_rag_generation(document)
        await self.session.flush()
        return new_generation_id

    async def _renew_processing_checkpoint_expiries(
        self,
        *,
        document_id: UUID,
        expected_generation_id: UUID,
        expires_at: datetime,
    ) -> None:
        for checkpoint_type in (
            DocumentStatementExtractionCheckpoint,
            DocumentTexSourceCheckpoint,
        ):
            await self.session.execute(
                update(checkpoint_type)
                .where(
                    checkpoint_type.document_id == document_id,
                    checkpoint_type.pipeline_generation_id == expected_generation_id,
                )
                .values(expires_at=expires_at)
            )

    async def _claim_statement_publication_source(
        self,
        *,
        document_id: UUID,
        expected_ocr_revision: int,
    ) -> bool:
        """Lock and validate the exact OCR revision used by statement output."""

        claimed_document_id = await self.session.scalar(
            select(DocumentArtifact.document_id)
            .where(
                DocumentArtifact.document_id == document_id,
                DocumentArtifact.ocr_revision == expected_ocr_revision,
                func.length(DocumentArtifact.source_pdf) > 0,
                _non_blank_ocr_markdown(),
                DocumentArtifact.ocr_blocks_json.is_not(None),
                DocumentArtifact.ocr_blocks_json != JSON.NULL,
            )
            .with_for_update()
        )
        return claimed_document_id is not None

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
            "current OCR revision."
        )


def _clear_rag_generation(document: Document) -> None:
    """Invalidate every RAG fence when an upstream source is replaced."""

    document.rag_indexing_state = None
    document.rag_indexing_run_token = None
    document.rag_embedding_plan_key = None


def _clear_statement_extraction_lease(document: Document) -> None:
    document.statement_extraction_task_id = None
    document.statement_extraction_lease_expires_at = None
    document.statement_extraction_config_reference_json = None


def _statement_extraction_protocol_provenance(
    actual_protocols: tuple[ApiProtocol, ...],
) -> StatementExtractionProtocolProvenance | None:
    """Collapse the closed actual protocol set into one durable scalar."""

    if actual_protocols == ():
        return None
    if actual_protocols == ("chat_completions",):
        return StatementExtractionProtocolProvenance.chat_completions
    if actual_protocols == ("responses",):
        return StatementExtractionProtocolProvenance.responses
    if actual_protocols == ("chat_completions", "responses"):
        return StatementExtractionProtocolProvenance.mixed
    raise ValueError("Actual extraction protocols must be a deterministic closed set.")


async def begin_fresh_pipeline_generation(
    session: AsyncSession,
    document_id: UUID,
) -> UUID:
    """Internal transaction-scoped entry point for a destructive fresh lineage."""

    return await DocumentPipelineStateService(session).begin_fresh_pipeline_generation(
        document_id,
    )
