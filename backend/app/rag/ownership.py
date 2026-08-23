"""Small, durable admission and generation fencing for resumable RAG work."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
from uuid import UUID, uuid4

from sqlalchemy import delete, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import EmbeddingBackend
from app.db.results import dml_rowcount
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.models import Document, DocumentArtifact
from app.rag.drafts import RagIndexingResult
from app.rag.models import DocumentChunk
from doc_processing.layout.artifacts.pdf_line_index import PDF_LINE_INDEX_VERSION


RAG_EMBEDDING_CACHE_VERSION = 2


class RAGAdmissionOutcome(StrEnum):
    admitted = "admitted"
    joined = "joined"
    already_complete = "already_complete"
    resumed = "resumed"


class RAGOwnershipLostError(RuntimeError):
    """Raised when an obsolete RAG run attempts a fenced write."""


class RAGAuthorityInvariantError(RuntimeError):
    """Raised when canonical RAG authority state is internally malformed."""


@dataclass(frozen=True, slots=True)
class RAGWorkAdmission:
    document: Document
    outcome: RAGAdmissionOutcome
    run_token: UUID
    pipeline_generation_id: UUID

    @property
    def should_dispatch(self) -> bool:
        return self.outcome in {
            RAGAdmissionOutcome.admitted,
            RAGAdmissionOutcome.joined,
            RAGAdmissionOutcome.resumed,
        }


@dataclass(frozen=True, slots=True)
class RAGExecutionFence:
    document_id: UUID
    pipeline_generation_id: UUID
    run_token: UUID


@dataclass(frozen=True, slots=True)
class RAGCheckpointFence:
    """Exact generation, run, and embedding plan owning checkpoint rows."""

    document_id: UUID
    pipeline_generation_id: UUID
    run_token: UUID
    embedding_plan_key: str

    @property
    def execution(self) -> RAGExecutionFence:
        return RAGExecutionFence(
            document_id=self.document_id,
            pipeline_generation_id=self.pipeline_generation_id,
            run_token=self.run_token,
        )


def rag_embedding_plan_key(
    result: RagIndexingResult,
    *,
    model_name: str,
    backend: EmbeddingBackend,
    dimensions: int,
) -> str:
    """Identify deterministic chunks and the embedding contract they require."""

    encoded = json.dumps(
        {
            "cache_version": RAG_EMBEDDING_CACHE_VERSION,
            "embedding": {
                "backend": backend,
                "dimensions": dimensions,
                "model_name": model_name,
            },
            "source": {
                "document_id": str(result.document_id),
                "ocr_revision": result.ocr_revision,
            },
            "chunker": {
                "version": result.chunker.version,
                "config": {
                    "max_chars": result.chunker.config.max_chars,
                    "min_chunk_chars": result.chunker.config.min_chunk_chars,
                },
            },
            "chunks": [
                {
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "search_text": chunk.search_text,
                    "markdown_start_offset": chunk.markdown_start_offset,
                    "markdown_end_offset": chunk.markdown_end_offset,
                    "statement_part_memberships": [
                        membership.model_dump(mode="json")
                        for membership in chunk.statement_part_memberships
                    ],
                }
                for chunk in result.chunks
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class RAGWorkRepository:
    """Admit RAG work and fence every durable mutation by its current token."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def admit_prepared_handoff(
        self,
        document_id: UUID,
        *,
        expected_generation_id: UUID,
    ) -> RAGWorkAdmission | None:
        """Idempotently admit the automatic statement-to-RAG handoff."""

        document = await self._lock_document(document_id)
        if (
            document is None
            or document.pipeline_generation_id != expected_generation_id
        ):
            return None
        artifact = await self.session.get(DocumentArtifact, document_id)
        if not _artifact_is_rag_ready(artifact):
            return None
        if document.rag_indexing_state == RAGIndexingState.completed:
            return _admission(document, RAGAdmissionOutcome.already_complete)
        if document.rag_indexing_state in {
            RAGIndexingState.queued,
            RAGIndexingState.active,
        }:
            _required_run_token(document)
            return _admission(document, RAGAdmissionOutcome.joined)
        if document.rag_indexing_state is not None or document.status not in {
            DocumentStatus.statements_ready,
            DocumentStatus.chunks_pending,
        }:
            return None

        document.status = DocumentStatus.chunks_pending
        document.rag_indexing_state = RAGIndexingState.queued
        document.rag_indexing_run_token = uuid4()
        document.rag_embedding_plan_key = None
        document.processing_progress_json = None
        await self.session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        await self.session.flush()
        return _admission(document, RAGAdmissionOutcome.admitted)

    async def resume(self, document_id: UUID) -> RAGWorkAdmission | None:
        """Explicitly replace recoverable work while preserving checkpoints."""

        document = await self._lock_document(document_id)
        if document is None:
            return None
        artifact = await self.session.get(DocumentArtifact, document_id)
        if not _artifact_is_rag_ready(artifact):
            return None
        if document.rag_indexing_state not in {
            RAGIndexingState.queued,
            RAGIndexingState.active,
            RAGIndexingState.interrupted,
        }:
            return None
        document.status = DocumentStatus.chunks_pending
        document.rag_indexing_state = RAGIndexingState.queued
        document.rag_indexing_run_token = uuid4()
        await self.session.flush()
        return _admission(document, RAGAdmissionOutcome.resumed)

    async def _lock_document(self, document_id: UUID) -> Document | None:
        return await self.session.scalar(
            select(Document)
            .where(Document.id == document_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )

    async def claim(
        self,
        document_id: UUID,
        *,
        run_token: UUID,
        expected_generation_id: UUID,
        redelivered: bool = False,
    ) -> bool:
        recovery_predicates = (
            (
                or_(
                    Document.rag_indexing_state == RAGIndexingState.queued,
                    Document.rag_indexing_state == RAGIndexingState.active,
                ),
            )
            if redelivered
            else (Document.rag_indexing_state == RAGIndexingState.queued,)
        )
        result = await self.session.execute(
            update(Document)
            .where(
                Document.id == document_id,
                Document.pipeline_generation_id == expected_generation_id,
                Document.rag_indexing_run_token == run_token,
                *recovery_predicates,
            )
            .values(
                status=DocumentStatus.indexing_pending,
                rag_indexing_state=RAGIndexingState.active,
            )
        )
        return dml_rowcount(result) == 1

    async def interrupt_if_current(self, *, fence: RAGExecutionFence) -> bool:
        """Mark queued or active work interrupted after publication/task failure."""

        document = await self._lock_document(fence.document_id)
        if document is None or not _matches_fence(
            document, fence, states={RAGIndexingState.queued, RAGIndexingState.active}
        ):
            return False
        document.status = DocumentStatus.indexing_failed
        document.rag_indexing_state = RAGIndexingState.interrupted
        await self.session.flush()
        return True

    async def lock_active(self, *, fence: RAGExecutionFence) -> Document:
        """Lock and validate the canonical owner before derived-row mutations."""

        document = await self.session.scalar(
            update(Document)
            .where(
                Document.id == fence.document_id,
                Document.pipeline_generation_id == fence.pipeline_generation_id,
                Document.rag_indexing_run_token == fence.run_token,
                Document.rag_indexing_state == RAGIndexingState.active,
            )
            .values(
                rag_indexing_run_token=fence.run_token,
            )
            .returning(Document)
            .execution_options(populate_existing=True)
        )
        if document is None:
            raise RAGOwnershipLostError(
                f"RAG run {fence.run_token} no longer owns active work."
            )
        return document

    async def claim_embedding_plan(
        self,
        *,
        fence: RAGExecutionFence,
        plan_key: str,
    ) -> RAGCheckpointFence:
        document = await self.lock_active(fence=fence)
        current_key = document.rag_embedding_plan_key
        document.rag_embedding_plan_key = plan_key
        if current_key != plan_key:
            await self.session.execute(
                delete(DocumentChunk).where(
                    DocumentChunk.document_id == fence.document_id
                )
            )
            document.processing_progress_json = None
        checkpoint_fence = RAGCheckpointFence(
            document_id=fence.document_id,
            pipeline_generation_id=fence.pipeline_generation_id,
            run_token=fence.run_token,
            embedding_plan_key=plan_key,
        )
        await self.session.flush()
        return checkpoint_fence

    async def complete(self, *, fence: RAGExecutionFence) -> None:
        document = await self.lock_active(fence=fence)
        document.status = DocumentStatus.indexed
        document.processing_progress_json = None
        document.rag_indexing_state = RAGIndexingState.completed
        await self.session.flush()

    async def fail_if_owned(
        self,
        *,
        fence: RAGExecutionFence,
        discard_checkpoint: bool = False,
    ) -> bool:
        document = await self._lock_document(fence.document_id)
        if document is None or not _matches_fence(
            document, fence, states={RAGIndexingState.active}
        ):
            return False
        document.status = DocumentStatus.indexing_failed
        document.rag_indexing_state = RAGIndexingState.interrupted
        if discard_checkpoint:
            document.rag_embedding_plan_key = None
            document.processing_progress_json = None
            await self.session.execute(
                delete(DocumentChunk).where(
                    DocumentChunk.document_id == fence.document_id
                )
            )
        await self.session.flush()
        return True

    async def lock_checkpoint(self, *, fence: RAGCheckpointFence) -> Document:
        document = await self.lock_active(fence=fence.execution)
        if document.rag_embedding_plan_key != fence.embedding_plan_key:
            raise RAGOwnershipLostError(
                f"RAG embedding plan {fence.embedding_plan_key} is no longer current."
            )
        return document


def _admission(document: Document, outcome: RAGAdmissionOutcome) -> RAGWorkAdmission:
    token = _required_run_token(document)
    return RAGWorkAdmission(
        document=document,
        outcome=outcome,
        run_token=token,
        pipeline_generation_id=document.pipeline_generation_id,
    )


def _artifact_is_rag_ready(artifact: DocumentArtifact | None) -> bool:
    return bool(
        artifact is not None
        and artifact.source_pdf
        and artifact.ocr_markdown is not None
        and artifact.ocr_blocks_json is not None
        and artifact.pdf_line_index_json is not None
        and artifact.pdf_line_index_version == PDF_LINE_INDEX_VERSION
    )


def _required_run_token(document: Document) -> UUID:
    token = document.rag_indexing_run_token
    if token is None:
        raise RAGAuthorityInvariantError(
            f"Document {document.id} canonical RAG state is missing a run token."
        )
    return token


def _matches_fence(
    document: Document,
    fence: RAGExecutionFence,
    *,
    states: set[RAGIndexingState],
) -> bool:
    return (
        document.pipeline_generation_id == fence.pipeline_generation_id
        and document.rag_indexing_run_token == fence.run_token
        and document.rag_indexing_state in states
    )
