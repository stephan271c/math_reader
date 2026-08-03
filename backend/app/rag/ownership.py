"""Small, durable admission and generation fencing for resumable RAG work."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
import hashlib
import json
from uuid import UUID, uuid4

from sqlalchemy import delete, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import EmbeddingBackend, Settings
from app.db.results import dml_rowcount
from app.document_pipeline.state import embedding_progress
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.models import Document, DocumentArtifact
from app.rag.drafts import RagIndexingResult
from app.rag.models import DocumentChunk
from doc_processing.layout.artifacts.pdf_line_index import PDF_LINE_INDEX_VERSION


RAG_EMBEDDING_CACHE_VERSION = 1


class RAGAdmissionOutcome(StrEnum):
    admitted = "admitted"
    replaced = "replaced"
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
            RAGAdmissionOutcome.replaced,
            RAGAdmissionOutcome.resumed,
        }


@dataclass(frozen=True, slots=True)
class RAGExecutionFence:
    document_id: UUID
    pipeline_generation_id: UUID
    run_token: UUID


@dataclass(frozen=True, slots=True)
class RAGLeasePolicy:
    """Task deadline used for lazy hard-stop recovery, without heartbeats."""

    duration: timedelta

    @classmethod
    def from_settings(cls, settings: Settings) -> RAGLeasePolicy:
        return cls(duration=timedelta(seconds=settings.rag_task_time_limit_seconds))


def rag_embedding_plan_key(
    result: RagIndexingResult,
    *,
    model_name: str,
    backend: EmbeddingBackend,
    dimensions: int,
) -> str:
    """Identify deterministic chunks and the embedding contract they require."""

    payload = result.model_dump(mode="json")
    for chunk in payload["chunks"]:
        chunk.pop("embedding", None)
    encoded = json.dumps(
        {
            "cache_version": RAG_EMBEDDING_CACHE_VERSION,
            "embedding": {
                "backend": backend,
                "dimensions": dimensions,
                "model_name": model_name,
            },
            "result": payload,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class RAGWorkRepository:
    """Own one deadline-bounded RAG run and fence its durable writes."""

    def __init__(
        self,
        session: AsyncSession,
        lease_policy: RAGLeasePolicy | None = None,
    ) -> None:
        self.session = session
        self.lease_policy = lease_policy

    def _deadline(self) -> datetime:
        if self.lease_policy is None:
            raise RAGAuthorityInvariantError(
                "RAG admission requires a deadline policy."
            )
        return datetime.now(UTC) + self.lease_policy.duration

    async def admit(
        self,
        document_id: UUID,
        *,
        allow_prepared_handoff: bool = False,
        require_ready_artifact: bool = True,
        force_reindex: bool = False,
        expected_pipeline_generation_id: UUID | None = None,
    ) -> RAGWorkAdmission | None:
        """Admit new work, join live work, or lazily recover expired work."""

        document = await self.session.scalar(
            select(Document)
            .where(Document.id == document_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if document is None:
            return None
        if (
            expected_pipeline_generation_id is not None
            and document.pipeline_generation_id != expected_pipeline_generation_id
        ):
            return None

        artifact = await self.session.get(DocumentArtifact, document_id)
        if artifact is None or (
            require_ready_artifact and not _artifact_is_rag_ready(artifact)
        ):
            return None
        now = datetime.now(UTC)

        if (
            not force_reindex
            and document.rag_indexing_state == RAGIndexingState.completed
        ):
            return _admission(document, RAGAdmissionOutcome.already_complete)

        if not force_reindex and document.rag_indexing_state in {
            RAGIndexingState.queued,
            RAGIndexingState.active,
        }:
            require_live_rag_authority(document)
            deadline = document.rag_indexing_lease_expires_at
            assert deadline is not None
            if _as_utc(deadline) > now:
                return _admission(document, RAGAdmissionOutcome.joined)

        resumable = not force_reindex and document.rag_indexing_state in {
            RAGIndexingState.interrupted,
            RAGIndexingState.queued,
            RAGIndexingState.active,
        }
        if (
            not resumable
            and document.status == DocumentStatus.indexed
            and not force_reindex
        ):
            return None

        allowed_statuses = {DocumentStatus.ocr_ready, DocumentStatus.indexing_failed}
        if allow_prepared_handoff:
            allowed_statuses.update(
                {DocumentStatus.statements_ready, DocumentStatus.chunks_pending}
            )
        if force_reindex:
            allowed_statuses.update(
                {
                    DocumentStatus.chunks_pending,
                    DocumentStatus.indexing_pending,
                    DocumentStatus.indexed,
                }
            )
        if not resumable and document.status not in allowed_statuses:
            return None

        token = uuid4()
        preserve_checkpoint = resumable
        observed_state = document.rag_indexing_state
        observed_token = document.rag_indexing_run_token
        claim = await self.session.execute(
            update(Document)
            .where(
                Document.id == document_id,
                Document.pipeline_generation_id == document.pipeline_generation_id,
                Document.status == document.status,
                _nullable_equals(Document.rag_indexing_state, observed_state),
                _nullable_equals(Document.rag_indexing_run_token, observed_token),
            )
            .values(
                status=DocumentStatus.chunks_pending,
                rag_indexing_state=RAGIndexingState.queued,
                rag_indexing_run_token=token,
                rag_embedding_plan_key=(
                    document.rag_embedding_plan_key if preserve_checkpoint else None
                ),
                rag_indexing_lease_expires_at=self._deadline(),
                processing_progress_json=(
                    Document.processing_progress_json if preserve_checkpoint else None
                ),
            )
        )
        if dml_rowcount(claim) != 1:
            self.session.expire(document)
            current = await self.session.scalar(
                select(Document)
                .where(Document.id == document_id)
                .execution_options(populate_existing=True)
            )
            if (
                not force_reindex
                and current is not None
                and current.rag_indexing_state
                in {
                    RAGIndexingState.queued,
                    RAGIndexingState.active,
                }
            ):
                require_live_rag_authority(current)
                return _admission(current, RAGAdmissionOutcome.joined)
            return None
        if not preserve_checkpoint:
            await self.session.execute(
                delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        await self.session.refresh(document)
        return RAGWorkAdmission(
            document=document,
            outcome=(
                RAGAdmissionOutcome.replaced
                if force_reindex
                else (
                    RAGAdmissionOutcome.resumed
                    if resumable
                    else RAGAdmissionOutcome.admitted
                )
            ),
            run_token=token,
            pipeline_generation_id=document.pipeline_generation_id,
        )

    async def claim(
        self,
        document_id: UUID,
        *,
        run_token: UUID,
        expected_pipeline_generation_id: UUID | None = None,
        redelivered: bool = False,
    ) -> datetime | None:
        generation_predicates = (
            ()
            if expected_pipeline_generation_id is None
            else (Document.pipeline_generation_id == expected_pipeline_generation_id,)
        )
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
                *generation_predicates,
                Document.rag_indexing_run_token == run_token,
                *recovery_predicates,
                Document.rag_indexing_lease_expires_at.is_not(None),
            )
            .values(
                status=DocumentStatus.indexing_pending,
                rag_indexing_state=RAGIndexingState.active,
            )
            .returning(Document.rag_indexing_lease_expires_at)
        )
        return result.scalar_one_or_none()

    async def interrupt_if_current(self, *, fence: RAGExecutionFence) -> bool:
        """Mark queued or active work interrupted after publication/task failure."""

        result = await self.session.execute(
            update(Document)
            .where(
                Document.id == fence.document_id,
                Document.pipeline_generation_id == fence.pipeline_generation_id,
                Document.rag_indexing_run_token == fence.run_token,
                Document.rag_indexing_state.in_(
                    (RAGIndexingState.queued, RAGIndexingState.active)
                ),
            )
            .values(
                status=DocumentStatus.indexing_failed,
                rag_indexing_state=RAGIndexingState.interrupted,
                rag_indexing_lease_expires_at=None,
            )
        )
        return dml_rowcount(result) == 1

    async def claim_embedding_plan(
        self,
        *,
        fence: RAGExecutionFence,
        plan_key: str,
    ) -> None:
        current_key = await self.session.scalar(
            select(Document.rag_embedding_plan_key).where(*_fence_predicates(fence))
        )
        result = await self.session.execute(
            update(Document)
            .where(*_fence_predicates(fence))
            .values(rag_embedding_plan_key=plan_key)
        )
        if dml_rowcount(result) != 1:
            raise RAGOwnershipLostError(
                f"RAG run {fence.run_token} lost ownership before plan creation."
            )
        if current_key != plan_key:
            await self.session.execute(
                delete(DocumentChunk).where(
                    DocumentChunk.document_id == fence.document_id
                )
            )
            await self.session.execute(
                update(Document)
                .where(*_fence_predicates(fence))
                .values(processing_progress_json=None)
            )

    async def complete(self, *, fence: RAGExecutionFence) -> None:
        result = await self.session.execute(
            update(Document)
            .where(*_fence_predicates(fence))
            .values(
                status=DocumentStatus.indexed,
                processing_progress_json=None,
                rag_indexing_state=RAGIndexingState.completed,
                rag_indexing_lease_expires_at=None,
            )
        )
        if dml_rowcount(result) != 1:
            raise RAGOwnershipLostError(
                f"RAG run {fence.run_token} lost ownership before completion."
            )

    async def fail_if_owned(
        self,
        *,
        fence: RAGExecutionFence,
        discard_checkpoint: bool = False,
    ) -> bool:
        result = await self.session.execute(
            update(Document)
            .where(*_fence_predicates(fence))
            .values(
                status=DocumentStatus.indexing_failed,
                rag_indexing_state=RAGIndexingState.interrupted,
                rag_indexing_lease_expires_at=None,
                rag_embedding_plan_key=(
                    None if discard_checkpoint else Document.rag_embedding_plan_key
                ),
            )
        )
        owns_failure = dml_rowcount(result) == 1
        if owns_failure and discard_checkpoint:
            await self.session.execute(
                delete(DocumentChunk).where(
                    DocumentChunk.document_id == fence.document_id
                )
            )
        return owns_failure

    async def store_progress(
        self,
        *,
        fence: RAGExecutionFence,
        completed: int,
        total: int,
    ) -> None:
        result = await self.session.execute(
            update(Document)
            .where(*_fence_predicates(fence))
            .values(
                processing_progress_json=embedding_progress(
                    completed=completed, total=total
                ).model_dump(mode="json")
            )
        )
        if dml_rowcount(result) != 1:
            raise RAGOwnershipLostError(
                f"RAG run {fence.run_token} lost ownership while saving progress."
            )


def _fence_predicates(fence: RAGExecutionFence):
    return (
        Document.id == fence.document_id,
        Document.pipeline_generation_id == fence.pipeline_generation_id,
        Document.rag_indexing_run_token == fence.run_token,
        Document.rag_indexing_state == RAGIndexingState.active,
    )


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


def require_live_rag_authority(document: Document) -> None:
    _required_run_token(document)
    if document.rag_indexing_lease_expires_at is None:
        raise RAGAuthorityInvariantError(
            f"Document {document.id} live RAG state is missing its fixed deadline."
        )


def _as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _nullable_equals(column, value):
    return column.is_(None) if value is None else column == value
