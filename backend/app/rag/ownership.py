"""Durable admission and execution fencing for document-scoped RAG work."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
import hashlib
import json
from uuid import UUID, uuid4

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.db.results import dml_rowcount
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.models import Document, DocumentArtifact
from app.rag.drafts import RagIndexingResult
from app.rag.models import DocumentChunk
from doc_processing.layout.artifacts.pdf_line_index import PDF_LINE_INDEX_VERSION


class RAGAdmissionOutcome(StrEnum):
    admitted = "admitted"
    joined = "joined"
    already_complete = "already_complete"
    resumed = "resumed"


class RAGOwnershipLostError(RuntimeError):
    """Raised when a stale RAG worker attempts a fenced write."""


class RAGPlanMismatchError(RuntimeError):
    """Raised when a resumed source generation produces a different plan."""


class RAGAuthorityInvariantError(RuntimeError):
    """Raised when canonical RAG authority state is internally malformed."""


class RAGTaskIdentityConflictError(RAGAuthorityInvariantError):
    """Raised when one RAG generation is associated with two Celery tasks."""


@dataclass(frozen=True, slots=True)
class RAGWorkAdmission:
    document: Document
    outcome: RAGAdmissionOutcome
    run_token: UUID
    pipeline_generation_id: UUID


@dataclass(frozen=True, slots=True)
class RAGDispatchReservation:
    document_id: UUID
    pipeline_generation_id: UUID
    run_token: UUID
    dispatch_token: UUID
    admitted_request_id: str | None


@dataclass(frozen=True, slots=True)
class RAGExecutionFence:
    document_id: UUID
    pipeline_generation_id: UUID
    run_token: UUID
    owner_task_id: str


@dataclass(frozen=True, slots=True)
class RAGLeasePolicy:
    """Timeout policy used by durable RAG admission and worker heartbeats."""

    duration: timedelta

    @classmethod
    def from_settings(cls, settings: Settings) -> RAGLeasePolicy:
        return cls(
            duration=timedelta(seconds=settings.rag_task_time_limit_seconds + 60)
        )


def rag_plan_sha256(result: RagIndexingResult) -> str:
    """Fingerprint the source, chunker contract, and full deterministic plan."""

    payload = result.model_dump(mode="json")
    for chunk in payload["chunks"]:
        chunk.pop("embedding", None)
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class RAGWorkRepository:
    """Own the single current RAG generation stored on a document row.

    Leases use application UTC and last longer than the configured Celery hard
    limit. Workers renew at every committed embedding boundary, so takeover can
    never occur while a healthy task is still within its allowed execution.
    """

    def __init__(
        self,
        session: AsyncSession,
        lease_policy: RAGLeasePolicy,
    ) -> None:
        self.session = session
        self.lease_policy = lease_policy

    @property
    def lease_duration(self) -> timedelta:
        return self.lease_policy.duration

    def _lease_expiry(self) -> datetime:
        return datetime.now(UTC) + self.lease_duration

    async def admit(
        self,
        document_id: UUID,
        *,
        request_id: str | None,
        allow_prepared_handoff: bool = False,
        require_ready_artifact: bool = True,
        force_reindex: bool = False,
        expected_pipeline_generation_id: UUID | None = None,
    ) -> RAGWorkAdmission | None:
        """Atomically admit, join, complete-fast-path, or resume current work."""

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
        if document.rag_indexing_state in {
            RAGIndexingState.queued,
            RAGIndexingState.active,
        }:
            require_live_rag_authority(document)
        artifact = await self.session.get(DocumentArtifact, document_id)
        if artifact is None or (
            require_ready_artifact and not _artifact_is_rag_ready(artifact)
        ):
            return None
        source = _artifact_source(artifact)
        now = datetime.now(UTC)
        source_matches = _document_source(document) == source

        if (
            not force_reindex
            and source_matches
            and document.rag_indexing_state == RAGIndexingState.completed
        ):
            return RAGWorkAdmission(
                document=document,
                outcome=RAGAdmissionOutcome.already_complete,
                run_token=_required_run_token(document),
                pipeline_generation_id=document.pipeline_generation_id,
            )

        if source_matches and document.rag_indexing_state in {
            RAGIndexingState.queued,
            RAGIndexingState.active,
        }:
            lease = document.rag_indexing_lease_expires_at
            if lease is not None and _as_utc(lease) > now:
                return RAGWorkAdmission(
                    document=document,
                    outcome=RAGAdmissionOutcome.joined,
                    run_token=_required_run_token(document),
                    pipeline_generation_id=document.pipeline_generation_id,
                )

        resumable = source_matches and document.rag_indexing_state in {
            RAGIndexingState.interrupted,
            RAGIndexingState.queued,
            RAGIndexingState.active,
        }
        if not resumable and document.status == DocumentStatus.indexed:
            # Pre-authority indexed rows do not retain a deterministic chunk-plan
            # digest, so source hashes and vector counts cannot prove equivalence.
            return None

        allowed_statuses = {
            DocumentStatus.ocr_ready,
            DocumentStatus.indexing_failed,
        }
        if allow_prepared_handoff:
            allowed_statuses.update(
                {DocumentStatus.statements_ready, DocumentStatus.chunks_pending}
            )
        if force_reindex:
            allowed_statuses.add(DocumentStatus.indexed)
        failed_resume = (
            not source_matches and document.status == DocumentStatus.indexing_failed
        )
        if not resumable and document.status not in allowed_statuses:
            return None

        token = uuid4()
        old_token = document.rag_indexing_run_token
        old_state = document.rag_indexing_state
        token_matches = (
            Document.rag_indexing_run_token.is_(None)
            if old_token is None
            else Document.rag_indexing_run_token == old_token
        )
        state_matches = (
            Document.rag_indexing_state.is_(None)
            if old_state is None
            else Document.rag_indexing_state == old_state
        )
        claim = await self.session.execute(
            update(Document)
            .where(
                Document.id == document_id,
                Document.status == document.status,
                token_matches,
                state_matches,
            )
            .values(
                status=DocumentStatus.chunks_pending,
                rag_indexing_state=RAGIndexingState.queued,
                rag_indexing_run_token=token,
                rag_indexing_owner_task_id=None,
                rag_indexing_celery_task_id=None,
                rag_indexing_dispatch_token=None,
                rag_indexing_request_id=request_id,
                rag_indexing_source_ocr_markdown_sha256=source[0],
                rag_indexing_source_ocr_blocks_sha256=source[1],
                rag_indexing_source_pdf_sha256=source[2],
                rag_indexing_plan_sha256=(
                    document.rag_indexing_plan_sha256
                    if resumable and not force_reindex
                    else None
                ),
                rag_indexing_lease_expires_at=self._lease_expiry(),
            )
        )
        if dml_rowcount(claim) != 1:
            self.session.expire(document)
            return await self.admit(
                document_id,
                request_id=request_id,
                allow_prepared_handoff=allow_prepared_handoff,
                require_ready_artifact=require_ready_artifact,
                force_reindex=force_reindex,
                expected_pipeline_generation_id=expected_pipeline_generation_id,
            )
        if not source_matches or force_reindex:
            # Checkpoints belong to the source/plan fence and cannot cross it.
            await self.session.execute(
                delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        await self.session.refresh(document)
        return RAGWorkAdmission(
            document=document,
            outcome=(
                RAGAdmissionOutcome.resumed
                if resumable or failed_resume
                else RAGAdmissionOutcome.admitted
            ),
            run_token=token,
            pipeline_generation_id=document.pipeline_generation_id,
        )

    async def reserve_dispatch(
        self, document_id: UUID
    ) -> RAGDispatchReservation | None:
        """Reserve publication of the one queued task before touching Celery."""

        dispatch_token = uuid4()
        row = (
            await self.session.execute(
                update(Document)
                .where(
                    Document.id == document_id,
                    Document.rag_indexing_state == RAGIndexingState.queued,
                    Document.rag_indexing_dispatch_token.is_(None),
                    Document.rag_indexing_run_token.is_not(None),
                    Document.rag_indexing_lease_expires_at.is_not(None),
                )
                .values(
                    rag_indexing_dispatch_token=dispatch_token,
                    rag_indexing_lease_expires_at=self._lease_expiry(),
                )
                .returning(
                    Document.pipeline_generation_id,
                    Document.rag_indexing_run_token,
                    Document.rag_indexing_request_id,
                )
            )
        ).one_or_none()
        if row is None:
            await self._raise_if_malformed_live_generation(document_id)
            return None
        pipeline_generation_id = row[0]
        run_token = row[1]
        if run_token is None:
            raise RAGAuthorityInvariantError(
                f"Document {document_id} dispatch reservation is missing "
                "rag_indexing_run_token."
            )
        return RAGDispatchReservation(
            document_id=document_id,
            pipeline_generation_id=pipeline_generation_id,
            run_token=run_token,
            dispatch_token=dispatch_token,
            admitted_request_id=row[2],
        )

    async def attach_dispatched_task(
        self,
        *,
        reservation: RAGDispatchReservation,
        celery_task_id: str,
    ) -> None:
        result = await self.session.execute(
            update(Document)
            .where(
                Document.id == reservation.document_id,
                Document.pipeline_generation_id == reservation.pipeline_generation_id,
                Document.rag_indexing_run_token == reservation.run_token,
                Document.rag_indexing_dispatch_token == reservation.dispatch_token,
                Document.rag_indexing_state.in_(
                    (RAGIndexingState.queued, RAGIndexingState.active)
                ),
                Document.rag_indexing_lease_expires_at.is_not(None),
                (Document.rag_indexing_celery_task_id.is_(None))
                | (Document.rag_indexing_celery_task_id == celery_task_id),
            )
            .values(rag_indexing_celery_task_id=celery_task_id)
        )
        if dml_rowcount(result) == 1:
            return

        document = await self.session.get(Document, reservation.document_id)
        if (
            document is not None
            and document.rag_indexing_run_token == reservation.run_token
        ):
            self._raise_if_task_identity_conflicts(document, celery_task_id)
            if document.rag_indexing_celery_task_id == celery_task_id:
                return
        await self._raise_if_malformed_live_generation(reservation.document_id)
        raise RAGOwnershipLostError(
            f"RAG dispatch reservation {reservation.dispatch_token} no longer owns "
            f"generation {reservation.run_token}."
        )

    async def dispatch_failed(
        self,
        *,
        reservation: RAGDispatchReservation,
    ) -> bool:
        result = await self.session.execute(
            update(Document)
            .where(
                Document.id == reservation.document_id,
                Document.pipeline_generation_id == reservation.pipeline_generation_id,
                Document.rag_indexing_run_token == reservation.run_token,
                Document.rag_indexing_dispatch_token == reservation.dispatch_token,
                Document.rag_indexing_state == RAGIndexingState.queued,
                Document.rag_indexing_lease_expires_at.is_not(None),
            )
            .values(
                status=DocumentStatus.indexing_failed,
                rag_indexing_state=RAGIndexingState.interrupted,
                rag_indexing_dispatch_token=None,
                rag_indexing_lease_expires_at=None,
            )
        )
        failed = dml_rowcount(result) == 1
        if not failed:
            await self._raise_if_malformed_live_generation(reservation.document_id)
        return failed

    async def claim(
        self,
        document_id: UUID,
        *,
        run_token: UUID,
        expected_pipeline_generation_id: UUID | None = None,
        owner_task_id: str,
        celery_task_id: str | None = None,
    ) -> bool:
        identity_predicates = (
            ()
            if celery_task_id is None
            else (
                (Document.rag_indexing_celery_task_id.is_(None))
                | (Document.rag_indexing_celery_task_id == celery_task_id),
            )
        )
        generation_predicates = (
            ()
            if expected_pipeline_generation_id is None
            else (Document.pipeline_generation_id == expected_pipeline_generation_id,)
        )
        result = await self.session.execute(
            update(Document)
            .where(
                Document.id == document_id,
                *generation_predicates,
                Document.rag_indexing_run_token == run_token,
                Document.rag_indexing_state == RAGIndexingState.queued,
                Document.rag_indexing_lease_expires_at.is_not(None),
                *identity_predicates,
            )
            .values(
                status=DocumentStatus.indexing_pending,
                rag_indexing_state=RAGIndexingState.active,
                rag_indexing_owner_task_id=owner_task_id,
                rag_indexing_celery_task_id=(
                    Document.rag_indexing_celery_task_id
                    if celery_task_id is None
                    else celery_task_id
                ),
                rag_indexing_lease_expires_at=self._lease_expiry(),
            )
        )
        claimed = dml_rowcount(result) == 1
        if not claimed:
            document = await self.session.get(Document, document_id)
            if document is not None and document.rag_indexing_run_token == run_token:
                self._raise_if_task_identity_conflicts(document, celery_task_id)
            await self._raise_if_malformed_live_generation(document_id)
        return claimed

    async def heartbeat(
        self,
        *,
        fence: RAGExecutionFence,
    ) -> None:
        result = await self.session.execute(
            update(Document)
            .where(*_owner_predicates(fence))
            .values(rag_indexing_lease_expires_at=self._lease_expiry())
        )
        if dml_rowcount(result) != 1:
            await self._raise_if_malformed_live_generation(fence.document_id)
            raise RAGOwnershipLostError(
                f"RAG worker {fence.owner_task_id} no longer owns generation "
                f"{fence.run_token}."
            )

    async def claim_plan(
        self,
        *,
        fence: RAGExecutionFence,
        plan_sha256: str,
    ) -> None:
        previous_plan = await self.session.scalar(
            select(Document.rag_indexing_plan_sha256).where(*_owner_predicates(fence))
        )
        result = await self.session.execute(
            update(Document)
            .where(
                *_owner_predicates(fence),
                (Document.rag_indexing_plan_sha256.is_(None))
                | (Document.rag_indexing_plan_sha256 == plan_sha256),
            )
            .values(
                rag_indexing_plan_sha256=plan_sha256,
                rag_indexing_lease_expires_at=self._lease_expiry(),
            )
        )
        if dml_rowcount(result) != 1:
            persisted_plan = await self.session.scalar(
                select(Document.rag_indexing_plan_sha256).where(
                    *_owner_predicates(fence)
                )
            )
            if persisted_plan is not None and persisted_plan != plan_sha256:
                raise RAGPlanMismatchError(
                    f"RAG generation {fence.run_token} changed its deterministic plan."
                )
            await self._raise_if_malformed_live_generation(fence.document_id)
            raise RAGOwnershipLostError(
                f"RAG generation {fence.run_token} lost ownership or changed its plan."
            )
        if previous_plan is None:
            # A checkpoint without a persisted plan predates this authority and
            # has no trustworthy source/plan provenance. Rebuild it once.
            await self.session.execute(
                delete(DocumentChunk).where(
                    DocumentChunk.document_id == fence.document_id
                )
            )

    async def complete(
        self,
        *,
        fence: RAGExecutionFence,
    ) -> None:
        result = await self.session.execute(
            update(Document)
            .where(*_owner_predicates(fence))
            .values(
                status=DocumentStatus.indexed,
                processing_progress_json=None,
                rag_indexing_state=RAGIndexingState.completed,
                rag_indexing_owner_task_id=None,
                rag_indexing_dispatch_token=None,
                rag_indexing_lease_expires_at=None,
            )
        )
        if dml_rowcount(result) != 1:
            await self._raise_if_malformed_live_generation(fence.document_id)
            raise RAGOwnershipLostError(
                f"RAG generation {fence.run_token} lost ownership before completion."
            )

    async def fail_if_owned(
        self,
        *,
        fence: RAGExecutionFence,
        discard_checkpoint: bool = False,
    ) -> bool:
        result = await self.session.execute(
            update(Document)
            .where(*_owner_predicates(fence))
            .values(
                status=DocumentStatus.indexing_failed,
                rag_indexing_state=RAGIndexingState.interrupted,
                rag_indexing_owner_task_id=None,
                rag_indexing_dispatch_token=None,
                rag_indexing_lease_expires_at=None,
                rag_indexing_plan_sha256=(
                    None if discard_checkpoint else Document.rag_indexing_plan_sha256
                ),
            )
        )
        owns_failure = dml_rowcount(result) == 1
        if not owns_failure:
            await self._raise_if_malformed_live_generation(fence.document_id)
        if owns_failure and discard_checkpoint:
            await self.session.execute(
                delete(DocumentChunk).where(
                    DocumentChunk.document_id == fence.document_id
                )
            )
        return owns_failure

    async def _raise_if_malformed_live_generation(self, document_id: UUID) -> None:
        document = await self.session.get(Document, document_id)
        if document is not None and document.rag_indexing_state in {
            RAGIndexingState.queued,
            RAGIndexingState.active,
        }:
            require_live_rag_authority(document)

    @staticmethod
    def _raise_if_task_identity_conflicts(
        document: Document,
        celery_task_id: str | None,
    ) -> None:
        persisted_task_id = document.rag_indexing_celery_task_id
        if (
            celery_task_id is not None
            and persisted_task_id is not None
            and persisted_task_id != celery_task_id
        ):
            raise RAGTaskIdentityConflictError(
                f"RAG generation {document.rag_indexing_run_token} for document "
                f"{document.id} already belongs to Celery task "
                f"{persisted_task_id!r}, not {celery_task_id!r}."
            )


def _owner_predicates(fence: RAGExecutionFence):
    return (
        Document.id == fence.document_id,
        Document.pipeline_generation_id == fence.pipeline_generation_id,
        Document.rag_indexing_run_token == fence.run_token,
        Document.rag_indexing_state == RAGIndexingState.active,
        Document.rag_indexing_owner_task_id == fence.owner_task_id,
        Document.rag_indexing_lease_expires_at.is_not(None),
    )


def _artifact_is_rag_ready(artifact: DocumentArtifact | None) -> bool:
    return bool(
        artifact is not None
        and artifact.source_pdf
        and artifact.source_pdf_sha256
        and artifact.ocr_markdown is not None
        and artifact.ocr_markdown_sha256 is not None
        and artifact.ocr_blocks_json is not None
        and artifact.ocr_blocks_sha256 is not None
        and artifact.pdf_line_index_json is not None
        and artifact.pdf_line_index_version == PDF_LINE_INDEX_VERSION
        and artifact.pdf_line_index_source_pdf_sha256 == artifact.source_pdf_sha256
    )


def _artifact_source(
    artifact: DocumentArtifact,
) -> tuple[str | None, str | None, str | None]:
    return (
        artifact.ocr_markdown_sha256,
        artifact.ocr_blocks_sha256,
        artifact.source_pdf_sha256,
    )


def _document_source(document: Document) -> tuple[str | None, str | None, str | None]:
    return (
        document.rag_indexing_source_ocr_markdown_sha256,
        document.rag_indexing_source_ocr_blocks_sha256,
        document.rag_indexing_source_pdf_sha256,
    )


def _required_run_token(document: Document) -> UUID:
    token = document.rag_indexing_run_token
    if token is None:
        raise RAGAuthorityInvariantError(
            f"Document {document.id} canonical RAG state is missing "
            "rag_indexing_run_token."
        )
    return token


def require_live_rag_authority(document: Document) -> None:
    """Fail loudly when a queued or active generation lacks its authority."""

    _required_run_token(document)
    if document.rag_indexing_lease_expires_at is None:
        raise RAGAuthorityInvariantError(
            f"Document {document.id} canonical {document.rag_indexing_state} RAG "
            "state is missing rag_indexing_lease_expires_at."
        )


def _as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
