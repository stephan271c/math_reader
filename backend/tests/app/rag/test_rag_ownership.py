from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select
from app.core.config import get_settings
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.models import Document
from app.documents.serialization.documents import serialize_document
from app.document_pipeline.tasks import process_document_rag
from app.observability.contracts import CorrelationSnapshot
from app.observability.pipeline import PipelineTaskOutcome
from app.rag.models import DocumentChunk
from app.rag.indexing import RAGIndexingService
from app.rag.ownership import (
    RAGAdmissionOutcome,
    RAGAuthorityInvariantError,
    RAGExecutionFence,
    RAGLeasePolicy,
    RAGOwnershipLostError,
    RAGPlanMismatchError,
    RAGTaskIdentityConflictError,
    RAGWorkRepository,
)
from app.rag.repository import (
    RAGCheckpointProgress,
    RAGCheckpointProgressReader,
    RAGCheckpointRepository,
    RAGIndexingCheckpointMismatchError,
)
from tests.app.factories import AppTestFactory
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime


def _lease_policy() -> RAGLeasePolicy:
    return RAGLeasePolicy.from_settings(get_settings())


def _work_repository(session) -> RAGWorkRepository:
    return RAGWorkRepository(session, _lease_policy())


async def _failed_ready_document(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
):
    _, document_id = await app_factory.create_project_with_ocr_document(
        source_pdf=pdf_bytes
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.indexing_failed
        await session.commit()
    return document_id


async def test_checkpoint_progress_read_does_not_require_lease_policy(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await _failed_ready_document(app_factory, session_factory, pdf_bytes)
    document_without_chunks = await _failed_ready_document(
        app_factory,
        session_factory,
        pdf_bytes,
    )
    async with session_factory() as session:
        session.add_all(
            [
                DocumentChunk(
                    document_id=document_id,
                    chunk_id="pending",
                    text="Pending",
                    search_text="pending",
                    embedding=None,
                ),
                DocumentChunk(
                    document_id=document_id,
                    chunk_id="complete",
                    text="Complete",
                    search_text="complete",
                    embedding=[1.0, 0.0],
                ),
            ]
        )
        await session.commit()

    async with session_factory() as session:
        progress = await RAGCheckpointProgressReader(session).progress_by_document_ids(
            [document_id, document_without_chunks]
        )

    assert progress == {
        document_id: RAGCheckpointProgress(completed=1, total=2),
        document_without_chunks: RAGCheckpointProgress(completed=0, total=0),
    }


async def test_one_generation_has_one_live_owner(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await _failed_ready_document(app_factory, session_factory, pdf_bytes)
    async with session_factory() as session:
        admission = await _work_repository(session).admit(
            document_id, request_id="request-one"
        )
        assert admission is not None
        assert admission.document.rag_indexing_lease_expires_at is not None
        await session.commit()

    async with session_factory() as session:
        joined = await _work_repository(session).admit(
            document_id, request_id="request-two"
        )
        assert joined is not None
        assert joined.outcome == RAGAdmissionOutcome.joined
        assert joined.run_token == admission.run_token
        first_claim = await _work_repository(session).claim(
            document_id,
            run_token=admission.run_token,
            owner_task_id="task-one",
        )
        await session.commit()
    async with session_factory() as session:
        duplicate_claim = await _work_repository(session).claim(
            document_id,
            run_token=admission.run_token,
            owner_task_id="task-two",
        )
        await session.commit()

    assert first_claim is True
    assert duplicate_claim is False


async def test_reservations_and_fences_are_document_scoped(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document_a = await _failed_ready_document(app_factory, session_factory, pdf_bytes)
    document_b = await _failed_ready_document(app_factory, session_factory, pdf_bytes)

    async with session_factory() as session:
        repository = _work_repository(session)
        admission_a = await repository.admit(document_a, request_id="request-a")
        admission_b = await repository.admit(document_b, request_id="request-b")
        assert admission_a is not None
        assert admission_b is not None
        reservation_a = await repository.reserve_dispatch(document_a)
        assert reservation_a is not None
        assert reservation_a.document_id == document_a
        await repository.attach_dispatched_task(
            reservation=reservation_a,
            celery_task_id="task-a",
        )
        assert await repository.claim(
            document_a,
            run_token=admission_a.run_token,
            owner_task_id="owner-a",
            celery_task_id="task-a",
        )
        fence_a = RAGExecutionFence(
            document_id=document_a,
            pipeline_generation_id=admission_a.pipeline_generation_id,
            run_token=admission_a.run_token,
            owner_task_id="owner-a",
        )
        await repository.heartbeat(fence=fence_a)
        await repository.complete(fence=fence_a)
        await session.commit()

    async with session_factory() as session:
        persisted_a = await session.get(Document, document_a)
        persisted_b = await session.get(Document, document_b)
        assert persisted_a is not None
        assert persisted_b is not None
        assert persisted_a.rag_indexing_state == RAGIndexingState.completed
        assert persisted_a.rag_indexing_celery_task_id == "task-a"
        assert persisted_b.rag_indexing_state == RAGIndexingState.queued
        assert persisted_b.rag_indexing_run_token == admission_b.run_token
        assert persisted_b.rag_indexing_celery_task_id is None


async def test_worker_claim_identity_makes_late_dispatch_attachment_idempotent(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await _failed_ready_document(app_factory, session_factory, pdf_bytes)
    async with session_factory() as session:
        repository = _work_repository(session)
        admission = await repository.admit(document_id, request_id=None)
        assert admission is not None
        reservation = await repository.reserve_dispatch(document_id)
        assert reservation is not None
        await session.commit()

    async with session_factory() as session:
        repository = _work_repository(session)
        assert await repository.claim(
            document_id,
            run_token=admission.run_token,
            owner_task_id="task-a",
            celery_task_id="task-a",
        )
        await session.commit()

    async with session_factory() as session:
        await _work_repository(session).attach_dispatched_task(
            reservation=reservation,
            celery_task_id="task-a",
        )
        await session.commit()

    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    assert document.rag_indexing_state == RAGIndexingState.active
    assert document.rag_indexing_owner_task_id == "task-a"
    assert document.rag_indexing_celery_task_id == "task-a"


async def test_completed_worker_identity_makes_late_attachment_idempotent(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await _failed_ready_document(app_factory, session_factory, pdf_bytes)
    async with session_factory() as session:
        repository = _work_repository(session)
        admission = await repository.admit(document_id, request_id=None)
        assert admission is not None
        reservation = await repository.reserve_dispatch(document_id)
        assert reservation is not None
        assert await repository.claim(
            document_id,
            run_token=admission.run_token,
            owner_task_id="task-a",
            celery_task_id="task-a",
        )
        await repository.complete(
            fence=RAGExecutionFence(
                document_id=document_id,
                pipeline_generation_id=admission.pipeline_generation_id,
                run_token=admission.run_token,
                owner_task_id="task-a",
            )
        )
        await session.commit()

    async with session_factory() as session:
        await _work_repository(session).attach_dispatched_task(
            reservation=reservation,
            celery_task_id="task-a",
        )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    assert document.rag_indexing_state == RAGIndexingState.completed
    assert document.rag_indexing_celery_task_id == "task-a"


@pytest.mark.parametrize("worker_claims_first", [False, True])
async def test_rag_task_identity_conflict_never_overwrites_durable_identity(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    worker_claims_first: bool,
) -> None:
    document_id = await _failed_ready_document(app_factory, session_factory, pdf_bytes)
    async with session_factory() as session:
        repository = _work_repository(session)
        admission = await repository.admit(document_id, request_id=None)
        assert admission is not None
        reservation = await repository.reserve_dispatch(document_id)
        assert reservation is not None
        if worker_claims_first:
            assert await repository.claim(
                document_id,
                run_token=admission.run_token,
                owner_task_id="task-a",
                celery_task_id="task-a",
            )
        else:
            await repository.attach_dispatched_task(
                reservation=reservation,
                celery_task_id="task-a",
            )
        await session.commit()

    async with session_factory() as session:
        repository = _work_repository(session)
        with pytest.raises(RAGTaskIdentityConflictError, match="task-a.*task-b"):
            if worker_claims_first:
                await repository.attach_dispatched_task(
                    reservation=reservation,
                    celery_task_id="task-b",
                )
            else:
                await repository.claim(
                    document_id,
                    run_token=admission.run_token,
                    owner_task_id="task-b",
                    celery_task_id="task-b",
                )
        await session.rollback()

    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    assert document.rag_indexing_celery_task_id == "task-a"


@pytest.mark.parametrize("state", [RAGIndexingState.queued, RAGIndexingState.active])
@pytest.mark.parametrize(
    "missing_field",
    ["rag_indexing_run_token", "rag_indexing_lease_expires_at"],
)
async def test_malformed_live_authority_fails_at_ownership_and_serialization(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    state: RAGIndexingState,
    missing_field: str,
) -> None:
    document_id = await _failed_ready_document(app_factory, session_factory, pdf_bytes)
    async with session_factory() as session:
        repository = _work_repository(session)
        admission = await repository.admit(document_id, request_id=None)
        assert admission is not None
        reservation = None
        fence = None
        if state == RAGIndexingState.active:
            assert await repository.claim(
                document_id,
                run_token=admission.run_token,
                owner_task_id="owner",
            )
            fence = RAGExecutionFence(
                document_id=document_id,
                pipeline_generation_id=admission.pipeline_generation_id,
                run_token=admission.run_token,
                owner_task_id="owner",
            )
        else:
            reservation = await repository.reserve_dispatch(document_id)
            assert reservation is not None
        document = await session.get(Document, document_id)
        assert document is not None
        setattr(document, missing_field, None)
        await session.commit()

    message = rf"{document_id}.*{missing_field}"
    async with session_factory() as session:
        repository = _work_repository(session)
        with pytest.raises(RAGAuthorityInvariantError, match=message):
            await repository.reserve_dispatch(document_id)
        if fence is not None:
            with pytest.raises(RAGAuthorityInvariantError, match=message):
                await repository.heartbeat(fence=fence)
        else:
            assert reservation is not None
            with pytest.raises(RAGAuthorityInvariantError, match=message):
                await repository.attach_dispatched_task(
                    reservation=reservation,
                    celery_task_id="must-not-attach",
                )
        with pytest.raises(RAGAuthorityInvariantError, match=message):
            await repository.admit(document_id, request_id=None)
        document = await session.get(Document, document_id)
        assert document is not None
        with pytest.raises(RAGAuthorityInvariantError, match=message):
            serialize_document(document, [])


async def test_duplicate_worker_cannot_mutate_active_owner_checkpoint_or_progress(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await _failed_ready_document(app_factory, session_factory, pdf_bytes)
    initial_progress = {
        "phase": "indexing",
        "completed": 1,
        "total": 2,
        "unit": "chunks",
        "message": None,
    }
    async with session_factory() as session:
        admission = await _work_repository(session).admit(document_id, request_id=None)
        assert admission is not None
        assert await _work_repository(session).claim(
            document_id,
            run_token=admission.run_token,
            owner_task_id="active-owner",
        )
        document = await session.get(Document, document_id)
        assert document is not None
        document.processing_progress_json = initial_progress
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="checkpoint",
                text="Checkpoint",
                search_text="checkpoint",
                embedding=[1.0, 0.0],
            )
        )
        await session.commit()

    outcome = await process_document_rag(
        document_id,
        settings=get_settings(),
        lease_policy=_lease_policy(),
        session_factory=session_factory,
        embedding_runtime=StubEmbeddingRuntime(),
        correlation=CorrelationSnapshot(celery_task_id="duplicate-worker"),
        run_token=admission.run_token,
    )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        checkpoint = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
    assert outcome == PipelineTaskOutcome.SKIPPED
    assert document is not None
    assert document.rag_indexing_owner_task_id == "active-owner"
    assert document.processing_progress_json == initial_progress
    assert checkpoint is not None
    assert list(checkpoint.embedding) == [1.0, 0.0]


async def test_owner_success_wins_while_stale_failure_is_released_concurrently(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await _failed_ready_document(app_factory, session_factory, pdf_bytes)
    async with session_factory() as session:
        stale_admission = await _work_repository(session).admit(
            document_id,
            request_id=None,
        )
        assert stale_admission is not None
        assert await _work_repository(session).claim(
            document_id,
            run_token=stale_admission.run_token,
            owner_task_id="stale-owner",
        )
        document = await session.get(Document, document_id)
        assert document is not None
        document.rag_indexing_lease_expires_at = datetime.now(UTC) - timedelta(
            seconds=1
        )
        await session.commit()

    async with session_factory() as session:
        winner_admission = await _work_repository(session).admit(
            document_id,
            request_id="winner-request",
        )
        assert winner_admission is not None
        assert await _work_repository(session).claim(
            document_id,
            run_token=winner_admission.run_token,
            owner_task_id="winner",
        )
        await session.commit()

    winner_fence = RAGExecutionFence(
        document_id=document_id,
        pipeline_generation_id=winner_admission.pipeline_generation_id,
        run_token=winner_admission.run_token,
        owner_task_id="winner",
    )
    stale_fence = RAGExecutionFence(
        document_id=document_id,
        pipeline_generation_id=stale_admission.pipeline_generation_id,
        run_token=stale_admission.run_token,
        owner_task_id="stale-owner",
    )

    release_race = asyncio.Barrier(3)

    async def complete_as_owner() -> None:
        await release_race.wait()
        async with session_factory() as session:
            await _work_repository(session).complete(fence=winner_fence)
            await session.commit()

    async def fail_as_stale_task() -> bool:
        await release_race.wait()
        async with session_factory() as session:
            owns_failure = await _work_repository(session).fail_if_owned(
                fence=stale_fence
            )
            await session.commit()
            return owns_failure

    completion = asyncio.create_task(complete_as_owner())
    stale_failure_attempt = asyncio.create_task(fail_as_stale_task())
    await release_race.wait()
    _, stale_failure = await asyncio.gather(completion, stale_failure_attempt)

    async with session_factory() as session:
        stale_claim = await _work_repository(session).claim(
            document_id,
            run_token=stale_admission.run_token,
            owner_task_id="delayed-duplicate",
        )
        document = await session.get(Document, document_id)

    assert stale_claim is False
    assert stale_failure is False
    assert document is not None
    assert document.status == DocumentStatus.indexed
    assert document.rag_indexing_state == RAGIndexingState.completed


async def test_delayed_broker_duplicate_skips_without_mutating_completed_document(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await _failed_ready_document(app_factory, session_factory, pdf_bytes)
    async with session_factory() as session:
        admission = await _work_repository(session).admit(document_id, request_id=None)
        assert admission is not None
        assert await _work_repository(session).claim(
            document_id,
            run_token=admission.run_token,
            owner_task_id="winner",
        )
        winner_fence = RAGExecutionFence(
            document_id=document_id,
            pipeline_generation_id=admission.pipeline_generation_id,
            run_token=admission.run_token,
            owner_task_id="winner",
        )
        await _work_repository(session).complete(fence=winner_fence)
        document = await session.get(Document, document_id)
        assert document is not None
        document.processing_progress_json = {
            "phase": "indexing",
            "completed": 5,
            "total": 5,
            "unit": "chunks",
            "message": None,
        }
        await session.commit()

    outcome = await process_document_rag(
        document_id,
        settings=get_settings(),
        lease_policy=_lease_policy(),
        session_factory=session_factory,
        embedding_runtime=StubEmbeddingRuntime(),
        correlation=CorrelationSnapshot(celery_task_id="delayed-duplicate"),
        run_token=admission.run_token,
    )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert outcome == PipelineTaskOutcome.SKIPPED
    assert document is not None
    assert document.status == DocumentStatus.indexed
    assert document.processing_progress_json == {
        "phase": "indexing",
        "completed": 5,
        "total": 5,
        "unit": "chunks",
        "message": None,
    }


async def test_expired_owner_is_resumed_with_new_fence(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await _failed_ready_document(app_factory, session_factory, pdf_bytes)
    initial_progress = {
        "phase": "indexing",
        "completed": 0,
        "total": 1,
        "unit": "chunks",
        "message": None,
    }
    async with session_factory() as session:
        first = await _work_repository(session).admit(document_id, request_id=None)
        assert first is not None
        assert await _work_repository(session).claim(
            document_id,
            run_token=first.run_token,
            owner_task_id="lost-worker",
        )
        document = await session.get(Document, document_id)
        assert document is not None
        document.processing_progress_json = initial_progress
        document.rag_indexing_lease_expires_at = datetime.now(UTC) - timedelta(
            seconds=1
        )
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="checkpoint",
                text="Checkpoint",
                search_text="checkpoint",
                embedding=None,
            )
        )
        await session.commit()

    async with session_factory() as session:
        resumed = await _work_repository(session).admit(
            document_id, request_id="resume-request"
        )
        assert resumed is not None
        assert resumed.outcome == RAGAdmissionOutcome.resumed
        assert resumed.run_token != first.run_token
        assert await _work_repository(session).claim(
            document_id,
            run_token=resumed.run_token,
            owner_task_id="replacement-worker",
        )
        await session.commit()

    stale_fence = RAGExecutionFence(
        document_id=document_id,
        pipeline_generation_id=first.pipeline_generation_id,
        run_token=first.run_token,
        owner_task_id="lost-worker",
    )
    with pytest.raises(RAGOwnershipLostError):
        await RAGIndexingService(
            session_factory,
            settings=get_settings(),
            lease_policy=_lease_policy(),
            embedding_runtime=StubEmbeddingRuntime(),
        )._report_indexing_progress(
            completed=1,
            total=1,
            fence=stale_fence,
        )
    async with session_factory() as session:
        with pytest.raises(RAGOwnershipLostError):
            await RAGCheckpointRepository(
                session,
                _lease_policy(),
            ).store_chunk_embeddings(
                embeddings={"checkpoint": [1.0, 0.0]},
                fence=stale_fence,
            )
    async with session_factory() as session:
        with pytest.raises(RAGOwnershipLostError):
            await _work_repository(session).complete(fence=stale_fence)
    async with session_factory() as session:
        stale_failure = await _work_repository(session).fail_if_owned(fence=stale_fence)
    assert stale_failure is False

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        checkpoint = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
    assert document is not None
    assert document.rag_indexing_run_token == resumed.run_token
    assert document.rag_indexing_owner_task_id == "replacement-worker"
    assert document.processing_progress_json == initial_progress
    assert checkpoint is not None
    assert checkpoint.embedding is None


async def test_plan_mismatch_discards_checkpoint_before_next_resume(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await _failed_ready_document(app_factory, session_factory, pdf_bytes)
    async with session_factory() as session:
        admission = await _work_repository(session).admit(document_id, request_id=None)
        assert admission is not None
        repository = _work_repository(session)
        assert await repository.claim(
            document_id,
            run_token=admission.run_token,
            owner_task_id="owner",
        )
        fence = RAGExecutionFence(
            document_id=document_id,
            pipeline_generation_id=admission.pipeline_generation_id,
            run_token=admission.run_token,
            owner_task_id="owner",
        )
        await repository.claim_plan(
            fence=fence,
            plan_sha256="a" * 64,
        )
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="stale",
                text="stale",
                search_text="stale",
            )
        )
        await session.flush()
        with pytest.raises(RAGPlanMismatchError):
            await repository.claim_plan(
                fence=fence,
                plan_sha256="b" * 64,
            )
        assert await repository.fail_if_owned(
            fence=fence,
            discard_checkpoint=True,
        )
        await session.commit()

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        chunks = list(
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        )
    assert document is not None
    assert document.rag_indexing_plan_sha256 is None
    assert document.rag_indexing_state == RAGIndexingState.interrupted
    assert chunks == []


async def test_first_authoritative_plan_clears_pre_authority_checkpoint(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await _failed_ready_document(app_factory, session_factory, pdf_bytes)
    async with session_factory() as session:
        repository = _work_repository(session)
        admission = await repository.admit(document_id, request_id=None)
        assert admission is not None
        assert await repository.claim(
            document_id,
            run_token=admission.run_token,
            owner_task_id="owner",
        )
        fence = RAGExecutionFence(
            document_id=document_id,
            pipeline_generation_id=admission.pipeline_generation_id,
            run_token=admission.run_token,
            owner_task_id="owner",
        )
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="pre-authority",
                text="Pre-authority checkpoint",
                search_text="pre authority checkpoint",
            )
        )
        await session.flush()

        await repository.claim_plan(fence=fence, plan_sha256="a" * 64)
        await session.commit()

    async with session_factory() as session:
        chunks = list(
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        )
    assert chunks == []


async def test_worker_checkpoint_mismatch_executes_fenced_cleanup(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = await _failed_ready_document(app_factory, session_factory, pdf_bytes)
    async with session_factory() as session:
        admission = await _work_repository(session).admit(document_id, request_id=None)
        assert admission is not None
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="mismatched",
                text="mismatched",
                search_text="mismatched",
            )
        )
        await session.commit()

    class _MismatchedService:
        def __init__(
            self,
            _session_factory,
            *,
            settings,
            lease_policy,
            embedding_runtime,
        ) -> None:
            assert settings is not None
            assert lease_policy is not None
            assert embedding_runtime is not None

        async def run_rag_chunking(self, *, config, fence, correlation):
            del config, correlation
            assert fence == RAGExecutionFence(
                document_id=document_id,
                run_token=admission.run_token,
                owner_task_id="owner",
                pipeline_generation_id=admission.pipeline_generation_id,
            )
            raise RAGIndexingCheckpointMismatchError("plan changed")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.RAGIndexingService",
        _MismatchedService,
    )
    with pytest.raises(RAGIndexingCheckpointMismatchError, match="plan changed"):
        await process_document_rag(
            document_id,
            settings=get_settings(),
            lease_policy=_lease_policy(),
            session_factory=session_factory,
            embedding_runtime=StubEmbeddingRuntime(),
            correlation=CorrelationSnapshot(celery_task_id="owner"),
            run_token=admission.run_token,
        )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        chunks = list(
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        )
    assert document is not None
    assert document.status == DocumentStatus.indexing_failed
    assert document.rag_indexing_state == RAGIndexingState.interrupted
    assert document.rag_indexing_plan_sha256 is None
    assert chunks == []


async def test_expired_queued_generation_serializes_as_interrupted(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    document_id = await _failed_ready_document(app_factory, session_factory, pdf_bytes)
    async with session_factory() as session:
        admission = await _work_repository(session).admit(document_id, request_id=None)
        assert admission is not None
        document = admission.document
        document.rag_indexing_lease_expires_at = datetime.now(UTC) - timedelta(
            seconds=1
        )
        await session.commit()

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        serialized = serialize_document(document, [])
    assert serialized.rag_indexing_state == RAGIndexingState.interrupted
