from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
import logging
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from kombu.exceptions import OperationalError as KombuOperationalError
from sqlalchemy import select

from app.celery_app import celery_app
from app.core.config import get_settings
from app.document_pipeline.task_names import (
    DOCUMENT_OCR_TASK_NAME,
    DOCUMENT_PIPELINE_TASK_NAMES,
    DOCUMENT_RAG_TASK_NAME,
    DOCUMENT_STATEMENTS_TASK_NAME,
)
from app.document_pipeline.exceptions import DocumentPipelineDispatchError
from app.document_pipeline.state import StatementPublicationSourceStaleError
from app.documents.models import Document, DocumentArtifact
from app.documents.enums import DocumentStatus, RAGIndexingState
import app.document_pipeline.tasks as pipeline_tasks
from app.document_pipeline.flow import DocumentPipelineFlow, PipelinePhase
from app.document_pipeline.tasks import (
    process_document_ocr_task,
    process_document_rag,
    process_document_rag_task,
    process_document_statements,
    process_document_statements_task,
    build_celery_document_pipeline_publisher,
)
from app.ingestion.extraction_config_handoff import ExtractionConfigReference
from app.observability.contracts import CorrelationSnapshot
import app.observability.pipeline as pipeline
from app.observability.pipeline import RAG_RUN_TOKEN_HEADER
from app.rag.dispatch import DurableAdmittedRAGPhaseDispatcher
from app.rag.models import DocumentChunk
from app.rag.ownership import (
    RAGAuthorityInvariantError,
    RAGLeasePolicy,
    RAGOwnershipLostError,
    RAGTaskIdentityConflictError,
    RAGWorkRepository,
)
from app.rag.repository import RAGIndexingSourceStaleError
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime
from tests.app.observability.persistence_fakes import BrokenSessionFactory
from tests.ocr_fixtures import canonical_ocr_payload


def _rag_phase_dispatcher(session_factory):
    settings = pipeline_tasks.settings
    publisher = build_celery_document_pipeline_publisher(session_factory, settings)
    return DurableAdmittedRAGPhaseDispatcher(
        session_factory,
        lease_policy=RAGLeasePolicy.from_settings(settings),
        publisher=publisher,
    )


class _SuccessfulRAGPublisher:
    def __init__(self, *, celery_task_id: str = "published-rag-task") -> None:
        self.celery_task_id = celery_task_id
        self.published_run_token: UUID | None = None
        self.observed = False

    async def dispatch_rag(
        self,
        document_id: UUID,
        *,
        run_token: UUID,
        parent_request_id: str | None,
    ) -> pipeline.EnqueuedPipelineTask:
        self.published_run_token = run_token
        return pipeline.EnqueuedPipelineTask(
            pipeline_phase=PipelinePhase.RAG,
            document_id=document_id,
            celery_task_id=self.celery_task_id,
            parent_request_id=parent_request_id,
        )

    async def dispatch_statements(
        self, *args, **kwargs
    ) -> pipeline.EnqueuedPipelineTask:
        del args, kwargs
        raise AssertionError("Statement publication is not part of this continuation.")

    async def observe_enqueue_best_effort(
        self,
        dispatch: pipeline.EnqueuedPipelineTask,
    ) -> None:
        del dispatch
        self.observed = True


async def _continue_statement_to_rag(
    session_factory,
    *,
    document_id: UUID,
    publisher: _SuccessfulRAGPublisher,
) -> pipeline.PipelineTaskOutcome:
    dispatcher = DurableAdmittedRAGPhaseDispatcher(
        session_factory,
        lease_policy=RAGLeasePolicy.from_settings(pipeline_tasks.settings),
        publisher=publisher,
    )
    return await DocumentPipelineFlow(
        session_factory,
        publisher,
        dispatcher,
    ).continue_after(
        PipelinePhase.STATEMENT_EXTRACTION,
        document_id=document_id,
        correlation=CorrelationSnapshot(parent_request_id="automatic-handoff"),
    )


async def _seed_document(
    session_factory, document_id: UUID, *, status: DocumentStatus
) -> None:
    async with session_factory() as session:
        document = Document(
            id=document_id,
            title="Doc",
            original_filename="doc.pdf",
            file_size=15,
            checksum_sha256="a" * 64,
            status=status,
        )
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=b"%PDF-1.4 fake",
            ocr_markdown="# Parsed OCR",
            ocr_blocks_json=canonical_ocr_payload("Parsed OCR", index=1),
        )
        session.add(document)
        session.add(artifact)
        await session.commit()


async def test_celery_publisher_preserves_phase_payloads_when_observation_fails(
    session_factory,
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    def capture_ocr_task(*, args, queue, headers, task_id):
        del task_id
        captured["ocr_args"] = args
        captured["ocr_queue"] = queue
        captured["ocr_headers"] = headers
        return SimpleNamespace(id="ocr-task-id")

    def capture_statement_task(*, args, queue, headers, task_id):
        del task_id
        captured["statement_args"] = args
        captured["statement_queue"] = queue
        captured["statement_headers"] = headers
        return SimpleNamespace(id="statement-task-id")

    def capture_rag_task(*, args, queue, headers, task_id):
        del task_id
        captured["rag_args"] = args
        captured["rag_queue"] = queue
        captured["rag_headers"] = headers
        return SimpleNamespace(id="rag-task-id")

    async def fake_record_pipeline_enqueue_event(*args, **kwargs) -> None:
        raise RuntimeError("enqueue observation failed")

    monkeypatch.setattr(process_document_ocr_task, "apply_async", capture_ocr_task)
    monkeypatch.setattr(
        process_document_statements_task,
        "apply_async",
        capture_statement_task,
    )
    monkeypatch.setattr(
        pipeline,
        "async_record_pipeline_enqueue_event",
        fake_record_pipeline_enqueue_event,
    )

    document_id = uuid4()
    extraction_config_reference = ExtractionConfigReference.environment().to_task_arg()
    run_token = uuid4()
    publisher = build_celery_document_pipeline_publisher(
        session_factory, pipeline_tasks.settings
    )

    ocr_dispatch = await publisher.dispatch_ocr(
        document_id,
        extraction_config_reference,
        parent_request_id="req_parent",
    )
    statement_dispatch = await publisher.dispatch_statements(
        document_id,
        extraction_config_reference,
        force_refresh=True,
        parent_request_id="req_parent",
    )
    monkeypatch.setattr(process_document_rag_task, "apply_async", capture_rag_task)
    rag_dispatch = await publisher.dispatch_rag(
        document_id,
        run_token=run_token,
        parent_request_id="req_parent",
    )

    assert captured == {
        "ocr_args": [str(document_id), extraction_config_reference],
        "ocr_queue": "math_reader.ocr",
        "ocr_headers": {"parent_request_id": "req_parent"},
        "statement_args": [str(document_id), extraction_config_reference, True],
        "statement_queue": "math_reader.ocr",
        "statement_headers": {"parent_request_id": "req_parent"},
        "rag_args": [str(document_id)],
        "rag_queue": "math_reader.ocr",
        "rag_headers": {
            "parent_request_id": "req_parent",
            RAG_RUN_TOKEN_HEADER: str(run_token),
        },
    }
    assert ocr_dispatch.pipeline_phase == PipelinePhase.OCR
    assert statement_dispatch.pipeline_phase == PipelinePhase.STATEMENT_EXTRACTION
    assert rag_dispatch.pipeline_phase == PipelinePhase.RAG
    assert captured["rag_headers"] == {
        "parent_request_id": "req_parent",
        RAG_RUN_TOKEN_HEADER: str(run_token),
    }


async def test_rag_enqueue_mapping_failure_preserves_claimable_publication(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    document_id = await app_factory.create_statement_ready_document()
    captured_headers: dict[str, str] = {}
    captured_task_id: str | None = None

    def capture_rag_task(*, args, queue, headers, task_id):
        nonlocal captured_task_id
        del args, queue
        captured_headers.update(headers)
        captured_task_id = task_id
        return SimpleNamespace(id=None)

    def fail_event_mapping(self: CorrelationSnapshot) -> dict[str, object]:
        raise RuntimeError("enqueue correlation mapping failed")

    monkeypatch.setattr(process_document_rag_task, "apply_async", capture_rag_task)
    monkeypatch.setattr(
        CorrelationSnapshot,
        "to_event_db_kwargs",
        fail_event_mapping,
    )
    caplog.set_level(logging.WARNING, logger="app.document_pipeline.dispatch")

    dispatch = await _rag_phase_dispatcher(
        session_factory
    ).admit_prepared_handoff_and_dispatch(
        document_id,
        parent_request_id="req_parent",
    )

    assert dispatch is not None
    assert captured_task_id is not None
    assert dispatch.celery_task_id == captured_task_id
    run_token = UUID(captured_headers[RAG_RUN_TOKEN_HEADER])
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.rag_indexing_run_token == run_token
        assert document.rag_indexing_celery_task_id == captured_task_id
        assert await RAGWorkRepository(
            session,
            RAGLeasePolicy.from_settings(pipeline_tasks.settings),
        ).claim(
            document_id,
            run_token=run_token,
            owner_task_id=captured_task_id,
        )
    assert (
        f"Failed to observe published rag task {captured_task_id} enqueue."
        in caplog.text
    )
    assert "enqueue correlation mapping failed" in caplog.text


async def test_rag_observability_session_failure_preserves_attached_task_id(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = await app_factory.create_statement_ready_document()
    captured_task_id: str | None = None

    def capture_rag_task(*, args, queue, headers, task_id):
        nonlocal captured_task_id
        del args, queue, headers
        captured_task_id = task_id
        return SimpleNamespace(id=None)

    monkeypatch.setattr(process_document_rag_task, "apply_async", capture_rag_task)
    publisher = build_celery_document_pipeline_publisher(
        BrokenSessionFactory(),  # type: ignore[arg-type]
        pipeline_tasks.settings,
    )
    dispatcher = DurableAdmittedRAGPhaseDispatcher(
        session_factory,
        lease_policy=RAGLeasePolicy.from_settings(pipeline_tasks.settings),
        publisher=publisher,
    )

    dispatch = await dispatcher.admit_prepared_handoff_and_dispatch(
        document_id,
        parent_request_id=None,
    )

    assert dispatch is not None
    assert captured_task_id is not None
    assert dispatch.celery_task_id == captured_task_id
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.rag_indexing_celery_task_id == captured_task_id
        assert document.rag_indexing_run_token is not None
        assert document.rag_indexing_lease_expires_at is not None


async def test_rag_attachment_precedes_blocked_enqueue_observation(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = await app_factory.create_statement_ready_document()
    observation_started = asyncio.Event()
    release_observation = asyncio.Event()
    published_task_id: str | None = None

    def capture_rag_task(*, args, queue, headers, task_id):
        nonlocal published_task_id
        del args, queue, headers
        published_task_id = task_id
        return SimpleNamespace(id=None)

    async def block_enqueue_observation(**_kwargs) -> None:
        observation_started.set()
        await release_observation.wait()

    monkeypatch.setattr(process_document_rag_task, "apply_async", capture_rag_task)
    monkeypatch.setattr(
        pipeline,
        "async_record_pipeline_enqueue_event",
        block_enqueue_observation,
    )

    dispatch_task = asyncio.create_task(
        _rag_phase_dispatcher(session_factory).admit_prepared_handoff_and_dispatch(
            document_id,
            parent_request_id="req_parent",
        )
    )
    await asyncio.wait_for(observation_started.wait(), timeout=2)

    assert published_task_id is not None
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.rag_indexing_celery_task_id == published_task_id
        assert document.rag_indexing_run_token is not None
        assert await RAGWorkRepository(
            session,
            RAGLeasePolicy.from_settings(pipeline_tasks.settings),
        ).claim(
            document_id,
            run_token=document.rag_indexing_run_token,
            owner_task_id=published_task_id,
            celery_task_id=published_task_id,
        )
        await session.commit()

    release_observation.set()
    dispatch = await dispatch_task
    assert dispatch is not None
    assert dispatch.celery_task_id == published_task_id


async def test_rag_observation_cancellation_preserves_attached_task_identity(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = await app_factory.create_statement_ready_document()
    observation_started = asyncio.Event()
    published_task_id: str | None = None

    def capture_rag_task(*, args, queue, headers, task_id):
        nonlocal published_task_id
        del args, queue, headers
        published_task_id = task_id
        return SimpleNamespace(id=None)

    async def block_enqueue_observation(**_kwargs) -> None:
        observation_started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(process_document_rag_task, "apply_async", capture_rag_task)
    monkeypatch.setattr(
        pipeline,
        "async_record_pipeline_enqueue_event",
        block_enqueue_observation,
    )

    dispatch_task = asyncio.create_task(
        _rag_phase_dispatcher(session_factory).admit_prepared_handoff_and_dispatch(
            document_id,
            parent_request_id=None,
        )
    )
    await asyncio.wait_for(observation_started.wait(), timeout=2)
    dispatch_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await dispatch_task

    assert published_task_id is not None
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.rag_indexing_celery_task_id == published_task_id
        assert document.rag_indexing_run_token is not None
        assert await RAGWorkRepository(
            session,
            RAGLeasePolicy.from_settings(pipeline_tasks.settings),
        ).claim(
            document_id,
            run_token=document.rag_indexing_run_token,
            owner_task_id=published_task_id,
            celery_task_id=published_task_id,
        )


async def test_rag_attachment_settles_before_dispatch_cancellation_propagates(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = await app_factory.create_statement_ready_document()
    attachment_started = asyncio.Event()
    release_attachment = asyncio.Event()
    published_task_id: str | None = None
    original_attach = RAGWorkRepository.attach_dispatched_task

    def capture_rag_task(*, args, queue, headers, task_id):
        nonlocal published_task_id
        del args, queue, headers
        published_task_id = task_id
        return SimpleNamespace(id=None)

    async def pause_attachment(self, *, reservation, celery_task_id) -> None:
        await original_attach(
            self,
            reservation=reservation,
            celery_task_id=celery_task_id,
        )
        attachment_started.set()
        await release_attachment.wait()

    monkeypatch.setattr(process_document_rag_task, "apply_async", capture_rag_task)
    monkeypatch.setattr(
        RAGWorkRepository,
        "attach_dispatched_task",
        pause_attachment,
    )

    dispatch_task = asyncio.create_task(
        _rag_phase_dispatcher(session_factory).admit_prepared_handoff_and_dispatch(
            document_id,
            parent_request_id=None,
        )
    )
    await asyncio.wait_for(attachment_started.wait(), timeout=2)
    dispatch_task.cancel()
    await asyncio.sleep(0)
    assert not dispatch_task.done()
    dispatch_task.cancel()
    await asyncio.sleep(0)
    assert not dispatch_task.done()

    release_attachment.set()
    with pytest.raises(asyncio.CancelledError):
        await dispatch_task

    assert published_task_id is not None
    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    assert document.rag_indexing_celery_task_id == published_task_id


async def test_automatic_handoff_late_ownership_loss_preserves_newer_generation(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = await app_factory.create_statement_ready_document()
    publisher = _SuccessfulRAGPublisher()
    original_attach = RAGWorkRepository.attach_dispatched_task
    newer_authority: dict[str, object] = {}

    async def supersede_before_attachment(
        self,
        *,
        reservation,
        celery_task_id,
    ) -> None:
        async with session_factory() as session:
            document = await session.get(Document, document_id)
            assert document is not None
            document.rag_indexing_lease_expires_at = datetime.now(UTC) - timedelta(
                seconds=1
            )
            await session.commit()
        async with session_factory() as session:
            repository = RAGWorkRepository(session, pipeline_tasks.rag_lease_policy)
            admission = await repository.admit(
                document_id,
                request_id="newer-request",
                allow_prepared_handoff=True,
            )
            assert admission is not None
            newer_reservation = await repository.reserve_dispatch(document_id)
            assert newer_reservation is not None
            await original_attach(
                repository,
                reservation=newer_reservation,
                celery_task_id="newer-rag-task",
            )
            await session.commit()
            current = await session.get(Document, document_id)
            assert current is not None
            await session.refresh(current)
            newer_authority.update(
                status=current.status,
                state=current.rag_indexing_state,
                run_token=current.rag_indexing_run_token,
                task_id=current.rag_indexing_celery_task_id,
                dispatch_token=current.rag_indexing_dispatch_token,
                lease=current.rag_indexing_lease_expires_at,
            )
        await original_attach(
            self,
            reservation=reservation,
            celery_task_id=celery_task_id,
        )

    monkeypatch.setattr(
        RAGWorkRepository,
        "attach_dispatched_task",
        supersede_before_attachment,
    )

    with pytest.raises(RAGOwnershipLostError):
        await _continue_statement_to_rag(
            session_factory,
            document_id=document_id,
            publisher=publisher,
        )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert publisher.published_run_token is not None
    assert publisher.published_run_token != newer_authority["run_token"]
    assert publisher.observed is False
    assert document is not None
    assert document.status == newer_authority["status"] == DocumentStatus.chunks_pending
    assert document.rag_indexing_state == newer_authority["state"]
    assert document.rag_indexing_run_token == newer_authority["run_token"]
    assert document.rag_indexing_celery_task_id == newer_authority["task_id"]
    assert document.rag_indexing_dispatch_token == newer_authority["dispatch_token"]
    assert document.rag_indexing_lease_expires_at == newer_authority["lease"]


async def test_automatic_handoff_task_identity_conflict_preserves_both_identities(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = await app_factory.create_statement_ready_document()
    publisher = _SuccessfulRAGPublisher(celery_task_id="published-rag-task")
    original_attach = RAGWorkRepository.attach_dispatched_task
    durable_authority: dict[str, object] = {}

    async def install_conflicting_identity(
        self,
        *,
        reservation,
        celery_task_id,
    ) -> None:
        async with session_factory() as session:
            repository = RAGWorkRepository(session, pipeline_tasks.rag_lease_policy)
            await original_attach(
                repository,
                reservation=reservation,
                celery_task_id="current-rag-task",
            )
            await session.commit()
            current = await session.get(Document, document_id)
            assert current is not None
            await session.refresh(current)
            durable_authority.update(
                status=current.status,
                state=current.rag_indexing_state,
                run_token=current.rag_indexing_run_token,
                task_id=current.rag_indexing_celery_task_id,
                dispatch_token=current.rag_indexing_dispatch_token,
                lease=current.rag_indexing_lease_expires_at,
            )
        await original_attach(
            self,
            reservation=reservation,
            celery_task_id=celery_task_id,
        )

    monkeypatch.setattr(
        RAGWorkRepository,
        "attach_dispatched_task",
        install_conflicting_identity,
    )

    with pytest.raises(
        RAGTaskIdentityConflictError,
        match="current-rag-task.*published-rag-task",
    ):
        await _continue_statement_to_rag(
            session_factory,
            document_id=document_id,
            publisher=publisher,
        )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert publisher.celery_task_id == "published-rag-task"
    assert publisher.observed is False
    assert document is not None
    assert document.status == durable_authority["status"]
    assert document.rag_indexing_state == durable_authority["state"]
    assert document.rag_indexing_run_token == durable_authority["run_token"]
    assert document.rag_indexing_celery_task_id == durable_authority["task_id"]
    assert document.rag_indexing_celery_task_id == "current-rag-task"
    assert document.rag_indexing_dispatch_token == durable_authority["dispatch_token"]
    assert document.rag_indexing_lease_expires_at == durable_authority["lease"]


async def test_automatic_handoff_attachment_database_failure_preserves_authority(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = await app_factory.create_statement_ready_document()
    publisher = _SuccessfulRAGPublisher()

    async def fail_attachment(self, *, reservation, celery_task_id) -> None:
        del self, reservation, celery_task_id
        raise RuntimeError("attachment database unavailable")

    monkeypatch.setattr(
        RAGWorkRepository,
        "attach_dispatched_task",
        fail_attachment,
    )

    with pytest.raises(RuntimeError, match="attachment database unavailable"):
        await _continue_statement_to_rag(
            session_factory,
            document_id=document_id,
            publisher=publisher,
        )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert publisher.published_run_token is not None
    assert publisher.observed is False
    assert document is not None
    assert document.status == DocumentStatus.chunks_pending
    assert document.rag_indexing_state == RAGIndexingState.queued
    assert document.rag_indexing_run_token == publisher.published_run_token
    assert document.rag_indexing_celery_task_id is None
    assert document.rag_indexing_dispatch_token is not None
    assert document.rag_indexing_lease_expires_at is not None


async def test_automatic_handoff_skips_when_document_was_deleted(
    session_factory,
) -> None:
    publisher = _SuccessfulRAGPublisher()

    outcome = await _continue_statement_to_rag(
        session_factory,
        document_id=uuid4(),
        publisher=publisher,
    )

    assert outcome == pipeline.PipelineTaskOutcome.SKIPPED
    assert publisher.published_run_token is None
    assert publisher.observed is False


async def test_rag_publication_failure_compensates_and_revokes_claimability(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = await app_factory.create_statement_ready_document()

    def fail_rag_task(*, args, queue, headers, task_id):
        del args, queue, headers, task_id
        raise KombuOperationalError("Redis is unavailable")

    monkeypatch.setattr(process_document_rag_task, "apply_async", fail_rag_task)

    with pytest.raises(
        DocumentPipelineDispatchError,
        match="Document RAG task could not be dispatched",
    ):
        await _rag_phase_dispatcher(
            session_factory
        ).admit_prepared_handoff_and_dispatch(
            document_id,
            parent_request_id=None,
        )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        run_token = document.rag_indexing_run_token
        assert run_token is not None
        assert document.status == DocumentStatus.indexing_failed
        assert document.rag_indexing_state == RAGIndexingState.interrupted
        assert document.rag_indexing_dispatch_token is None
        assert document.rag_indexing_lease_expires_at is None
        assert not await RAGWorkRepository(
            session,
            RAGLeasePolicy.from_settings(pipeline_tasks.settings),
        ).claim(
            document_id,
            run_token=run_token,
            owner_task_id="unpublished-task",
        )


async def test_rag_compensation_failure_preserves_publication_exception(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    document_id = await app_factory.create_statement_ready_document()
    publication_error = ConnectionError("Redis is unavailable")
    compensation_attempts = 0

    class _FailingRAGPublisher:
        async def dispatch_rag(self, document_id, *, run_token, parent_request_id):
            del document_id, run_token, parent_request_id
            raise publication_error

        async def observe_enqueue_best_effort(self, dispatch) -> None:
            raise AssertionError(f"Failed publication cannot be observed: {dispatch}")

    async def fail_compensation(self, *, reservation):
        nonlocal compensation_attempts
        del self, reservation
        compensation_attempts += 1
        raise RuntimeError("compensation database unavailable")

    monkeypatch.setattr(RAGWorkRepository, "dispatch_failed", fail_compensation)
    caplog.set_level(logging.WARNING, logger="app.rag.dispatch")
    dispatcher = DurableAdmittedRAGPhaseDispatcher(
        session_factory,
        lease_policy=RAGLeasePolicy.from_settings(pipeline_tasks.settings),
        publisher=_FailingRAGPublisher(),
    )

    with pytest.raises(ConnectionError) as exc_info:
        await dispatcher.admit_prepared_handoff_and_dispatch(
            document_id,
            parent_request_id=None,
        )

    assert exc_info.value is publication_error
    assert compensation_attempts == 1
    assert f"Failed to record RAG dispatch failure for document {document_id}." in (
        caplog.text
    )
    assert "compensation database unavailable" in caplog.text


async def test_generic_rag_phase_admits_and_dispatches_the_durable_run_token(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = await app_factory.create_statement_ready_document()
    captured: dict[str, object] = {}

    def capture_rag_task(*, args, queue, headers, task_id):
        captured.update(args=args, queue=queue, headers=headers, task_id=task_id)
        return SimpleNamespace(id=None)

    async def capture_enqueue_event(
        *,
        enqueued_task,
        settings,
        session_factory,
        retry_attempt=None,
    ) -> None:
        captured["observed_task"] = enqueued_task
        captured["settings"] = settings
        captured["session_factory"] = session_factory
        captured["retry_attempt"] = retry_attempt

    monkeypatch.setattr(process_document_rag_task, "apply_async", capture_rag_task)
    monkeypatch.setattr(
        pipeline,
        "async_record_pipeline_enqueue_event",
        capture_enqueue_event,
    )

    dispatch = await _rag_phase_dispatcher(
        session_factory
    ).admit_prepared_handoff_and_dispatch(
        document_id,
        parent_request_id="req_parent",
    )

    assert dispatch is not None
    assert captured["args"] == [str(document_id)]
    assert captured["queue"] == "math_reader.ocr"
    headers = captured["headers"]
    assert isinstance(headers, dict)
    assert headers == {
        "parent_request_id": "req_parent",
        RAG_RUN_TOKEN_HEADER: headers[RAG_RUN_TOKEN_HEADER],
    }
    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    assert document.status == DocumentStatus.chunks_pending
    assert document.rag_indexing_state == RAGIndexingState.queued
    assert str(document.rag_indexing_run_token) == headers[RAG_RUN_TOKEN_HEADER]
    assert document.rag_indexing_celery_task_id == captured["task_id"]
    assert captured["observed_task"] is dispatch
    assert captured["settings"] is pipeline_tasks.settings
    assert captured["session_factory"] is session_factory
    assert captured["retry_attempt"] is None


async def test_generic_rag_phase_joins_inflight_work_without_duplicate_dispatch(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = await app_factory.create_statement_ready_document()
    dispatch_count = 0

    def capture_rag_task(*, args, queue, headers, task_id):
        nonlocal dispatch_count
        del args, queue, headers, task_id
        dispatch_count += 1
        return SimpleNamespace(id="rag-task-id")

    async def ignore_enqueue_event(*args, **kwargs) -> None:
        return None

    monkeypatch.setattr(process_document_rag_task, "apply_async", capture_rag_task)
    monkeypatch.setattr(
        pipeline,
        "async_record_pipeline_enqueue_event",
        ignore_enqueue_event,
    )

    first = await _rag_phase_dispatcher(
        session_factory
    ).admit_prepared_handoff_and_dispatch(
        document_id,
        parent_request_id=None,
    )
    second = await _rag_phase_dispatcher(
        session_factory
    ).admit_prepared_handoff_and_dispatch(
        document_id,
        parent_request_id=None,
    )

    assert first is not None
    assert second is None
    assert dispatch_count == 1


async def test_celery_publisher_requires_statement_config(
    session_factory,
) -> None:
    with pytest.raises(
        ValueError,
        match="Statement extraction requires an extraction config reference.",
    ):
        await build_celery_document_pipeline_publisher(
            session_factory, pipeline_tasks.settings
        ).dispatch_statements(
            uuid4(),
            None,  # type: ignore[arg-type]
            force_refresh=False,
            parent_request_id=None,
        )


def test_document_pipeline_task_names_are_registered_without_legacy_names() -> None:
    assert process_document_ocr_task.name == DOCUMENT_OCR_TASK_NAME
    assert process_document_statements_task.name == DOCUMENT_STATEMENTS_TASK_NAME
    assert process_document_rag_task.name == DOCUMENT_RAG_TASK_NAME

    for task_name in DOCUMENT_PIPELINE_TASK_NAMES:
        assert task_name in celery_app.tasks
        assert celery_app.conf.task_routes[task_name] == {"queue": "math_reader.ocr"}

    assert "app.ingestion.tasks.process_document_ocr_task" not in celery_app.tasks
    assert (
        "app.ingestion.tasks.process_document_statements_task" not in celery_app.tasks
    )
    assert "app.rag.tasks.process_document_rag_task" not in celery_app.tasks

    routed_document_pipeline_tasks = {
        task_name
        for task_name in celery_app.conf.task_routes
        if task_name.endswith(
            (
                "process_document_ocr_task",
                "process_document_statements_task",
                "process_document_rag_task",
            )
        )
    }
    assert routed_document_pipeline_tasks == set(DOCUMENT_PIPELINE_TASK_NAMES)


def test_pipeline_tasks_use_dedicated_time_limits() -> None:
    settings = get_settings()

    assert (
        process_document_statements_task.soft_time_limit
        == settings.statement_task_soft_time_limit_seconds
    )
    assert (
        process_document_statements_task.time_limit
        == settings.statement_task_time_limit_seconds
    )
    assert (
        process_document_rag_task.soft_time_limit
        == settings.rag_task_soft_time_limit_seconds
    )
    assert process_document_rag_task.time_limit == settings.rag_task_time_limit_seconds


@pytest.mark.parametrize(
    ("task", "runner_name", "phase", "extra_args"),
    [
        pytest.param(
            process_document_ocr_task,
            "_run_document_ocr_task",
            "ocr",
            ("reference",),
            id="ocr wrapper preserves lifecycle correlation",
        ),
        pytest.param(
            process_document_statements_task,
            "_run_document_statements_task",
            "statement_extraction",
            ("reference", True),
            id="statement wrapper preserves lifecycle correlation and force refresh",
        ),
        pytest.param(
            process_document_rag_task,
            "_run_document_rag_task",
            "rag",
            (),
            id="rag wrapper preserves lifecycle correlation",
        ),
    ],
)
def test_process_document_task_wrappers_delegate_lifecycle_correlation_to_runners(
    monkeypatch,
    task,
    runner_name: str,
    phase: str,
    extra_args: tuple[object, ...],
) -> None:
    """Lifecycle wrappers catch lost task IDs, parent IDs, or runner args."""
    captured: dict[str, object] = {}

    async def fake_record_pipeline_lifecycle_event(**kwargs) -> None:
        return None

    async def fake_runner(*args, correlation: CorrelationSnapshot):
        captured["args"] = args
        captured["correlation"] = correlation
        return pipeline.PipelineTaskOutcome.COMPLETED

    monkeypatch.setattr(
        pipeline,
        "record_pipeline_lifecycle_event",
        fake_record_pipeline_lifecycle_event,
    )
    monkeypatch.setattr(pipeline_tasks, runner_name, fake_runner)

    document_id = str(uuid4())
    extraction_config_reference = {
        "kind": "database",
        "config_id": str(uuid4()),
    }
    resolved_extra_args = tuple(
        extraction_config_reference if arg == "reference" else arg for arg in extra_args
    )
    celery_task_id = f"{phase}-celery-task-id"
    task.push_request(
        id=celery_task_id,
        retries=1,
        headers={pipeline.PARENT_REQUEST_ID_HEADER: "req_parent"},
    )
    try:
        task.run(document_id, *resolved_extra_args)
    finally:
        task.pop_request()

    assert captured["args"] == (document_id, *resolved_extra_args)
    assert captured["correlation"] == CorrelationSnapshot(
        document_id=UUID(document_id),
        pipeline_phase=phase,
        celery_task_id=celery_task_id,
        parent_request_id="req_parent",
    )


async def test_run_document_rag_task_uses_task_scoped_session_factory(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory, document_id, status=DocumentStatus.statements_ready
    )
    captured: dict[str, object] = {"entries": 0, "exits": 0}

    @asynccontextmanager
    async def fake_context():
        captured["entries"] += 1
        try:
            yield session_factory
        finally:
            captured["exits"] += 1

    class _FakeService:
        def __init__(
            self, session_factory_arg, *, settings, lease_policy, embedding_runtime
        ) -> None:
            del settings, lease_policy, embedding_runtime
            captured["service_factory"] = session_factory_arg
            self.session_factory = session_factory_arg

        async def run_rag_chunking(self, *, config, fence, correlation):
            document_id = fence.document_id
            captured["document_id"] = document_id
            captured["config_type"] = type(config).__name__
            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                assert document is not None
                captured["status_when_service_called"] = document.status
            return {"rag_manifest": {"chunk_count": 0}, "chunks": []}

    monkeypatch.setattr(
        "app.document_pipeline.tasks.task_session_factory_context", fake_context
    )
    monkeypatch.setattr("app.document_pipeline.tasks.RAGIndexingService", _FakeService)

    await pipeline_tasks._run_document_rag_task(
        str(document_id),
        correlation=CorrelationSnapshot(document_id=document_id, pipeline_phase="rag"),
    )

    assert captured["entries"] == 1
    assert captured["exits"] == 1
    assert captured["service_factory"] is session_factory
    assert captured["document_id"] == document_id
    assert captured["config_type"] == "RAGChunkingConfig"
    assert captured["status_when_service_called"] == DocumentStatus.indexing_pending

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.indexing_pending


async def test_run_document_ocr_task_skips_flow_when_document_was_deleted(
    monkeypatch,
) -> None:
    """Deleted documents catch accidental continuation into statement extraction."""
    captured: dict[str, object] = {}
    session_factory = object()

    @asynccontextmanager
    async def fake_context():
        yield session_factory

    class _SkippedService:
        def __init__(self, session_factory_arg, *, settings, provider) -> None:
            del settings, provider
            captured["session_factory"] = session_factory_arg

        async def process_document(self, document_id: UUID, *, correlation):
            captured["document_id"] = document_id
            captured["correlation"] = correlation
            return pipeline.PipelineTaskOutcome.SKIPPED

    class _UnexpectedFlow:
        def __init__(self, session_factory_arg) -> None:
            raise AssertionError("OCR skip must not continue pipeline flow.")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.task_session_factory_context",
        fake_context,
    )
    monkeypatch.setattr(
        "app.document_pipeline.tasks.DocumentOcrService", _SkippedService
    )
    monkeypatch.setattr(
        "app.document_pipeline.tasks.DocumentPipelineFlow", _UnexpectedFlow
    )

    document_id = uuid4()
    correlation = CorrelationSnapshot(document_id=document_id, pipeline_phase="ocr")
    outcome = await pipeline_tasks._run_document_ocr_task(
        str(document_id),
        ExtractionConfigReference.environment().to_task_arg(),
        correlation=correlation,
    )

    assert outcome == pipeline.PipelineTaskOutcome.SKIPPED
    assert captured["session_factory"] is session_factory
    assert captured["document_id"] == document_id
    assert captured["correlation"] == correlation


async def test_process_document_statements_task_noops_when_document_was_deleted(
    session_factory,
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    class _UnexpectedFlow:
        def __init__(self, session_factory_arg) -> None:
            captured["flow_called"] = True

    monkeypatch.setattr(
        "app.document_pipeline.tasks.DocumentPipelineFlow",
        _UnexpectedFlow,
    )

    await process_document_statements(
        str(uuid4()),
        ExtractionConfigReference.database(uuid4()).to_task_arg(),
        settings=pipeline_tasks.settings,
        session_factory=session_factory,
    )

    assert captured == {}


async def test_stale_statement_completion_is_skipped_without_overwriting_newer_status(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id,
        status=DocumentStatus.ocr_ready,
    )

    class _StaleService:
        def __init__(self, session_factory_arg, *, settings) -> None:
            self.session_factory = session_factory_arg
            assert settings is pipeline_tasks.settings

        async def run_statement_extraction(self, *, document_id: UUID, **kwargs):
            del kwargs
            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                assert document is not None
                document.status = DocumentStatus.ocr_ready
                await session.commit()
            raise StatementPublicationSourceStaleError("older source snapshot")

    class _UnexpectedFlow:
        def __init__(self, session_factory_arg) -> None:
            del session_factory_arg
            raise AssertionError("Stale statement work must not continue the flow.")

    class _ConfigResolver:
        def __init__(self, session_factory_arg, *, settings) -> None:
            del session_factory_arg, settings

        async def resolve_task_reference(self, reference, *, document_id):
            del reference, document_id
            return SimpleNamespace(
                api_key="test-key",
                model="test-model",
                provider="openai",
                base_url="https://example.test/v1",
                chunk_limit=1000,
                reasoning_effort=None,
            )

    monkeypatch.setattr(
        "app.document_pipeline.tasks.StatementExtractionService", _StaleService
    )
    monkeypatch.setattr(
        "app.document_pipeline.tasks.ExtractionConfigResolver", _ConfigResolver
    )
    monkeypatch.setattr(
        "app.document_pipeline.tasks.DocumentPipelineFlow", _UnexpectedFlow
    )

    outcome = await process_document_statements(
        document_id,
        ExtractionConfigReference.environment().to_task_arg(),
        settings=pipeline_tasks.settings,
        session_factory=session_factory,
    )

    assert outcome == pipeline.PipelineTaskOutcome.SKIPPED
    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    assert document.status == DocumentStatus.ocr_ready


async def test_process_document_rag_task_marks_indexing_pending_before_delegating(
    session_factory, monkeypatch
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory, document_id, status=DocumentStatus.statements_ready
    )
    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        artifact.rag_manifest_json = {"chunk_count": 1, "source": "old"}
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="chunk_001",
                text="Old chunk text.",
                search_text="old chunk text",
                statement_indices_json=[0],
                embedding=[1.0, 0.0],
            )
        )
        await session.commit()

    class _FakeService:
        def __init__(
            self, session_factory_arg, *, settings, lease_policy, embedding_runtime
        ) -> None:
            del settings, lease_policy, embedding_runtime
            self.session_factory = session_factory_arg

        async def run_rag_chunking(self, *, config, fence, correlation):
            document_id = fence.document_id
            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                assert document is not None
                captured["document_id"] = document_id
                captured["config_type"] = type(config).__name__
                captured["config_max_chars"] = config.max_chars
                captured["config_min_chunk_chars"] = config.min_chunk_chars
                captured["status_when_service_called"] = document.status
            return {"rag_manifest": {"chunk_count": 0}, "chunks": []}

    captured: dict[str, object] = {}
    monkeypatch.setattr("app.document_pipeline.tasks.RAGIndexingService", _FakeService)

    await process_document_rag(
        str(document_id),
        settings=pipeline_tasks.settings,
        lease_policy=pipeline_tasks.rag_lease_policy,
        session_factory=session_factory,
        embedding_runtime=StubEmbeddingRuntime(),
    )

    assert captured == {
        "document_id": document_id,
        "config_type": "RAGChunkingConfig",
        "config_max_chars": 4000,
        "config_min_chunk_chars": 1000,
        "status_when_service_called": DocumentStatus.indexing_pending,
    }
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.indexing_pending
        assert document.rag_indexing_owner_task_id is not None
        assert document.rag_indexing_owner_task_id.startswith("direct:")
        assert document.rag_indexing_celery_task_id is None
        assert artifact.rag_manifest_json == {"chunk_count": 1, "source": "old"}
        assert chunk is not None
        assert chunk.text == "Old chunk text."


async def test_celery_rag_worker_claim_persists_lifecycle_task_identity(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = await app_factory.create_statement_ready_document()
    async with session_factory() as session:
        repository = RAGWorkRepository(session, pipeline_tasks.rag_lease_policy)
        admission = await repository.admit(
            document_id,
            request_id=None,
            allow_prepared_handoff=True,
        )
        assert admission is not None
        assert await repository.reserve_dispatch(document_id) is not None
        await session.commit()

    class _FakeService:
        def __init__(
            self, session_factory_arg, *, settings, lease_policy, embedding_runtime
        ) -> None:
            del session_factory_arg, settings, lease_policy, embedding_runtime

        async def run_rag_chunking(self, *, config, fence, correlation):
            del config
            assert fence.owner_task_id == "celery-task-a"
            assert correlation.celery_task_id == "celery-task-a"

    monkeypatch.setattr("app.document_pipeline.tasks.RAGIndexingService", _FakeService)

    outcome = await process_document_rag(
        document_id,
        settings=pipeline_tasks.settings,
        lease_policy=pipeline_tasks.rag_lease_policy,
        session_factory=session_factory,
        embedding_runtime=StubEmbeddingRuntime(),
        correlation=CorrelationSnapshot(celery_task_id="celery-task-a"),
        run_token=admission.run_token,
    )

    assert outcome == pipeline.PipelineTaskOutcome.COMPLETED
    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    assert document.rag_indexing_state == RAGIndexingState.active
    assert document.rag_indexing_owner_task_id == "celery-task-a"
    assert document.rag_indexing_celery_task_id == "celery-task-a"


@pytest.mark.parametrize("state", [RAGIndexingState.queued, RAGIndexingState.active])
@pytest.mark.parametrize(
    "missing_field",
    ["rag_indexing_run_token", "rag_indexing_lease_expires_at"],
)
async def test_headerless_rag_task_rejects_malformed_live_authority(
    session_factory,
    state: RAGIndexingState,
    missing_field: str,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id,
        status=DocumentStatus.indexing_pending,
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.rag_indexing_state = state
        document.rag_indexing_run_token = uuid4()
        document.rag_indexing_lease_expires_at = datetime.now(UTC) + timedelta(
            minutes=1
        )
        setattr(document, missing_field, None)
        await session.commit()

    with pytest.raises(
        RAGAuthorityInvariantError,
        match=rf"{document_id}.*{missing_field}",
    ):
        await process_document_rag(
            document_id,
            settings=pipeline_tasks.settings,
            lease_policy=pipeline_tasks.rag_lease_policy,
            session_factory=session_factory,
            embedding_runtime=StubEmbeddingRuntime(),
            run_token=None,
        )


async def test_process_document_rag_task_marks_failed_on_exception(
    session_factory, monkeypatch
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory, document_id, status=DocumentStatus.statements_ready
    )

    class _FailingService:
        def __init__(
            self, session_factory_arg, *, settings, lease_policy, embedding_runtime
        ) -> None:
            del session_factory_arg, settings, lease_policy, embedding_runtime

        async def run_rag_chunking(self, *, config, fence, correlation):
            raise RuntimeError("index failed")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.RAGIndexingService", _FailingService
    )

    try:
        await process_document_rag(
            str(document_id),
            settings=pipeline_tasks.settings,
            lease_policy=pipeline_tasks.rag_lease_policy,
            session_factory=session_factory,
            embedding_runtime=StubEmbeddingRuntime(),
        )
    except RuntimeError as exc:
        assert str(exc) == "index failed"
    else:
        raise AssertionError("Expected RAG failure to be re-raised.")

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.indexing_failed


@pytest.mark.parametrize(
    "newer_status",
    [
        DocumentStatus.ocr_ready,
        DocumentStatus.indexing_pending,
        DocumentStatus.indexed,
    ],
)
async def test_stale_rag_completion_does_not_overwrite_newer_document_status(
    session_factory,
    monkeypatch,
    newer_status: DocumentStatus,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id,
        status=DocumentStatus.statements_ready,
    )

    class _StaleService:
        def __init__(
            self, session_factory_arg, *, settings, lease_policy, embedding_runtime
        ) -> None:
            del settings, lease_policy, embedding_runtime
            self.session_factory = session_factory_arg

        async def run_rag_chunking(self, *, config, fence, correlation):
            document_id = fence.document_id
            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                assert document is not None
                document.status = newer_status
                await session.commit()
            raise RAGIndexingSourceStaleError("older source snapshot")

    monkeypatch.setattr("app.document_pipeline.tasks.RAGIndexingService", _StaleService)

    outcome = await process_document_rag(
        str(document_id),
        settings=pipeline_tasks.settings,
        lease_policy=pipeline_tasks.rag_lease_policy,
        session_factory=session_factory,
        embedding_runtime=StubEmbeddingRuntime(),
    )

    assert outcome == pipeline.PipelineTaskOutcome.SKIPPED
    async with session_factory() as session:
        document = await session.get(Document, document_id)

    assert document is not None
    assert document.status == newer_status


async def test_process_document_rag_task_noops_when_document_was_deleted(
    session_factory,
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    class _UnexpectedService:
        def __init__(
            self, session_factory_arg, *, settings, lease_policy, embedding_runtime
        ) -> None:
            del session_factory_arg, settings, lease_policy, embedding_runtime

        async def run_rag_chunking(self, *, config, fence, correlation):
            captured["document_id"] = fence.document_id

    monkeypatch.setattr(
        "app.document_pipeline.tasks.RAGIndexingService", _UnexpectedService
    )

    await process_document_rag(
        str(uuid4()),
        settings=pipeline_tasks.settings,
        lease_policy=pipeline_tasks.rag_lease_policy,
        session_factory=session_factory,
        embedding_runtime=StubEmbeddingRuntime(),
    )

    assert captured == {}
