from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
import logging
from types import SimpleNamespace
from uuid import UUID, uuid4

from celery.exceptions import OperationalError as CeleryOperationalError
import pytest
from sqlalchemy import select

from app.document_pipeline.task_names import (
    DOCUMENT_OCR_TASK_NAME,
    DOCUMENT_STATEMENTS_TASK_NAME,
    DOCUMENT_RAG_TASK_NAME,
)
from tests.app.task_publication import patch_task_publication

from app.celery_app import celery_app
from app.core.config import get_settings
from app.document_pipeline.task_names import (
    DOCUMENT_PIPELINE_TASK_NAMES,
)
from app.document_pipeline.exceptions import DocumentPipelineDispatchError
from app.document_pipeline.publication import (
    EnqueuedPipelineTask,
    PARENT_REQUEST_ID_HEADER,
    PIPELINE_GENERATION_ID_HEADER,
    RAG_RUN_TOKEN_HEADER,
)
from app.document_pipeline.state import (
    DocumentPipelineStateService,
    StatementPublicationSourceStaleError,
)
from app.documents.models import (
    Document,
    DocumentArtifact,
    DocumentTexSourceCheckpoint,
)
from app.documents.enums import DocumentStatus, RAGIndexingState
import app.document_pipeline.tasks as pipeline_tasks
from app.document_pipeline.composition import build_celery_document_pipeline_publisher
from app.document_pipeline.flow import DocumentPipelineFlow, PipelinePhase
from app.document_pipeline.tasks import (
    _process_document_rag,
    process_document_ocr_task,
    process_document_rag_task,
    process_document_statements,
    process_document_statements_task,
)
from app.ingestion.extraction_config_handoff import ExtractionConfigReference
from app.ingestion.tex_source import stage_document_tex_source_checkpoint
from app.llm_registry.contracts import ProviderModelRef
from app.observability.contracts import CorrelationSnapshot
import app.observability.pipeline as pipeline
from app.rag.dispatch import DurableAdmittedRAGPhaseDispatcher
from app.rag.models import DocumentChunk
from app.rag.ownership import (
    RAGWorkRepository,
)
from app.rag.repository import (
    RAGIndexingCheckpointMismatchError,
    RAGIndexingSourceStaleError,
)
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime
from tests.app.extraction_reference_fixtures import emergency_extraction_reference
from tests.ocr_fixtures import canonical_ocr_payload
from doc_processing.layout.artifacts.pdf_line_index import PDF_LINE_INDEX_VERSION
from doc_processing.arxiv import ArxivSourceFetch, ArxivSourceMagicType


def _rag_phase_dispatcher(session_factory):
    settings = pipeline_tasks.settings
    publisher = build_celery_document_pipeline_publisher(session_factory, settings)
    return DurableAdmittedRAGPhaseDispatcher(
        session_factory,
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
        expected_generation_id: UUID,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask:
        self.published_run_token = run_token
        return EnqueuedPipelineTask(
            pipeline_phase=PipelinePhase.RAG,
            document_id=document_id,
            celery_task_id=self.celery_task_id,
            parent_request_id=parent_request_id,
        )

    async def dispatch_statements(self, *args, **kwargs) -> EnqueuedPipelineTask:
        del args, kwargs
        raise AssertionError("Statement publication is not part of this continuation.")

    async def observe_enqueue_best_effort(
        self,
        dispatch: EnqueuedPipelineTask,
    ) -> None:
        del dispatch
        self.observed = True


async def _continue_statement_to_rag(
    session_factory,
    *,
    document_id: UUID,
    publisher: _SuccessfulRAGPublisher,
) -> pipeline.PipelineTaskOutcome:
    async with session_factory() as session:
        generation_id = await session.scalar(
            select(Document.pipeline_generation_id).where(Document.id == document_id)
        )
    dispatcher = DurableAdmittedRAGPhaseDispatcher(
        session_factory,
        publisher=publisher,
    )
    return await DocumentPipelineFlow(
        session_factory,
        publisher,
        dispatcher,
    ).continue_after(
        PipelinePhase.STATEMENT_EXTRACTION,
        document_id=document_id,
        expected_generation_id=generation_id or uuid4(),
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
            status=status,
        )
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=b"%PDF-1.4 fake",
            ocr_markdown="# Parsed OCR",
            ocr_blocks_json=canonical_ocr_payload("Parsed OCR", index=1),
            pdf_line_index_json={},
            pdf_line_index_version=PDF_LINE_INDEX_VERSION,
        )
        session.add(document)
        session.add(artifact)
        await session.commit()


async def _generation_for_document(session_factory, document_id: UUID) -> UUID:
    async with session_factory() as session:
        generation_id = await session.scalar(
            select(Document.pipeline_generation_id).where(Document.id == document_id)
        )
    assert generation_id is not None
    return generation_id


async def _admit_rag(session_factory, document_id: UUID):
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        admission = await RAGWorkRepository(session).admit_prepared_handoff(
            document_id,
            expected_generation_id=document.pipeline_generation_id,
        )
        assert admission is not None
        await session.commit()
        return admission


async def test_celery_publisher_preserves_phase_payloads(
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
        del args, kwargs

    patch_task_publication(monkeypatch, DOCUMENT_OCR_TASK_NAME, capture_ocr_task)
    patch_task_publication(
        monkeypatch, DOCUMENT_STATEMENTS_TASK_NAME, capture_statement_task
    )
    monkeypatch.setattr(
        pipeline,
        "async_record_pipeline_enqueue_event",
        fake_record_pipeline_enqueue_event,
    )

    document_id = uuid4()
    extraction_config_reference = emergency_extraction_reference().to_task_arg()
    run_token = uuid4()
    pipeline_generation_id = uuid4()
    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Publisher payload test",
                original_filename="publisher.pdf",
                status=DocumentStatus.ocr_ready,
                pipeline_generation_id=pipeline_generation_id,
            )
        )
        await session.commit()
    publisher = build_celery_document_pipeline_publisher(
        session_factory, pipeline_tasks.settings
    )

    ocr_dispatch = await publisher.dispatch_ocr(
        document_id,
        extraction_config_reference,
        expected_generation_id=pipeline_generation_id,
        parent_request_id="req_parent",
    )
    statement_dispatch = await publisher.dispatch_statements(
        document_id,
        extraction_config_reference,
        expected_generation_id=pipeline_generation_id,
        parent_request_id="req_parent",
    )
    patch_task_publication(monkeypatch, DOCUMENT_RAG_TASK_NAME, capture_rag_task)
    rag_dispatch = await publisher.dispatch_rag(
        document_id,
        run_token=run_token,
        expected_generation_id=pipeline_generation_id,
        parent_request_id="req_parent",
    )

    assert captured == {
        "ocr_args": [document_id, extraction_config_reference],
        "ocr_queue": "math_reader.ocr",
        "ocr_headers": {
            "parent_request_id": "req_parent",
            PIPELINE_GENERATION_ID_HEADER: pipeline_generation_id,
        },
        "statement_args": [document_id, extraction_config_reference],
        "statement_queue": "math_reader.ocr",
        "statement_headers": {
            "parent_request_id": "req_parent",
            PIPELINE_GENERATION_ID_HEADER: pipeline_generation_id,
        },
        "rag_args": [document_id],
        "rag_queue": "math_reader.ocr",
        "rag_headers": {
            "parent_request_id": "req_parent",
            PIPELINE_GENERATION_ID_HEADER: pipeline_generation_id,
            RAG_RUN_TOKEN_HEADER: run_token,
        },
    }
    assert ocr_dispatch.pipeline_phase == PipelinePhase.OCR
    assert statement_dispatch.pipeline_phase == PipelinePhase.STATEMENT_EXTRACTION
    assert rag_dispatch.pipeline_phase == PipelinePhase.RAG
    assert captured["rag_headers"] == {
        "parent_request_id": "req_parent",
        PIPELINE_GENERATION_ID_HEADER: pipeline_generation_id,
        RAG_RUN_TOKEN_HEADER: run_token,
    }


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
        raise CeleryOperationalError("Redis is unavailable")

    patch_task_publication(monkeypatch, DOCUMENT_RAG_TASK_NAME, fail_rag_task)

    with pytest.raises(
        DocumentPipelineDispatchError,
        match="Document RAG task could not be dispatched",
    ):
        await _rag_phase_dispatcher(
            session_factory
        ).admit_prepared_handoff_and_dispatch(
            document_id,
            expected_generation_id=await _generation_for_document(
                session_factory, document_id
            ),
            parent_request_id=None,
        )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        run_token = document.rag_indexing_run_token
        assert run_token is not None
        assert document.status == DocumentStatus.indexing_failed
        assert document.rag_indexing_state == RAGIndexingState.interrupted
        assert not await RAGWorkRepository(session).claim(
            document_id,
            run_token=run_token,
            expected_generation_id=document.pipeline_generation_id,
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
        async def dispatch_rag(
            self,
            document_id,
            *,
            run_token,
            expected_generation_id=None,
            parent_request_id,
        ):
            del document_id, run_token, parent_request_id
            raise publication_error

        async def observe_enqueue_best_effort(self, dispatch) -> None:
            raise AssertionError(f"Failed publication cannot be observed: {dispatch}")

    async def fail_compensation(self, *, fence):
        nonlocal compensation_attempts
        del self, fence
        compensation_attempts += 1
        raise RuntimeError("compensation database unavailable")

    monkeypatch.setattr(RAGWorkRepository, "interrupt_if_current", fail_compensation)
    caplog.set_level(logging.WARNING, logger="app.rag.dispatch")
    dispatcher = DurableAdmittedRAGPhaseDispatcher(
        session_factory,
        publisher=_FailingRAGPublisher(),
    )

    with pytest.raises(ConnectionError) as exc_info:
        await dispatcher.admit_prepared_handoff_and_dispatch(
            document_id,
            expected_generation_id=await _generation_for_document(
                session_factory, document_id
            ),
            parent_request_id=None,
        )

    assert exc_info.value is publication_error
    assert compensation_attempts == 1
    assert f"Failed to record RAG dispatch failure for document {document_id}." in (
        caplog.text
    )
    assert "compensation database unavailable" not in caplog.text
    [warning] = [
        record
        for record in caplog.records
        if record.message
        == f"Failed to record RAG dispatch failure for document {document_id}."
    ]
    assert warning.exc_info is None


async def test_automatic_handoff_delivers_exact_durable_token_to_bound_worker(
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
    ) -> None:
        captured["observed_task"] = enqueued_task
        captured["settings"] = settings

    patch_task_publication(monkeypatch, DOCUMENT_RAG_TASK_NAME, capture_rag_task)
    monkeypatch.setattr(
        pipeline,
        "async_record_pipeline_enqueue_event",
        capture_enqueue_event,
    )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.chunks_pending
        generation_id = document.pipeline_generation_id
        await session.commit()

    outcome = await process_document_statements(
        document_id,
        emergency_extraction_reference().to_task_arg(),
        expected_generation_id=generation_id,
        correlation=CorrelationSnapshot(parent_request_id="req_parent"),
        settings=pipeline_tasks.settings,
        session_factory=session_factory,
    )

    assert outcome is pipeline.PipelineTaskOutcome.COMPLETED
    assert captured["args"] == [document_id]
    assert captured["queue"] == "math_reader.ocr"
    headers = captured["headers"]
    assert isinstance(headers, dict)
    assert headers == {
        "parent_request_id": "req_parent",
        PIPELINE_GENERATION_ID_HEADER: headers[PIPELINE_GENERATION_ID_HEADER],
        RAG_RUN_TOKEN_HEADER: headers[RAG_RUN_TOKEN_HEADER],
    }
    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    assert document.status == DocumentStatus.chunks_pending
    assert document.rag_indexing_state == RAGIndexingState.queued
    assert document.rag_indexing_run_token == headers[RAG_RUN_TOKEN_HEADER]
    assert document.pipeline_generation_id == headers[PIPELINE_GENERATION_ID_HEADER]
    observed_task = captured["observed_task"]
    assert isinstance(observed_task, EnqueuedPipelineTask)
    assert observed_task.document_id == document_id
    assert captured["settings"] is pipeline_tasks.settings

    runner_capture: dict[str, object] = {}

    async def capture_runner(
        runner_document_id,
        *,
        correlation,
        expected_generation_id,
        run_token,
        redelivered,
    ):
        runner_capture.update(
            document_id=runner_document_id,
            correlation=correlation,
            expected_generation_id=expected_generation_id,
            run_token=run_token,
            redelivered=redelivered,
        )
        return pipeline.PipelineTaskOutcome.COMPLETED

    async def ignore_lifecycle_event(**_kwargs) -> None:
        return None

    monkeypatch.setattr(pipeline_tasks, "_run_document_rag_task", capture_runner)
    monkeypatch.setattr(
        pipeline, "record_pipeline_lifecycle_event", ignore_lifecycle_event
    )

    def run_bound_task() -> None:
        process_document_rag_task.push_request(
            id=str(captured["task_id"]),
            retries=0,
            headers=headers,
        )
        try:
            process_document_rag_task.run(document_id)
        finally:
            process_document_rag_task.pop_request()

    await asyncio.to_thread(run_bound_task)

    assert runner_capture == {
        "document_id": document_id,
        "correlation": CorrelationSnapshot(
            document_id=document_id,
            celery_task_id=str(captured["task_id"]),
            parent_request_id="req_parent",
            pipeline_phase="rag",
        ),
        "expected_generation_id": document.pipeline_generation_id,
        "run_token": document.rag_indexing_run_token,
        "redelivered": False,
    }


async def test_generic_rag_phase_republishes_same_token_for_handoff_repair(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = await app_factory.create_statement_ready_document()
    dispatched_tokens: list[UUID] = []

    def capture_rag_task(*, args, queue, headers, task_id):
        del args, queue, task_id
        dispatched_tokens.append(headers[RAG_RUN_TOKEN_HEADER])
        return SimpleNamespace(id="rag-task-id")

    async def ignore_enqueue_event(*args, **kwargs) -> None:
        return None

    patch_task_publication(monkeypatch, DOCUMENT_RAG_TASK_NAME, capture_rag_task)
    monkeypatch.setattr(
        pipeline,
        "async_record_pipeline_enqueue_event",
        ignore_enqueue_event,
    )

    first = await _rag_phase_dispatcher(
        session_factory
    ).admit_prepared_handoff_and_dispatch(
        document_id,
        expected_generation_id=await _generation_for_document(
            session_factory, document_id
        ),
        parent_request_id=None,
    )
    second = await _rag_phase_dispatcher(
        session_factory
    ).admit_prepared_handoff_and_dispatch(
        document_id,
        expected_generation_id=await _generation_for_document(
            session_factory, document_id
        ),
        parent_request_id=None,
    )

    assert first is not None
    assert second is not None
    assert len(dispatched_tokens) == 2
    assert dispatched_tokens[0] == dispatched_tokens[1]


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
            expected_generation_id=uuid4(),
            parent_request_id=None,
        )


def test_document_pipeline_task_names_are_registered() -> None:
    assert process_document_ocr_task.name == DOCUMENT_OCR_TASK_NAME
    assert process_document_statements_task.name == DOCUMENT_STATEMENTS_TASK_NAME
    assert process_document_rag_task.name == DOCUMENT_RAG_TASK_NAME

    for task_name in DOCUMENT_PIPELINE_TASK_NAMES:
        assert task_name in celery_app.tasks
        assert celery_app.conf.task_routes[task_name] == {"queue": "math_reader.ocr"}

    assert celery_app.conf.broker_transport_options["visibility_timeout"] == (
        max(
            pipeline_tasks.settings.statement_task_time_limit_seconds,
            pipeline_tasks.settings.rag_task_time_limit_seconds,
            pipeline_tasks.settings.external_source_task_time_limit_seconds,
        )
        + 300
    )

    routed_document_pipeline_tasks = {
        task_name
        for task_name in celery_app.conf.task_routes
        if task_name.endswith(
            (
                "process_document_ocr_task",
                "process_document_statements_task",
                "process_document_rag_task",
                "process_document_metadata_task",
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
    assert process_document_statements_task.acks_late is True
    assert process_document_statements_task.reject_on_worker_lost is True
    assert process_document_rag_task.acks_late is True
    assert process_document_rag_task.reject_on_worker_lost is True


@pytest.mark.parametrize(
    ("delivery_info", "expected"),
    [
        ({"redelivered": True}, True),
        ({"redelivered": False}, False),
        ({}, False),
        (None, False),
        ("malformed", False),
    ],
)
def test_task_redelivery_requires_explicit_broker_signal(
    delivery_info: object,
    expected: bool,
) -> None:
    request = SimpleNamespace(delivery_info=delivery_info)

    assert pipeline_tasks._task_was_redelivered(request) is expected


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        (
            {
                PARENT_REQUEST_ID_HEADER: 123,
                RAG_RUN_TOKEN_HEADER: uuid4(),
            },
            pipeline.PipelineTaskOutcome.REJECTED_MISSING_GENERATION,
        ),
        (
            {
                PARENT_REQUEST_ID_HEADER: "",
                PIPELINE_GENERATION_ID_HEADER: "not-a-uuid",
                RAG_RUN_TOKEN_HEADER: uuid4(),
            },
            pipeline.PipelineTaskOutcome.REJECTED_MALFORMED_GENERATION,
        ),
        (
            {
                PARENT_REQUEST_ID_HEADER: uuid4(),
                PIPELINE_GENERATION_ID_HEADER: uuid4(),
            },
            pipeline.PipelineTaskOutcome.REJECTED_MISSING_RUN_TOKEN,
        ),
        (
            {
                PARENT_REQUEST_ID_HEADER: object(),
                PIPELINE_GENERATION_ID_HEADER: uuid4(),
                RAG_RUN_TOKEN_HEADER: "not-a-uuid",
            },
            pipeline.PipelineTaskOutcome.REJECTED_MALFORMED_RUN_TOKEN,
        ),
    ],
)
def test_bound_rag_task_returns_header_authority_rejection(
    monkeypatch: pytest.MonkeyPatch,
    headers: dict[str, object],
    expected: pipeline.PipelineTaskOutcome,
) -> None:
    statuses: list[str] = []

    async def reject_runner(*_args, **_kwargs):
        raise AssertionError("rejected RAG delivery must not execute")

    async def capture_event(**kwargs):
        statuses.append(kwargs["status"])

    monkeypatch.setattr(pipeline_tasks, "_run_document_rag_task", reject_runner)
    monkeypatch.setattr(pipeline, "record_pipeline_lifecycle_event", capture_event)
    process_document_rag_task.push_request(
        id="rag-invalid-authority",
        retries=0,
        headers=headers,
    )
    try:
        process_document_rag_task.run(uuid4())
    finally:
        process_document_rag_task.pop_request()

    assert statuses == [expected.value]


@pytest.mark.parametrize("parent_request_id", [123, "", "   ", uuid4(), object()])
def test_bound_rag_task_ignores_malformed_parent_with_valid_authority(
    monkeypatch: pytest.MonkeyPatch,
    parent_request_id: object,
) -> None:
    captured: dict[str, object] = {}
    document_id = uuid4()
    generation_id = uuid4()
    run_token = uuid4()

    async def capture_runner(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return pipeline.PipelineTaskOutcome.COMPLETED

    async def ignore_event(**_kwargs):
        return None

    monkeypatch.setattr(pipeline_tasks, "_run_document_rag_task", capture_runner)
    monkeypatch.setattr(pipeline, "record_pipeline_lifecycle_event", ignore_event)
    process_document_rag_task.push_request(
        id="rag-valid-authority",
        retries=0,
        headers={
            PARENT_REQUEST_ID_HEADER: parent_request_id,
            PIPELINE_GENERATION_ID_HEADER: generation_id,
            RAG_RUN_TOKEN_HEADER: run_token,
        },
    )
    try:
        process_document_rag_task.run(document_id)
    finally:
        process_document_rag_task.pop_request()

    assert captured["args"] == (document_id,)
    assert captured["kwargs"] == {
        "correlation": CorrelationSnapshot(
            document_id=document_id,
            celery_task_id="rag-valid-authority",
            parent_request_id=None,
            pipeline_phase="rag",
        ),
        "expected_generation_id": generation_id,
        "run_token": run_token,
        "redelivered": False,
    }


def test_bound_task_lifecycle_rejects_non_mapping_headers_without_type_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    statuses: list[str] = []

    async def reject_runner(*_args, **_kwargs):
        raise AssertionError("malformed delivery must not execute")

    async def capture_event(**kwargs):
        statuses.append(kwargs["status"])

    monkeypatch.setattr(pipeline_tasks, "_run_document_rag_task", reject_runner)
    monkeypatch.setattr(pipeline, "record_pipeline_lifecycle_event", capture_event)
    process_document_rag_task.push_request(
        id="rag-malformed-envelope",
        retries=0,
        headers="not-a-mapping",
    )
    try:
        process_document_rag_task.run(uuid4())
    finally:
        process_document_rag_task.pop_request()

    assert statuses == [
        pipeline.PipelineTaskOutcome.REJECTED_MALFORMED_GENERATION.value
    ]


async def test_stale_statement_generation_has_distinct_task_outcome(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id,
        status=DocumentStatus.statements_pending,
    )

    outcome = await process_document_statements(
        document_id,
        emergency_extraction_reference().to_task_arg(),
        expected_generation_id=uuid4(),
        settings=pipeline_tasks.settings,
        session_factory=session_factory,
    )

    assert outcome is pipeline.PipelineTaskOutcome.SKIPPED_STALE_GENERATION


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
            ("reference",),
            id="statement wrapper preserves lifecycle correlation",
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

    async def fake_runner(
        *args,
        expected_generation_id: UUID | None,
        correlation: CorrelationSnapshot,
        **kwargs,
    ):
        captured["args"] = args
        captured["pipeline_generation_id"] = expected_generation_id
        captured["correlation"] = correlation
        captured["kwargs"] = kwargs
        return pipeline.PipelineTaskOutcome.COMPLETED

    monkeypatch.setattr(
        pipeline,
        "record_pipeline_lifecycle_event",
        fake_record_pipeline_lifecycle_event,
    )
    monkeypatch.setattr(pipeline_tasks, runner_name, fake_runner)

    document_id = uuid4()
    extraction_config_reference = {
        "provider_slug": "openai",
        "remote_model_id": "gpt-test",
        "reasoning_effort": None,
        "chunk_limit": 10_000,
    }
    resolved_extra_args = tuple(
        extraction_config_reference if arg == "reference" else arg for arg in extra_args
    )
    celery_task_id = f"{phase}-celery-task-id"
    pipeline_generation_id = uuid4()
    run_token = uuid4()
    task.push_request(
        id=celery_task_id,
        retries=1,
        headers={
            PARENT_REQUEST_ID_HEADER: "req_parent",
            # JSON broker serializers deliver UUID-valued headers as strings.
            PIPELINE_GENERATION_ID_HEADER: str(pipeline_generation_id),
            **({RAG_RUN_TOKEN_HEADER: str(run_token)} if phase == "rag" else {}),
        },
    )
    try:
        task.run(document_id, *resolved_extra_args)
    finally:
        task.pop_request()

    assert captured["args"] == (document_id, *resolved_extra_args)
    assert captured["pipeline_generation_id"] == pipeline_generation_id
    assert captured["correlation"] == CorrelationSnapshot(
        document_id=document_id,
        pipeline_phase=phase,
        celery_task_id=celery_task_id,
        parent_request_id="req_parent",
    )
    assert captured["kwargs"] == (
        {"redelivered": False, "run_token": run_token} if phase == "rag" else {}
    )


async def test_statement_heartbeat_renews_until_ownership_is_lost(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id, status=DocumentStatus.ocr_ready)
    generation_id = await _generation_for_document(session_factory, document_id)
    celery_task_id = "statement-heartbeat-owner"

    async with session_factory() as session:
        claimed = await DocumentPipelineStateService(
            session
        ).claim_statement_extraction_task(
            document_id=document_id,
            expected_generation_id=generation_id,
            celery_task_id=celery_task_id,
            lease_seconds=1,
        )
        await session.commit()
        initial_expiry = await session.scalar(
            select(Document.statement_extraction_lease_expires_at).where(
                Document.id == document_id
            )
        )
    assert claimed is True
    assert initial_expiry is not None

    sleep_calls = 0
    renewed_expiries: list[datetime] = []

    async def advance_then_remove_ownership(_delay: float) -> None:
        nonlocal sleep_calls
        sleep_calls += 1
        if sleep_calls == 1:
            return
        async with session_factory() as session:
            renewed_expiry = await session.scalar(
                select(Document.statement_extraction_lease_expires_at).where(
                    Document.id == document_id
                )
            )
            assert renewed_expiry is not None
            renewed_expiries.append(renewed_expiry)
            document = await session.get(Document, document_id)
            assert document is not None
            document.statement_extraction_task_id = "replacement-statement-owner"
            await session.commit()

    monkeypatch.setattr(pipeline_tasks, "STATEMENT_TASK_HEARTBEAT_SECONDS", 0)
    monkeypatch.setattr(
        pipeline_tasks,
        "asyncio",
        SimpleNamespace(sleep=advance_then_remove_ownership),
    )

    await pipeline_tasks._heartbeat_statement_extraction_task(
        session_factory=session_factory,
        document_id=document_id,
        expected_generation_id=generation_id,
        celery_task_id=celery_task_id,
        checkpoint_retention=timedelta(hours=1),
    )

    assert sleep_calls == 2
    assert renewed_expiries[0] > initial_expiry
    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    assert document.status == DocumentStatus.statements_pending
    assert document.statement_extraction_task_id == "replacement-statement-owner"
    assert document.statement_extraction_lease_expires_at == renewed_expiries[0]


async def test_replaced_statement_worker_cannot_mark_current_owner_failed(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id,
        status=DocumentStatus.statements_pending,
    )
    generation_id = await _generation_for_document(session_factory, document_id)
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.statement_extraction_task_id = "replacement-owner"
        document.statement_extraction_lease_expires_at = datetime.now(UTC) + timedelta(
            minutes=1
        )
        await session.commit()

    marked = await pipeline_tasks._mark_current_statement_phase_failed(
        session_factory,
        document_id,
        generation_id,
        "stale-owner",
    )

    assert marked is False
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.statements_pending
        assert document.statement_extraction_task_id == "replacement-owner"


async def test_admitted_statement_worker_failure_preserves_tex_checkpoint(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id,
        status=DocumentStatus.statements_pending,
    )
    generation_id = await _generation_for_document(session_factory, document_id)
    task_id = "current-statement-owner"
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.statement_extraction_task_id = task_id
        document.statement_extraction_lease_expires_at = datetime.now(UTC) + timedelta(
            minutes=1
        )
        await session.flush()
        await stage_document_tex_source_checkpoint(
            session,
            document_id=document_id,
            expected_generation_id=generation_id,
            expected_task_id=task_id,
            source=ArxivSourceFetch.downloaded(
                rb"\documentclass{article}",
                magic_type=ArxivSourceMagicType.tex,
            ),
        )
        await session.commit()

    assert await pipeline_tasks._mark_current_statement_phase_failed(
        session_factory,
        document_id,
        generation_id,
        task_id,
    )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        checkpoint = await session.get(
            DocumentTexSourceCheckpoint,
            {
                "document_id": document_id,
                "pipeline_generation_id": generation_id,
            },
        )
    assert document is not None
    assert document.status == DocumentStatus.statement_failed
    assert checkpoint is not None


async def test_cancelled_statement_task_stops_heartbeat_and_releases_lease(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id, status=DocumentStatus.ocr_ready)
    generation_id = await _generation_for_document(session_factory, document_id)
    service_started = asyncio.Event()
    heartbeat_started = asyncio.Event()
    heartbeat_cancelled = asyncio.Event()

    class _ConfigResolver:
        def __init__(self, session_factory_arg, *, settings) -> None:
            del session_factory_arg, settings

        async def resolve_task_reference(self, reference, *, document_id):
            del reference, document_id
            return SimpleNamespace(
                api_key="test-key",
                provider_slug="openai",
                concurrency=7,
                model="test-model",
                provider="openai",
                base_url="https://example.test/v1",
                chunk_limit=1000,
                reasoning_effort=None,
                api_protocol="chat_completions",
                adapter_family="openai",
                reasoning_control_kind=None,
            )

    class _BlockingService:
        def __init__(
            self, session_factory_arg, *, settings, tex_execution_backend
        ) -> None:
            del session_factory_arg, settings, tex_execution_backend

        async def run_statement_extraction(self, **kwargs) -> None:
            del kwargs
            service_started.set()
            await asyncio.Event().wait()

    async def blocking_heartbeat(**kwargs) -> None:
        del kwargs
        heartbeat_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            heartbeat_cancelled.set()

    monkeypatch.setattr(pipeline_tasks, "ExtractionConfigResolver", _ConfigResolver)
    monkeypatch.setattr(pipeline_tasks, "StatementExtractionService", _BlockingService)
    monkeypatch.setattr(
        pipeline_tasks,
        "_heartbeat_statement_extraction_task",
        blocking_heartbeat,
    )

    statement_task = asyncio.create_task(
        process_document_statements(
            document_id,
            emergency_extraction_reference().to_task_arg(),
            correlation=CorrelationSnapshot(celery_task_id="statement-cancelled-owner"),
            expected_generation_id=generation_id,
            settings=pipeline_tasks.settings,
            session_factory=session_factory,
        )
    )
    try:
        await asyncio.wait_for(service_started.wait(), timeout=5)
        await asyncio.wait_for(heartbeat_started.wait(), timeout=5)

        async with session_factory() as session:
            document = await session.get(Document, document_id)
        assert document is not None
        assert document.statement_extraction_task_id == "statement-cancelled-owner"
        assert document.statement_extraction_lease_expires_at is not None
    finally:
        statement_task.cancel()
        with suppress(asyncio.CancelledError):
            await statement_task

    assert statement_task.cancelled()
    assert heartbeat_cancelled.is_set()
    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    assert document.statement_extraction_task_id is None
    assert document.statement_extraction_lease_expires_at is None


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
        def __init__(self, session_factory_arg, *, settings, embedding_runtime) -> None:
            del settings, embedding_runtime
            captured["service_factory"] = session_factory_arg
            self.session_factory = session_factory_arg

        async def index_document(self, *, config, fence, correlation):
            document_id = fence.document_id
            captured["document_id"] = document_id
            captured["config_type"] = type(config).__name__
            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                assert document is not None
                captured["status_when_service_called"] = document.status
            return None

    monkeypatch.setattr(
        "app.document_pipeline.tasks.task_session_factory_context", fake_context
    )
    monkeypatch.setattr("app.document_pipeline.tasks.RAGIndexingService", _FakeService)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        pipeline_generation_id = document.pipeline_generation_id
    admission = await _admit_rag(session_factory, document_id)
    await pipeline_tasks._run_document_rag_task(
        document_id,
        expected_generation_id=pipeline_generation_id,
        run_token=admission.run_token,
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

        async def process_document(
            self, document_id: UUID, *, expected_generation_id, correlation
        ):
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
        document_id,
        emergency_extraction_reference().to_task_arg(),
        expected_generation_id=uuid4(),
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
        uuid4(),
        ExtractionConfigReference(
            model_ref=ProviderModelRef("openai", "gpt-test"),
            chunk_limit=10_000,
            api_protocol="chat_completions",
            reasoning_control_kind=None,
        ).to_task_arg(),
        expected_generation_id=uuid4(),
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
        def __init__(
            self, session_factory_arg, *, settings, tex_execution_backend
        ) -> None:
            assert tex_execution_backend is None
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
                provider_slug="openai",
                concurrency=7,
                model="test-model",
                provider="openai",
                base_url="https://example.test/v1",
                chunk_limit=1000,
                reasoning_effort=None,
                api_protocol="chat_completions",
                adapter_family="openai",
                reasoning_control_kind=None,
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
        emergency_extraction_reference().to_task_arg(),
        expected_generation_id=await _generation_for_document(
            session_factory, document_id
        ),
        settings=pipeline_tasks.settings,
        session_factory=session_factory,
    )

    assert outcome == pipeline.PipelineTaskOutcome.SKIPPED
    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    assert document.status == DocumentStatus.ocr_ready


async def test_redelivered_statement_task_continues_after_published_index(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id,
        status=DocumentStatus.chunks_pending,
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        generation_id = document.pipeline_generation_id
    continued: list[UUID] = []

    class _Flow:
        async def continue_after(self, phase, *, document_id, **kwargs):
            del phase, kwargs
            continued.append(document_id)
            return pipeline.PipelineTaskOutcome.COMPLETED

    def reject_extraction(*args, **kwargs):
        raise AssertionError(
            f"published statements must not be extracted: {args!r} {kwargs!r}"
        )

    monkeypatch.setattr(
        pipeline_tasks, "_build_document_pipeline_flow", lambda *args: _Flow()
    )
    monkeypatch.setattr(pipeline_tasks, "StatementExtractionService", reject_extraction)

    outcome = await process_document_statements(
        document_id,
        emergency_extraction_reference().to_task_arg(),
        expected_generation_id=generation_id,
        settings=pipeline_tasks.settings,
        session_factory=session_factory,
    )

    assert outcome == pipeline.PipelineTaskOutcome.COMPLETED
    assert continued == [document_id]


@pytest.mark.parametrize(
    "status",
    [
        DocumentStatus.indexing_pending,
        DocumentStatus.indexing_failed,
        DocumentStatus.indexed,
    ],
)
async def test_redelivered_statement_task_skips_after_rag_claim(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
    status: DocumentStatus,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id, status=status)

    def reject_extraction(*args, **kwargs):
        raise AssertionError(
            f"published statements must not be extracted: {args!r} {kwargs!r}"
        )

    monkeypatch.setattr(pipeline_tasks, "StatementExtractionService", reject_extraction)

    outcome = await process_document_statements(
        document_id,
        emergency_extraction_reference().to_task_arg(),
        expected_generation_id=await _generation_for_document(
            session_factory, document_id
        ),
        settings=pipeline_tasks.settings,
        session_factory=session_factory,
    )

    assert outcome == pipeline.PipelineTaskOutcome.SKIPPED


async def test_process_document_rag_task_marks_indexing_pending_before_delegating(
    session_factory, monkeypatch
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory, document_id, status=DocumentStatus.statements_ready
    )
    async with session_factory() as session:
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="chunk_001",
                text="Old chunk text.",
                search_text="old chunk text",
                markdown_start_offset=0,
                markdown_end_offset=1,
                statement_part_memberships_json=[
                    {"statement_index": 0, "parts": ["statement"]}
                ],
                embedding=[1.0, *([0.0] * 1023)],
            )
        )
        await session.commit()

    class _FakeService:
        def __init__(self, session_factory_arg, *, settings, embedding_runtime) -> None:
            del settings, embedding_runtime
            self.session_factory = session_factory_arg

        async def index_document(self, *, config, fence, correlation):
            document_id = fence.document_id
            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                assert document is not None
                captured["document_id"] = document_id
                captured["config_type"] = type(config).__name__
                captured["config_max_chars"] = config.max_chars
                captured["config_min_chunk_chars"] = config.min_chunk_chars
                captured["status_when_service_called"] = document.status
            return None

    captured: dict[str, object] = {}
    monkeypatch.setattr("app.document_pipeline.tasks.RAGIndexingService", _FakeService)

    admission = await _admit_rag(session_factory, document_id)
    await _process_document_rag(
        document_id,
        settings=pipeline_tasks.settings,
        session_factory=session_factory,
        embedding_runtime=StubEmbeddingRuntime(),
        expected_generation_id=await _generation_for_document(
            session_factory, document_id
        ),
        run_token=admission.run_token,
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
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        assert document is not None
        assert document.status == DocumentStatus.indexing_pending
        assert document.rag_indexing_state == RAGIndexingState.active
        assert document.rag_indexing_run_token is not None
        assert document.rag_embedding_plan_key is None
        assert document.processing_progress_json is None
        assert chunk is None


@pytest.mark.parametrize(
    ("redelivered", "expected_outcome", "expected_calls"),
    [
        (False, pipeline.PipelineTaskOutcome.SKIPPED, 0),
        (True, pipeline.PipelineTaskOutcome.COMPLETED, 1),
    ],
)
async def test_active_rag_run_resumes_only_for_broker_redelivery(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
    redelivered: bool,
    expected_outcome: pipeline.PipelineTaskOutcome,
    expected_calls: int,
) -> None:
    document_id = await app_factory.create_statement_ready_document()
    async with session_factory() as session:
        repository = RAGWorkRepository(session)
        document = await session.get(Document, document_id)
        assert document is not None
        admission = await repository.admit_prepared_handoff(
            document_id,
            expected_generation_id=document.pipeline_generation_id,
        )
        assert admission is not None
        assert await repository.claim(
            document_id,
            run_token=admission.run_token,
            expected_generation_id=admission.pipeline_generation_id,
        )
        await session.commit()

    calls = 0

    class _FakeService:
        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs

        async def index_document(self, *, config, fence, correlation):
            nonlocal calls
            del config, fence, correlation
            calls += 1

    monkeypatch.setattr(pipeline_tasks, "RAGIndexingService", _FakeService)

    outcome = await _process_document_rag(
        document_id,
        settings=pipeline_tasks.settings,
        session_factory=session_factory,
        embedding_runtime=StubEmbeddingRuntime(),
        expected_generation_id=admission.pipeline_generation_id,
        run_token=admission.run_token,
        redelivered=redelivered,
    )

    assert outcome == expected_outcome
    assert calls == expected_calls


async def test_process_document_rag_task_marks_failed_on_exception(
    session_factory, monkeypatch
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory, document_id, status=DocumentStatus.statements_ready
    )

    class _FailingService:
        def __init__(self, session_factory_arg, *, settings, embedding_runtime) -> None:
            del session_factory_arg, settings, embedding_runtime

        async def index_document(self, *, config, fence, correlation):
            raise RuntimeError("index failed")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.RAGIndexingService", _FailingService
    )

    try:
        admission = await _admit_rag(session_factory, document_id)
        await _process_document_rag(
            document_id,
            settings=pipeline_tasks.settings,
            session_factory=session_factory,
            embedding_runtime=StubEmbeddingRuntime(),
            expected_generation_id=await _generation_for_document(
                session_factory, document_id
            ),
            run_token=admission.run_token,
        )
    except RuntimeError as exc:
        assert str(exc) == "index failed"
    else:
        raise AssertionError("Expected RAG failure to be re-raised.")

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.indexing_failed


async def test_checkpoint_mismatch_discards_plan_chunks_and_progress(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_statement_ready_document()
    admission = await _admit_rag(session_factory, document_id)
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.rag_embedding_plan_key = "a" * 64
        document.processing_progress_json = {
            "phase": "embedding",
            "completed": 1,
            "total": 2,
        }
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="incompatible",
                text="Incompatible",
                search_text="incompatible",
                markdown_start_offset=0,
                markdown_end_offset=1,
                statement_part_memberships_json=[],
                embedding=[1.0, *([0.0] * 1023)],
            )
        )
        await session.commit()

    class _MismatchedService:
        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs

        async def index_document(self, *, config, fence, correlation):
            del config, fence, correlation
            raise RAGIndexingCheckpointMismatchError("incompatible checkpoint")

    monkeypatch.setattr(pipeline_tasks, "RAGIndexingService", _MismatchedService)

    with pytest.raises(
        RAGIndexingCheckpointMismatchError,
        match="incompatible checkpoint",
    ):
        await _process_document_rag(
            document_id,
            settings=pipeline_tasks.settings,
            session_factory=session_factory,
            embedding_runtime=StubEmbeddingRuntime(),
            expected_generation_id=admission.pipeline_generation_id,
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
        assert document.status is DocumentStatus.indexing_failed
        assert document.rag_indexing_state is RAGIndexingState.interrupted
        assert document.rag_embedding_plan_key is None
        assert document.processing_progress_json is None
        assert chunks == []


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
        def __init__(self, session_factory_arg, *, settings, embedding_runtime) -> None:
            del settings, embedding_runtime
            self.session_factory = session_factory_arg

        async def index_document(self, *, config, fence, correlation):
            document_id = fence.document_id
            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                assert document is not None
                document.status = newer_status
                await session.commit()
            raise RAGIndexingSourceStaleError("older source snapshot")

    monkeypatch.setattr("app.document_pipeline.tasks.RAGIndexingService", _StaleService)

    admission = await _admit_rag(session_factory, document_id)
    outcome = await _process_document_rag(
        document_id,
        settings=pipeline_tasks.settings,
        session_factory=session_factory,
        embedding_runtime=StubEmbeddingRuntime(),
        expected_generation_id=await _generation_for_document(
            session_factory, document_id
        ),
        run_token=admission.run_token,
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
        def __init__(self, session_factory_arg, *, settings, embedding_runtime) -> None:
            del session_factory_arg, settings, embedding_runtime

        async def index_document(self, *, config, fence, correlation):
            captured["document_id"] = fence.document_id

    monkeypatch.setattr(
        "app.document_pipeline.tasks.RAGIndexingService", _UnexpectedService
    )

    await _process_document_rag(
        uuid4(),
        settings=pipeline_tasks.settings,
        session_factory=session_factory,
        embedding_runtime=StubEmbeddingRuntime(),
        expected_generation_id=uuid4(),
        run_token=uuid4(),
    )

    assert captured == {}
