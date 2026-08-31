from __future__ import annotations

import logging
from uuid import UUID, uuid4

import pytest

import app.document_pipeline.tasks as pipeline_tasks
from app.core.exceptions import UnprocessableEntityError
from app.document_pipeline.flow import (
    DocumentPipelineFlow,
    PipelinePhase,
)
from app.document_pipeline.publication import EnqueuedPipelineTask
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentTexSourceCheckpoint
from app.ingestion.tex_source import stage_document_tex_source_checkpoint
from app.observability.contracts import CorrelationSnapshot
from app.observability.pipeline import PipelineTaskOutcome
from tests.app.apply_async_capture import ApplyAsyncCapture
from tests.app.observability.persistence_fakes import BrokenSessionFactory
from tests.app.extraction_reference_fixtures import emergency_extraction_reference
from doc_processing.arxiv import ArxivSourceFetch, ArxivSourceMagicType


class _StatementPublisher:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[dict[str, object]] = []

    async def dispatch_statements(
        self,
        document_id,
        extraction_config_reference,
        *,
        expected_generation_id,
        parent_request_id,
    ) -> EnqueuedPipelineTask:
        if self.fail:
            raise ConnectionError("Redis is unavailable.")
        self.calls.append(
            {
                "document_id": document_id,
                "extraction_config_reference": extraction_config_reference,
                "pipeline_generation_id": expected_generation_id,
                "parent_request_id": parent_request_id,
            }
        )
        return EnqueuedPipelineTask(
            pipeline_phase=PipelinePhase.STATEMENT_EXTRACTION,
            document_id=document_id,
            celery_task_id="statement-task-id",
            parent_request_id=parent_request_id,
        )


class _PreparedRAGDispatcher:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[UUID, str | None]] = []

    async def admit_prepared_handoff_and_dispatch(
        self,
        document_id,
        *,
        expected_generation_id,
        parent_request_id,
    ) -> EnqueuedPipelineTask:
        if self.fail:
            raise ConnectionError("Redis is unavailable.")
        self.calls.append((document_id, parent_request_id))
        return EnqueuedPipelineTask(
            pipeline_phase=PipelinePhase.RAG,
            document_id=document_id,
            celery_task_id="rag-task-id",
            parent_request_id=parent_request_id,
        )


async def test_continue_after_ocr_with_config_enqueues_statement_phase(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    apply_async = ApplyAsyncCapture()
    monkeypatch.setattr(
        pipeline_tasks.process_document_statements_task,
        "apply_async",
        apply_async,
    )
    statement_publisher = pipeline_tasks.build_celery_document_pipeline_publisher(
        session_factory,
        pipeline_tasks.settings,
    )
    rag_dispatcher = _PreparedRAGDispatcher()
    document_id = await app_factory.create_ocr_ready_document()
    generation_id = await _document_generation(session_factory, document_id)
    reference = emergency_extraction_reference().to_task_arg()

    outcome = await DocumentPipelineFlow(
        session_factory,
        statement_publisher,
        rag_dispatcher,
    ).continue_after(
        PipelinePhase.OCR,
        document_id=document_id,
        expected_generation_id=generation_id,
        extraction_config_reference=reference,
        correlation=CorrelationSnapshot(parent_request_id="req_parent"),
    )

    assert outcome == PipelineTaskOutcome.COMPLETED
    assert apply_async.calls == ["apply_async"]
    assert apply_async.args == [document_id, reference]
    assert rag_dispatcher.calls == []
    await _assert_document_status(
        session_factory,
        document_id=document_id,
        status=DocumentStatus.statements_pending,
    )


async def test_continue_after_ocr_rejects_responses_and_records_failure(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    apply_async = ApplyAsyncCapture()
    monkeypatch.setattr(
        pipeline_tasks.process_document_statements_task,
        "apply_async",
        apply_async,
    )
    statement_publisher = pipeline_tasks.build_celery_document_pipeline_publisher(
        session_factory,
        pipeline_tasks.settings,
    )
    rag_dispatcher = _PreparedRAGDispatcher()
    document_id = await app_factory.create_ocr_ready_document()
    generation_id = await _document_generation(session_factory, document_id)
    reference = emergency_extraction_reference().to_task_arg()
    reference["api_protocol"] = "responses"

    with pytest.raises(
        UnprocessableEntityError,
        match="API protocol 'responses' is unsupported",
    ):
        await DocumentPipelineFlow(
            session_factory,
            statement_publisher,
            rag_dispatcher,
        ).continue_after(
            PipelinePhase.OCR,
            document_id=document_id,
            expected_generation_id=generation_id,
            extraction_config_reference=reference,
            correlation=CorrelationSnapshot(parent_request_id="req_parent"),
        )

    assert apply_async.calls == []
    assert rag_dispatcher.calls == []
    await _assert_document_status(
        session_factory,
        document_id=document_id,
        status=DocumentStatus.statement_failed,
    )


async def test_continue_after_ocr_rejects_missing_protocol_and_records_failure(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    apply_async = ApplyAsyncCapture()
    monkeypatch.setattr(
        pipeline_tasks.process_document_statements_task,
        "apply_async",
        apply_async,
    )
    statement_publisher = pipeline_tasks.build_celery_document_pipeline_publisher(
        session_factory,
        pipeline_tasks.settings,
    )
    document_id = await app_factory.create_ocr_ready_document()
    generation_id = await _document_generation(session_factory, document_id)
    reference = emergency_extraction_reference().to_task_arg()
    reference.pop("api_protocol")

    with pytest.raises(ValueError, match="missing required fields: api_protocol"):
        await DocumentPipelineFlow(
            session_factory,
            statement_publisher,
            _PreparedRAGDispatcher(),
        ).continue_after(
            PipelinePhase.OCR,
            document_id=document_id,
            expected_generation_id=generation_id,
            extraction_config_reference=reference,
            correlation=CorrelationSnapshot(),
        )

    assert apply_async.calls == []
    await _assert_document_status(
        session_factory,
        document_id=document_id,
        status=DocumentStatus.statement_failed,
    )


@pytest.mark.parametrize(
    ("phase", "extraction_config_reference"),
    [
        pytest.param(PipelinePhase.OCR, None, id="ocr without config is terminal"),
        pytest.param(PipelinePhase.RAG, None, id="rag has no outgoing transition"),
    ],
)
async def test_continue_after_terminal_or_ineligible_phase_completes_without_enqueue(
    session_factory,
    phase: PipelinePhase,
    extraction_config_reference,
) -> None:
    statement_publisher = _StatementPublisher()
    rag_dispatcher = _PreparedRAGDispatcher()

    outcome = await DocumentPipelineFlow(
        session_factory, statement_publisher, rag_dispatcher
    ).continue_after(
        phase,
        document_id=uuid4(),
        expected_generation_id=uuid4(),
        extraction_config_reference=extraction_config_reference,
        correlation=CorrelationSnapshot(parent_request_id="req_parent"),
    )

    assert outcome == PipelineTaskOutcome.COMPLETED
    assert statement_publisher.calls == []
    assert rag_dispatcher.calls == []


async def test_continue_after_statement_success_uses_prepared_rag_dispatcher(
    session_factory,
) -> None:
    statement_publisher = _StatementPublisher()
    rag_dispatcher = _PreparedRAGDispatcher()
    document_id = uuid4()
    generation_id = uuid4()

    outcome = await DocumentPipelineFlow(
        session_factory, statement_publisher, rag_dispatcher
    ).continue_after(
        PipelinePhase.STATEMENT_EXTRACTION,
        document_id=document_id,
        expected_generation_id=generation_id,
        correlation=CorrelationSnapshot(parent_request_id="req_parent"),
    )

    assert outcome == PipelineTaskOutcome.COMPLETED
    assert statement_publisher.calls == []
    assert rag_dispatcher.calls == [(document_id, "req_parent")]


async def test_rag_handoff_failure_does_not_infer_failure_by_document_id(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_statement_ready_document()
    generation_id = await _document_generation(session_factory, document_id)

    with pytest.raises(ConnectionError, match="Redis is unavailable."):
        await DocumentPipelineFlow(
            session_factory,
            _StatementPublisher(),
            _PreparedRAGDispatcher(fail=True),
        ).continue_after(
            PipelinePhase.STATEMENT_EXTRACTION,
            document_id=document_id,
            expected_generation_id=generation_id,
            correlation=CorrelationSnapshot(),
        )

    await _assert_document_status(
        session_factory,
        document_id=document_id,
        status=DocumentStatus.statements_ready,
    )


async def test_continue_after_rejects_unsupported_phase(session_factory) -> None:
    with pytest.raises(ValueError, match="not a valid PipelinePhase"):
        await DocumentPipelineFlow(
            session_factory,
            _StatementPublisher(),
            _PreparedRAGDispatcher(),
        ).continue_after(
            "unsupported",
            document_id=uuid4(),
            expected_generation_id=uuid4(),
            correlation=CorrelationSnapshot(),
        )


async def test_continue_after_ocr_enqueue_failure_marks_statement_failed(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()
    generation_id = await _document_generation(session_factory, document_id)
    reference = emergency_extraction_reference().to_task_arg()
    async with session_factory() as session:
        await stage_document_tex_source_checkpoint(
            session,
            document_id=document_id,
            expected_generation_id=generation_id,
            source=ArxivSourceFetch.downloaded(
                rb"\documentclass{article}",
                magic_type=ArxivSourceMagicType.tex,
            ),
        )
        await session.commit()

    with pytest.raises(ConnectionError, match="Redis is unavailable."):
        await DocumentPipelineFlow(
            session_factory,
            _StatementPublisher(fail=True),
            _PreparedRAGDispatcher(),
        ).continue_after(
            PipelinePhase.OCR,
            document_id=document_id,
            expected_generation_id=generation_id,
            extraction_config_reference=reference,
            correlation=CorrelationSnapshot(),
        )

    await _assert_document_status(
        session_factory,
        document_id=document_id,
        status=DocumentStatus.statement_failed,
    )
    async with session_factory() as session:
        assert (
            await session.get(
                DocumentTexSourceCheckpoint,
                {
                    "document_id": document_id,
                    "pipeline_generation_id": generation_id,
                },
            )
            is None
        )


async def test_continue_after_enqueue_failure_skips_when_document_was_deleted(
    session_factory,
) -> None:
    outcome = await DocumentPipelineFlow(
        session_factory,
        _StatementPublisher(fail=True),
        _PreparedRAGDispatcher(),
    ).continue_after(
        PipelinePhase.OCR,
        document_id=uuid4(),
        expected_generation_id=uuid4(),
        extraction_config_reference=(emergency_extraction_reference().to_task_arg()),
        correlation=CorrelationSnapshot(),
    )

    assert outcome == PipelineTaskOutcome.SKIPPED


async def test_continue_after_enqueue_failure_skips_for_stale_generation(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()

    outcome = await DocumentPipelineFlow(
        session_factory,
        _StatementPublisher(fail=True),
        _PreparedRAGDispatcher(),
    ).continue_after(
        PipelinePhase.OCR,
        document_id=document_id,
        expected_generation_id=uuid4(),
        extraction_config_reference=(emergency_extraction_reference().to_task_arg()),
        correlation=CorrelationSnapshot(),
    )

    assert outcome == PipelineTaskOutcome.SKIPPED
    await _assert_document_status(
        session_factory,
        document_id=document_id,
        status=DocumentStatus.ocr_ready,
    )


async def test_failure_status_error_preserves_original_dispatch_exception(
    caplog: pytest.LogCaptureFixture,
) -> None:
    document_id = uuid4()
    caplog.set_level(logging.WARNING, logger="app.document_pipeline.flow")

    with pytest.raises(ConnectionError, match="Redis is unavailable"):
        await DocumentPipelineFlow(
            BrokenSessionFactory(),  # type: ignore[arg-type]
            _StatementPublisher(fail=True),
            _PreparedRAGDispatcher(),
        ).continue_after(
            PipelinePhase.OCR,
            document_id=document_id,
            expected_generation_id=uuid4(),
            extraction_config_reference=(
                emergency_extraction_reference().to_task_arg()
            ),
            correlation=CorrelationSnapshot(),
        )

    assert (
        "Failed to record statement_extraction handoff failure for document "
        f"{document_id}." in caplog.text
    )


async def _assert_document_status(
    session_factory,
    *,
    document_id: UUID,
    status: DocumentStatus,
) -> None:
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == status


async def _document_generation(session_factory, document_id: UUID) -> UUID:
    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    return document.pipeline_generation_id
