from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from uuid import UUID, uuid4

from app.document_pipeline.state import DocumentPipelineStateService
from app.document_pipeline.flow import PipelinePhase
from app.document_pipeline.tasks import process_document_ocr_task
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.ingestion.extraction_config_handoff import ExtractionConfigReference
from app.observability.contracts import CorrelationSnapshot
from app.observability.pipeline import PipelineTaskOutcome


def _patch_task_session_factory_context(monkeypatch, session_factory) -> None:
    @asynccontextmanager
    async def fake_context():
        yield session_factory

    monkeypatch.setattr(
        "app.document_pipeline.tasks.task_session_factory_context",
        fake_context,
    )


def test_process_document_ocr_task_invokes_service_and_continues_flow(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}
    session_factory = object()
    _patch_task_session_factory_context(monkeypatch, session_factory)

    class _FakeService:
        def __init__(self, session_factory, *, settings, runtime_manager) -> None:
            captured["session_factory"] = session_factory
            captured["settings"] = settings
            captured["runtime_manager"] = runtime_manager

        async def process_document(self, document_id: UUID, *, correlation) -> None:
            captured["document_id"] = document_id

    monkeypatch.setattr("app.document_pipeline.tasks.DocumentOcrService", _FakeService)

    class _FakeFlow:
        def __init__(self, session_factory_arg) -> None:
            captured["flow_session_factory"] = session_factory_arg

        async def continue_after(
            self,
            phase,
            *,
            document_id,
            extraction_config_reference,
            correlation,
        ) -> PipelineTaskOutcome:
            captured["flow_phase"] = phase
            captured["flow_document_id"] = document_id
            captured["flow_extraction_config_reference"] = extraction_config_reference
            captured["flow_correlation"] = correlation
            return PipelineTaskOutcome.COMPLETED

    monkeypatch.setattr("app.document_pipeline.tasks.DocumentPipelineFlow", _FakeFlow)

    document_id = uuid4()
    extraction_config_reference = ExtractionConfigReference.environment().to_task_arg()
    process_document_ocr_task.run(str(document_id), extraction_config_reference)

    expected_correlation = CorrelationSnapshot(
        document_id=document_id,
        pipeline_phase="ocr",
    )
    assert captured["session_factory"] is session_factory
    assert captured["flow_session_factory"] is session_factory
    assert captured["document_id"] == document_id
    assert captured["flow_phase"] == PipelinePhase.OCR
    assert captured["flow_document_id"] == str(document_id)
    assert captured["flow_extraction_config_reference"] == extraction_config_reference
    assert captured["flow_correlation"] == expected_correlation


def test_process_document_ocr_task_continues_flow_without_config(monkeypatch) -> None:
    captured: dict[str, object] = {}
    _patch_task_session_factory_context(monkeypatch, object())

    class _FakeService:
        def __init__(self, session_factory, *, settings, runtime_manager) -> None:
            pass

        async def process_document(self, document_id: UUID, *, correlation) -> None:
            captured["document_id"] = document_id

    monkeypatch.setattr("app.document_pipeline.tasks.DocumentOcrService", _FakeService)

    class _FakeFlow:
        def __init__(self, session_factory_arg) -> None:
            pass

        async def continue_after(
            self,
            phase,
            *,
            document_id,
            extraction_config_reference,
            correlation,
        ) -> PipelineTaskOutcome:
            captured["flow_phase"] = phase
            captured["flow_document_id"] = document_id
            captured["flow_extraction_config_reference"] = extraction_config_reference
            captured["flow_correlation"] = correlation
            return PipelineTaskOutcome.COMPLETED

    monkeypatch.setattr("app.document_pipeline.tasks.DocumentPipelineFlow", _FakeFlow)

    document_id = uuid4()
    process_document_ocr_task.run(str(document_id), None)

    assert captured["document_id"] == document_id
    assert captured["flow_phase"] == PipelinePhase.OCR
    assert captured["flow_document_id"] == str(document_id)
    assert captured["flow_extraction_config_reference"] is None
    assert captured["flow_correlation"] == CorrelationSnapshot(
        document_id=document_id,
        pipeline_phase="ocr",
    )


def test_process_document_ocr_task_does_not_enqueue_statements_on_failure(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {"flow_called": False}
    _patch_task_session_factory_context(monkeypatch, object())

    class _FailingService:
        def __init__(self, session_factory, *, settings, runtime_manager) -> None:
            pass

        async def process_document(self, document_id: UUID, *, correlation) -> None:
            raise RuntimeError("ocr failed")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.DocumentOcrService", _FailingService
    )

    class _UnexpectedFlow:
        def __init__(self, session_factory_arg) -> None:
            captured["flow_called"] = True

    monkeypatch.setattr(
        "app.document_pipeline.tasks.DocumentPipelineFlow",
        _UnexpectedFlow,
    )

    try:
        process_document_ocr_task.run(str(uuid4()), None)
    except RuntimeError as exc:
        assert str(exc) == "ocr failed"
    else:
        raise AssertionError("Expected OCR failure to be re-raised.")

    assert captured["flow_called"] is False


def test_process_document_ocr_task_marks_statement_failed_when_flow_enqueue_fails(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = asyncio.run(app_factory.create_ocr_pending_document())
    extraction_config_id = asyncio.run(
        app_factory.request_extraction_config_record(document_id=document_id)
    )

    class _FakeService:
        def __init__(self, session_factory_arg, *, settings, runtime_manager) -> None:
            self.session_factory = session_factory_arg

        async def process_document(self, document_id: UUID, *, correlation) -> None:
            async with self.session_factory() as session:
                await DocumentPipelineStateService(session).update_status(
                    document_id, DocumentStatus.ocr_ready
                )
                await session.commit()

    captured: dict[str, object] = {}

    async def fail_enqueue_pipeline_phase(
        phase,
        *,
        document_id,
        extraction_config_reference,
        parent_request_id,
    ) -> None:
        captured["flow_phase"] = phase
        captured["flow_document_id"] = document_id
        captured["flow_extraction_config_reference"] = extraction_config_reference
        captured["flow_parent_request_id"] = parent_request_id
        raise ConnectionError("Redis is unavailable.")

    _patch_task_session_factory_context(monkeypatch, session_factory)
    monkeypatch.setattr("app.document_pipeline.tasks.DocumentOcrService", _FakeService)
    monkeypatch.setattr(
        "app.document_pipeline.dispatch.async_enqueue_pipeline_phase",
        fail_enqueue_pipeline_phase,
    )
    extraction_config_reference = ExtractionConfigReference.database(
        extraction_config_id
    ).to_task_arg()

    try:
        process_document_ocr_task.run(
            str(document_id),
            extraction_config_reference,
        )
    except ConnectionError as exc:
        assert str(exc) == "Redis is unavailable."
    else:
        raise AssertionError("Expected enqueue failure to be re-raised.")

    assert captured["flow_phase"] == PipelinePhase.STATEMENT_EXTRACTION
    assert captured["flow_document_id"] == document_id
    assert captured["flow_extraction_config_reference"] == extraction_config_reference
    assert captured["flow_parent_request_id"] is None

    async def assert_status() -> None:
        async with session_factory() as session:
            document = await session.get(Document, document_id)
            assert document is not None
            assert document.status == DocumentStatus.statement_failed

    asyncio.run(assert_status())
